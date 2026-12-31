import AVFoundation
@preconcurrency import CoreML
import Foundation
import OSLog

public actor AsrManager {

    internal let logger = AppLogger(category: "ASR")
    internal let config: ASRConfig
    private let audioConverter: AudioConverter

    internal var preprocessorModel: MLModel?
    internal var encoderModel: MLModel?
    /// Shorter-window encoder functions (see `AsrModels.encoderLadder`).
    internal var encoderLadder: [EncoderLadderFunction] = []
    internal var decoderModel: MLModel?
    internal var jointModel: MLModel?

    /// The AsrModels instance if initialized with models
    internal var asrModels: AsrModels?

    private let progressEmitter = ProgressEmitter()

    /// Number of decoder layers for the current model.
    /// Returns 2 if models not loaded (v2/v3 default, tdtCtc110m uses 1).
    public var decoderLayerCount: Int {
        asrModels?.version.decoderLayers ?? 2
    }

    internal var modelVersion: AsrModelVersion? {
        asrModels?.version
    }

    /// Whether windows shorter than 15 s cost less encoder time (a
    /// multifunction encoder is loaded), which makes cutting a window at a
    /// pause worth the lost overlap.
    internal var hasEncoderLadder: Bool {
        !encoderLadder.isEmpty
    }

    /// Window lengths of the encoder ladder, ascending (empty without one).
    internal var encoderLadderSeconds: [Double] {
        encoderLadder.map(\.seconds)
    }

    internal var parallelChunkConcurrency: Int {
        config.parallelChunkConcurrency
    }

    /// Resolved mel-context flag exposed to `ChunkProcessor`. When `false`,
    /// disables PR #264's 80ms mel-context prepend so v3 long-form audio
    /// uses the no-mel boundary warmup path with silence-aligned chunk
    /// starts (issues #594, #803). Unset config resolves to `false` on v3.
    internal var melChunkContext: Bool {
        config.resolvedMelChunkContext(for: modelVersion)
    }

    /// Opt-in dual-decode arbitration flag exposed to `ChunkProcessor`.
    /// Only active alongside `melChunkContext == false` on v3.
    internal var dualDecodeArbitration: Bool {
        config.dualDecodeArbitration
    }

    /// Seam-gap repair flag exposed to `ChunkProcessor` (issue #758).
    internal var seamGapRepair: Bool {
        config.seamGapRepair
    }

    /// Seam timing flag exposed to `ChunkProcessor`.
    internal var seamTimingRealignment: Bool {
        config.seamTimingRealignment
    }

    /// Minimum inter-token gap that triggers a seam-gap repair probe.
    internal var seamGapRepairMinGapSeconds: Double {
        config.seamGapRepairMinGapSeconds
    }

    /// Cached vocabulary loaded once during initialization
    internal var vocabulary: [Int: String] = [:]
    /// Sentence-final punctuation ids resolved from `vocabulary` (issue #905).
    internal var punctuationTokenIds: Set<Int> = Set(ASRConstants.punctuationTokens)
    /// Decode-time custom vocabulary (v3-family models), see `setCustomVocabulary`.
    internal var customVocabularyTerms: [CustomVocabularyTerm] = []

    /// Configure decode-time hotword biasing for v3-family models (`NemotronVocabularyBias`
    /// on the TDT joint's top-K logits). Needs no CTC model, so non-English terms work.
    /// Pass an empty list to disable. Other model versions ignore it.
    ///
    /// `weight` is a per-token log-prob bonus; most terms should omit it
    /// (default `NemotronVocabularyBias.defaultBoost`). Set it before transcribing, not during:
    /// the match state restarts with every window.
    public func setCustomVocabulary(_ terms: [CustomVocabularyTerm]) {
        customVocabularyTerms = terms
        if !terms.isEmpty, !terms.contains(where: NemotronVocabularyBias.isUsable) {
            logger.warning("Custom vocabulary has no usable term (min. 3 letters, positive weight); biasing is off.")
        }
        warnIfVocabularyUnsupported()
    }

    /// Worker clones take the vocabulary without repeating the warnings.
    internal func adoptCustomVocabulary(_ terms: [CustomVocabularyTerm]) {
        customVocabularyTerms = terms
    }

    private func warnIfVocabularyUnsupported() {
        guard !customVocabularyTerms.isEmpty, let version = asrModels?.version, !version.isV3Family else { return }
        logger.warning("Custom vocabulary needs a v3-family model; \(version) ignores it.")
    }
    #if DEBUG
    // Test-only setter
    internal func setVocabularyForTesting(_ vocab: [Int: String]) {
        vocabulary = vocab
        punctuationTokenIds = ASRConstants.punctuationTokenIds(in: vocab)
    }
    #endif

    // Cached prediction options for reuse
    internal lazy var predictionOptions: MLPredictionOptions = {
        AsrModels.optimizedPredictionOptions()
    }()

    public init(config: ASRConfig = .default, models: AsrModels? = nil) {
        self.config = config
        self.audioConverter = AudioConverter(resamplerQuality: config.resamplerQuality)

        if let models {
            self.asrModels = models
            self.preprocessorModel = models.preprocessor
            self.encoderModel = models.encoder
            self.encoderLadder = models.encoderLadder
            self.decoderModel = models.decoder
            self.jointModel = models.joint
            self.vocabulary = models.vocabulary
            self.punctuationTokenIds = ASRConstants.punctuationTokenIds(in: models.vocabulary)
        }

        // Pre-warm caches if possible
        Task {
            await sharedMLArrayCache.prewarm(shapes: [
                ([NSNumber(value: 1), NSNumber(value: ASRConstants.maxModelSamples)], .float32),
                ([NSNumber(value: 1)], .int32),
                (
                    [
                        NSNumber(value: 2),
                        NSNumber(value: 1),
                        NSNumber(value: ASRConstants.decoderHiddenSize),
                    ], .float32
                ),
            ])
        }
    }

    /// One window of a long-form transcription as it finishes decoding, for
    /// hosts that show text while the file is still being read. Windows can
    /// finish out of order (they decode on several workers); `index` orders
    /// them. The text is the window's own decode, before the seam merge and
    /// repair pass that produce the final `ASRResult`.
    public struct WindowProgress: Sendable {
        public let index: Int
        public let windowCount: Int
        public let startSeconds: TimeInterval
        public let endSeconds: TimeInterval
        public let text: String
    }

    private var windowHandler: (@Sendable (WindowProgress) -> Void)?

    /// Receive every finished window of a long-form transcription (see
    /// `WindowProgress`). Single-window audio reports nothing here.
    public func setWindowHandler(_ handler: (@Sendable (WindowProgress) -> Void)?) {
        windowHandler = handler
    }

    internal func reportWindow(index: Int, windowCount: Int, startFrame: Int, endFrame: Int, tokenIds: [Int]) {
        guard let windowHandler else { return }
        let frame = ASRConstants.secondsPerEncoderFrame
        windowHandler(
            WindowProgress(
                index: index, windowCount: windowCount, startSeconds: Double(startFrame) * frame,
                endSeconds: Double(endFrame) * frame, text: convertTokensToText(tokenIds)))
    }

    /// Progress of the seam-gap repair pass (`ASRConfig.seamGapRepair`), for
    /// hosts that show it until the final `ASRResult`. The pass runs after the
    /// last window and can take longer than all the windows together.
    public struct RepairProgress: Sendable {
        /// Starts at 1. A later round only probes what is left of the gaps
        /// that the round before it recovered in part.
        public let round: Int
        public let finishedCount: Int
        /// Gaps probed in this round, fixed when the round starts.
        public let gapCount: Int
    }

    /// See `setRepairHandler(_:)`.
    internal private(set) var repairHandler: (@Sendable (RepairProgress) -> Void)?

    /// Receive the progress of the seam-gap repair pass (see `RepairProgress`).
    /// Pass nil to remove.
    ///
    /// Each round reports a `finishedCount` of 0 when it starts and then every
    /// finished gap, in ascending order. Single-window audio and a recording
    /// without a gap to probe report nothing here.
    ///
    /// Set it before transcribing. It runs synchronously between the probes:
    /// return quickly.
    public func setRepairHandler(_ handler: (@Sendable (RepairProgress) -> Void)?) {
        repairHandler = handler
    }

    internal func makeWorkerClone() -> AsrManager? {
        guard let models = asrModels else { return nil }
        return AsrManager(config: config, models: models)
    }

    /// Identity of the loaded encoder, or of the preprocessor that also encodes in fused models
    /// (110M), for keying reused batch windows (`BatchWindowReuseContext`).
    internal var loadedEncoderIdentity: ObjectIdentifier? {
        (encoderModel ?? preprocessorModel).map(ObjectIdentifier.init)
    }

    /// Subscribe before transcribing to receive completion or the transcription error.
    /// Recordings longer than a model window also report intermediate progress.
    /// One call owns the stream at a time. Overlapping calls transcribe without publishing progress.
    public var transcriptionProgressStream: AsyncThrowingStream<Double, Error> {
        get async {
            await progressEmitter.ensureSession()
        }
    }

    public var isAvailable: Bool {
        let decoderReady = decoderModel != nil && jointModel != nil
        guard decoderReady else { return false }

        if asrModels?.usesSplitFrontend == true {
            // Split frontend: need both preprocessor and encoder
            return preprocessorModel != nil && encoderModel != nil
        } else {
            // Fused frontend: preprocessor contains encoder
            return preprocessorModel != nil
        }
    }

    /// Load pre-loaded ASR models into this manager.
    /// - Parameter models: Pre-loaded ASR models
    public func loadModels(_ models: AsrModels) async throws {
        logger.info("Loading AsrManager with provided models")

        self.asrModels = models
        warnIfVocabularyUnsupported()
        self.preprocessorModel = models.preprocessor
        self.encoderModel = models.encoder
        self.encoderLadder = models.encoderLadder
        self.decoderModel = models.decoder
        self.jointModel = models.joint
        self.vocabulary = models.vocabulary
        self.punctuationTokenIds = ASRConstants.punctuationTokenIds(in: models.vocabulary)

        logger.info("AsrManager loaded successfully with provided models")
    }

    private func createFeatureProvider(
        features: [(name: String, array: MLMultiArray)]
    ) throws
        -> MLFeatureProvider
    {
        var featureDict: [String: MLFeatureValue] = [:]
        for (name, array) in features {
            featureDict[name] = MLFeatureValue(multiArray: array)
        }
        return try MLDictionaryFeatureProvider(dictionary: featureDict)
    }

    internal func createScalarArray(
        value: Int, shape: [NSNumber] = [1], dataType: MLMultiArrayDataType = .int32
    ) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape, dataType: dataType)
        array[0] = NSNumber(value: value)
        return array
    }

    func preparePreprocessorInput(
        _ audioSamples: [Float], actualLength: Int? = nil
    ) async throws
        -> MLFeatureProvider
    {
        let audioLength = audioSamples.count
        let actualAudioLength = actualLength ?? audioLength  // Use provided actual length or default to sample count

        // Use ANE-aligned array from cache
        let audioArray = try await sharedMLArrayCache.getArray(
            shape: [1, audioLength] as [NSNumber],
            dataType: .float32
        )

        // Use optimized memory copy
        audioSamples.withUnsafeBufferPointer { buffer in
            let destPtr = audioArray.dataPointer.bindMemory(to: Float.self, capacity: audioLength)
            memcpy(destPtr, buffer.baseAddress!, audioLength * MemoryLayout<Float>.stride)
        }

        // Pass the actual audio length, not the padded length
        let lengthArray = try createScalarArray(value: actualAudioLength)

        return try createFeatureProvider(features: [
            ("audio_signal", audioArray),
            ("audio_length", lengthArray),
        ])
    }

    private func prepareDecoderInput(
        hiddenState: MLMultiArray,
        cellState: MLMultiArray
    ) throws -> MLFeatureProvider {
        let targetArray = try createScalarArray(value: 0, shape: [1, 1])
        let targetLengthArray = try createScalarArray(value: 1)

        return try createFeatureProvider(features: [
            ("targets", targetArray),
            ("target_length", targetLengthArray),
            ("h_in", hiddenState),
            ("c_in", cellState),
        ])
    }

    public func reset() {
        Task { await sharedMLArrayCache.clear() }
    }

    public func cleanup() {
        asrModels = nil
        preprocessorModel = nil
        encoderModel = nil
        encoderLadder = []
        decoderModel = nil
        jointModel = nil
        Task { await sharedMLArrayCache.clear() }
        logger.info("AsrManager resources cleaned up")
    }

    internal func tdtDecodeWithTimings(
        encoderOutput: MLMultiArray,
        encoderSequenceLength: Int,
        actualAudioFrames: Int,
        originalAudioSamples: [Float],
        decoderState: inout TdtDecoderState,
        contextFrameAdjustment: Int = 0,
        isLastChunk: Bool = false,
        flushPendingTokens: Bool? = nil,
        globalFrameOffset: Int = 0,
        language: Language? = nil,
        emitTokensAfterGlobalFrame: Int? = nil,
        initialTimeIndexOverride: Int? = nil
    ) async throws -> TdtHypothesis {
        // Route to appropriate decoder based on model version
        guard let models = asrModels, let decoder_ = decoderModel, let joint = jointModel else {
            throw ASRError.notInitialized
        }

        // Adapt config to match the loaded model version
        // Step 1: Adapt blankId if needed (e.g. default 8192 but tdtJa needs 3072)
        var workingConfig = config
        if config.tdtConfig.blankId != models.version.blankId {
            let adaptedTdtConfig = TdtConfig(
                includeTokenDuration: config.tdtConfig.includeTokenDuration,
                maxSymbolsPerStep: config.tdtConfig.maxSymbolsPerStep,
                durationBins: config.tdtConfig.durationBins,
                blankId: models.version.blankId,
                boundarySearchFrames: config.tdtConfig.boundarySearchFrames,
                maxTokensPerChunk: config.tdtConfig.maxTokensPerChunk,
                consecutiveBlankLimit: config.tdtConfig.consecutiveBlankLimit
            )

            workingConfig = workingConfig.replacing(tdtConfig: adaptedTdtConfig)
        }

        // Step 2: Adapt encoderHiddenSize if needed (e.g. default 1024 but tdtCtc110m needs 512)
        let adaptedConfig: ASRConfig
        if workingConfig.encoderHiddenSize != models.version.encoderHiddenSize {
            adaptedConfig = workingConfig.replacing(encoderHiddenSize: models.version.encoderHiddenSize)
        } else {
            adaptedConfig = workingConfig
        }

        switch models.version {
        case .v2, .tdtCtc110m:
            if language != nil {
                logger.debug(
                    "Ignoring `language` hint: script filtering requires the v3 joint decoder; loaded model is \(models.version)."
                )
            }
            let decoder = TdtDecoderV2(config: adaptedConfig)
            return try await decoder.decodeWithTimings(
                encoderOutput: encoderOutput,
                encoderSequenceLength: encoderSequenceLength,
                actualAudioFrames: actualAudioFrames,
                decoderModel: decoder_,
                jointModel: joint,
                decoderState: &decoderState,
                contextFrameAdjustment: contextFrameAdjustment,
                isLastChunk: isLastChunk,
                globalFrameOffset: globalFrameOffset,
                punctuationTokenIds: punctuationTokenIds,
                emitTokensAfterGlobalFrame: emitTokensAfterGlobalFrame,
                initialTimeIndexOverride: initialTimeIndexOverride
            )
        case .v3, .redux, .ultra, .phonon2, .phonon25, .bark3, .bark3Clean:
            // Pass `vocabulary` unconditionally. `TdtDecoderV3.tokenLanguageFilter`
            // short-circuits when `language` is nil, so there's no cost to
            // forwarding vocab in the default path.
            let decoder = TdtDecoderV3(config: adaptedConfig)
            return try await decoder.decodeWithTimings(
                encoderOutput: encoderOutput,
                encoderSequenceLength: encoderSequenceLength,
                actualAudioFrames: actualAudioFrames,
                decoderModel: decoder_,
                jointModel: joint,
                decoderState: &decoderState,
                contextFrameAdjustment: contextFrameAdjustment,
                isLastChunk: isLastChunk,
                flushPendingTokens: flushPendingTokens,
                globalFrameOffset: globalFrameOffset,
                language: language,
                vocabulary: vocabulary,
                punctuationTokenIds: punctuationTokenIds,
                emitTokensAfterGlobalFrame: emitTokensAfterGlobalFrame,
                initialTimeIndexOverride: initialTimeIndexOverride,
                vocabularyTerms: customVocabularyTerms
            )
        case .tdtJa:
            // The Japanese model outputs Kanji / Hiragana / Katakana, none of
            // which are covered by the current Latin/Cyrillic filter.
            // Propagating `language` here would either be a no-op (if no
            // right-language top-K candidates exist) or — worse — silently
            // filter out valid Japanese tokens. Drop the hint and log at debug.
            if language != nil {
                logger.debug(
                    "Ignoring `language` hint for tdtJa: TokenLanguageFilter currently supports Latin/Cyrillic only; Japanese output is always kept."
                )
            }
            let decoder = TdtDecoderV3(config: adaptedConfig)
            return try await decoder.decodeWithTimings(
                encoderOutput: encoderOutput,
                encoderSequenceLength: encoderSequenceLength,
                actualAudioFrames: actualAudioFrames,
                decoderModel: decoder_,
                jointModel: joint,
                decoderState: &decoderState,
                contextFrameAdjustment: contextFrameAdjustment,
                isLastChunk: isLastChunk,
                flushPendingTokens: flushPendingTokens,
                globalFrameOffset: globalFrameOffset,
                punctuationTokenIds: punctuationTokenIds,
                emitTokensAfterGlobalFrame: emitTokensAfterGlobalFrame,
                initialTimeIndexOverride: initialTimeIndexOverride
            )
        }
    }

    /// Transcribe audio from an AVAudioPCMBuffer.
    ///
    /// Performs speech-to-text transcription on the provided audio buffer.
    ///
    /// - Parameters:
    ///   - audioBuffer: The audio buffer to transcribe
    ///   - decoderState: The TDT decoder state to use and update during transcription
    ///   - language: Optional language hint for script-aware token filtering (v3 only).
    ///     When set, top-K tokens that don't match the language's script are skipped
    ///     in favor of matching candidates. Silently ignored for v2 / tdtCtc110m / tdtJa.
    /// - Returns: An ASRResult containing the transcribed text and token timings
    /// - Throws: ASRError if transcription fails or models are not initialized
    public func transcribe(
        _ audioBuffer: AVAudioPCMBuffer,
        decoderState: inout TdtDecoderState,
        language: Language? = nil
    ) async throws -> ASRResult {
        try await withTranscriptionProgress { emitter in
            let samples = try audioConverter.resampleBuffer(audioBuffer)
            return try await transcribeWithState(
                samples, decoderState: &decoderState, language: language, emitter: emitter)
        }
    }

    /// Transcribe audio from a file URL.
    ///
    /// Performs speech-to-text transcription on the audio file at the provided URL.
    ///
    /// For large files (exceeding `config.streamingThreshold`), automatically uses disk-backed processing
    /// to maintain constant memory usage regardless of file size.
    ///
    /// - Parameters:
    ///   - url: The URL to the audio file
    ///   - decoderState: The TDT decoder state to use and update during transcription
    ///   - language: Optional language hint for script-aware token filtering (v3 only).
    ///     When set, top-K tokens that don't match the language's script are skipped
    ///     in favor of matching candidates. Silently ignored for v2 / tdtCtc110m / tdtJa.
    /// - Returns: An ASRResult containing the transcribed text and token timings
    /// - Throws: ASRError if transcription fails, models are not initialized, or the file cannot be read
    public func transcribe(
        _ url: URL, decoderState: inout TdtDecoderState, language: Language? = nil
    ) async throws -> ASRResult {
        try await withTranscriptionProgress { emitter in
            // Check file size to decide streaming vs memory loading
            if config.streamingEnabled {
                let audioFile = try AVAudioFile(forReading: url)
                let inputFormat = audioFile.processingFormat
                let sampleRateRatio = Double(config.sampleRate) / inputFormat.sampleRate
                let estimatedSamples = Int((Double(audioFile.length) * sampleRateRatio).rounded(.up))

                if estimatedSamples > config.streamingThreshold {
                    return try await processDiskBacked(url, language: language, emitter: emitter)
                }
            }

            let audioFloatArray = try audioConverter.resampleAudioFile(url)
            return try await transcribeWithState(
                audioFloatArray, decoderState: &decoderState, language: language, emitter: emitter)
        }
    }

    /// Transcribe audio from a file URL using disk-backed chunked processing.
    ///
    /// Memory-efficient transcription that memory-maps the file and processes audio in chunks,
    /// maintaining constant memory usage (~1.2MB) regardless of file size. Ideal for long audio files.
    ///
    /// - Parameters:
    ///   - url: The URL to the audio file
    ///   - decoderState: The TDT decoder state to use and update during transcription
    ///   - language: Optional language hint for script-aware token filtering (v3 only).
    ///     When set, top-K tokens that don't match the language's script are skipped
    ///     in favor of matching candidates. Silently ignored for v2 / tdtCtc110m / tdtJa.
    /// - Returns: An ASRResult containing the transcribed text and token timings
    /// - Throws: ASRError if transcription fails, models are not initialized, or the file cannot be read
    public func transcribeDiskBacked(
        _ url: URL, decoderState: inout TdtDecoderState, language: Language? = nil
    ) async throws -> ASRResult {
        try await withTranscriptionProgress { emitter in
            try await processDiskBacked(url, language: language, emitter: emitter)
        }
    }

    private func processDiskBacked(_ url: URL, language: Language?, emitter: ProgressEmitter?) async throws -> ASRResult
    {
        guard isAvailable else { throw ASRError.notInitialized }

        let startTime = Date()

        // Create a disk-backed source for memory-efficient access
        let factory = AudioSourceFactory()
        let (sampleSource, _) = try factory.makeDiskBackedSource(
            from: url,
            targetSampleRate: config.sampleRate,
            resamplerQuality: config.resamplerQuality
        )

        defer { sampleSource.cleanup() }
        let minimumRequiredSamples = ASRConstants.minimumRequiredSamples(forSampleRate: config.sampleRate)
        guard sampleSource.sampleCount >= minimumRequiredSamples else { throw ASRError.invalidAudioData }

        let processor = ChunkProcessor(sampleSource: sampleSource)
        return try await processor.process(
            using: self,
            startTime: startTime,
            progressHandler: { await emitter?.report(progress: $0) },
            language: language
        )
    }

    /// Transcribe audio from raw float samples.
    ///
    /// Performs speech-to-text transcription on raw audio samples at 16kHz.
    ///
    /// - Parameters:
    ///   - audioSamples: Array of 16-bit audio samples at 16kHz
    ///   - decoderState: The TDT decoder state to use and update during transcription
    ///   - language: Optional language hint for script-aware token filtering (v3 only).
    ///     When set, top-K tokens that don't match the language's script are skipped
    ///     in favor of matching candidates. Silently ignored for v2 / tdtCtc110m / tdtJa.
    ///   - reuse: Optional context for repeated calls on one growing recording (previews, then a final
    ///     pass). Windows byte-identical to ones decoded earlier through the same context are not decoded
    ///     again; see ``BatchWindowReuseContext``. `nil` (the default) decodes every window.
    /// - Note: Subscribe to `transcriptionProgressStream` before calling this method to observe progress.
    /// - Returns: An ASRResult containing the transcribed text and token timings
    /// - Throws: ASRError if transcription fails or models are not initialized
    public func transcribe(
        _ audioSamples: [Float],
        decoderState: inout TdtDecoderState,
        language: Language? = nil,
        reuse: BatchWindowReuseContext? = nil
    ) async throws -> ASRResult {
        try await withTranscriptionProgress { emitter in
            try await transcribeWithState(
                audioSamples, decoderState: &decoderState, language: language, reuse: reuse?.cache, emitter: emitter)
        }
    }

    private func withTranscriptionProgress(
        _ transcribe: (ProgressEmitter?) async throws -> ASRResult
    ) async throws -> ASRResult {
        guard await progressEmitter.claimSession() else { return try await transcribe(nil) }
        do {
            let result = try await transcribe(progressEmitter)
            await progressEmitter.finishSession()
            return result
        } catch {
            await progressEmitter.failSession(error)
            throw error
        }
    }

    nonisolated internal func normalizedTimingToken(_ token: String) -> String {
        token.replacingOccurrences(of: ASRConstants.sentencePieceWordBoundary, with: " ")
    }

    /// Decode token IDs to text using SentencePiece conventions.
    internal func convertTokensToText(_ tokenIds: [Int]) -> String {
        guard !tokenIds.isEmpty else { return "" }

        let tokens = tokenIds.compactMap { vocabulary[$0] }.filter {
            !$0.isEmpty && $0 != ASRConstants.sentencePieceUnknownToken
        }
        return tokens.joined()
            .replacingOccurrences(of: ASRConstants.sentencePieceWordBoundary, with: " ")
            .trimmingCharacters(in: .whitespaces)
    }

    nonisolated internal func extractFeatureValue(
        from provider: MLFeatureProvider, key: String, errorMessage: String
    ) throws -> MLMultiArray {
        guard let value = provider.featureValue(for: key)?.multiArrayValue else {
            throw ASRError.processingFailed(errorMessage)
        }
        return value
    }

    nonisolated internal func extractFeatureValues(
        from provider: MLFeatureProvider, keys: [(key: String, errorSuffix: String)]
    ) throws -> [String: MLMultiArray] {
        var results: [String: MLMultiArray] = [:]
        for (key, errorSuffix) in keys {
            results[key] = try extractFeatureValue(
                from: provider, key: key, errorMessage: "Invalid \(errorSuffix)")
        }
        return results
    }
}
