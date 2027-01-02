@preconcurrency import AVFoundation
import Foundation

/// Live transcription with one TinyASR language pack.
///
/// The encoder keeps no state between calls. The sentence being spoken is transcribed again as audio arrives, with full
/// context, so its words can still change. A sentence becomes final when the speaker has finished it (the pack's
/// end-of-turn model, or a long pause) or when the next one has clearly started. This follows the reference runtime's
/// live session without its separate low-latency pass.
///
/// Call the methods one after another, like those of the other `StreamingAsrManager` engines.
public actor StreamingTinyAsrManager: StreamingAsrManager {
    public nonisolated var displayName: String { "TinyASR (\(pack.rawValue))" }

    private let pack: TinyAsrPack
    private let language: TinyAsrLanguage
    private let precision: TinyAsrEncoderPrecision
    private let beamWidth: Int
    private let withParagraphs: Bool
    private let converter = AudioConverter(sampleRate: Double(TinyAsrConfig.sampleRate))

    private var pipeline: TinyAsrPipeline?
    private var vad: VadManager?
    private var paragraphs: TinyAsrParagraphs?
    private var vocabulary: [CustomVocabularyTerm] = []
    private var vocabularyBias: NemotronVocabularyBias?
    private var partialCallback: (@Sendable (String) -> Void)?
    private var eouCallback: EouCallback?

    private var session = TinyAsrLiveSession()

    /// - Parameter withParagraphs: Lay the transcript `finish()` returns out in paragraphs.
    public init(
        pack: TinyAsrPack, language: TinyAsrLanguage, precision: TinyAsrEncoderPrecision = .fp16,
        beamWidth: Int = TinyAsrConfig.maxBeamWidth, withParagraphs: Bool = false
    ) {
        self.pack = pack
        self.language = language
        self.precision = precision
        self.beamWidth = beamWidth
        self.withParagraphs = withParagraphs
    }

    public func loadModels() async throws {
        guard pipeline == nil else { return }
        try loadModels(
            try await TinyAsrModels.downloadAndLoad(pack: pack, precision: precision), vad: await VadManager(),
            paragraphs: withParagraphs ? await TinyAsrParagraphs.load() : nil)
    }

    /// Uses models that are already loaded.
    public func loadModels(_ models: TinyAsrModels, vad: VadManager, paragraphs: TinyAsrParagraphs? = nil) throws {
        _ = try models.settings.index(of: language)
        let pipeline = try TinyAsrPipeline(models: models)
        self.pipeline = pipeline
        self.vad = vad
        self.paragraphs = paragraphs
        vocabularyBias = pipeline.vocabularyBias(for: vocabulary)
    }

    /// Names and rare words to listen for. Pass an empty list to clear it. Survives `reset()`.
    public func setCustomVocabulary(_ terms: [CustomVocabularyTerm]) {
        vocabulary = terms
        vocabularyBias = pipeline?.vocabularyBias(for: terms)
    }

    public func setPartialTranscriptCallback(_ callback: @escaping @Sendable (String) -> Void) {
        partialCallback = callback
    }

    /// Called with the transcript so far each time the speaker finishes.
    public func setEouCallback(_ callback: @escaping EouCallback) {
        eouCallback = callback
    }

    public func getPartialTranscript() -> String { session.transcript }

    /// The part of the transcript that no longer changes.
    public func getFinalTranscript() -> String { session.finalText }

    /// When each final word was said.
    public func getWordTimings() -> [WordTiming] { session.finalWords }

    public func appendAudio(_ buffer: AVAudioPCMBuffer) throws {
        appendSamples(try converter.resampleBuffer(buffer))
    }

    /// Appends 16 kHz mono samples in [-1, 1].
    public func appendSamples(_ samples: [Float]) {
        session.append(samples)
    }

    public func processBufferedAudio() async throws {
        try await processChunks()
        if session.isDecodeDue { try decode() }
        report()
    }

    public func finish() async throws -> String {
        session.padToWholeChunk(VadManager.chunkSize)
        try await processChunks()
        if session.hasUndecodedSpeech { try decode(isFinal: true) }
        session.finalizeOpenWords()
        report()
        return try paragraphs?.format(session.transcript, language: language) ?? session.transcript
    }

    public func reset() {
        session = TinyAsrLiveSession()
    }

    public func cleanup() {
        reset()
        pipeline = nil
        vad = nil
        paragraphs = nil
        vocabularyBias = nil
    }

    // MARK: - Private

    private func processChunks() async throws {
        guard let vad else { throw ASRError.notInitialized }
        while let chunk = session.nextChunk(VadManager.chunkSize) {
            let result = try await vad.processChunk(chunk, inputState: session.vadState)
            session.advance(by: chunk.count, probability: result.probability, vadState: result.outputState)
            guard try isSentenceOver() else { continue }
            if session.hasUndecodedSpeech { try decode() }
            session.endSentence(fullStop: try fullStop())
            eouCallback?(session.finalText)
        }
    }

    /// Asked at each chunk of silence after speech.
    private func isSentenceOver() throws -> Bool {
        guard let pipeline else { throw ASRError.notInitialized }
        guard session.hasSpoken, session.quietChunks > 0 else { return false }
        guard pipeline.models.endOfTurn != nil else {
            return session.quietChunks >= TinyAsrLiveSession.pauseChunksWithoutModel
        }
        switch session.quietChunks {
        case 1:
            session.saidFinished = try hasSpeakerFinished(pipeline)
            return false
        case 2:
            return try session.saidFinished || hasSpeakerFinished(pipeline)
        default:
            return session.quietChunks >= TinyAsrLiveSession.pauseChunks
        }
    }

    private func hasSpeakerFinished(_ pipeline: TinyAsrPipeline) throws -> Bool {
        try pipeline.endOfTurnProbability(audio: session.turnAudio, language: language) > 0.5
    }

    private func fullStop() throws -> String {
        guard let settings = pipeline?.models.settings else { throw ASRError.notInitialized }
        return settings.languages[try settings.index(of: language)].fullStop
    }

    /// Transcribes the open sentence again. One longer than a window is made final up to a cut, as in a recording.
    private func decode(isFinal: Bool = false) throws {
        guard let pipeline else { throw ASRError.notInitialized }
        while let region = session.openRegion() {
            try Task.checkCancellation()
            // Words heard mid-sentence are soon decoded again, so the slower beam waits for a pause or a cut.
            let isLong = region.audio.samples.count > TinyAsrConfig.maxWindowSamples
            let width = session.quietChunks > 0 || isLong || isFinal ? beamWidth : 1
            let window = Array(region.audio.samples.prefix(TinyAsrConfig.maxWindowSamples))
            let timings = try pipeline.windowTimings(
                in: window, startingAt: 0, language: language, beamWidth: width, bias: vocabularyBias)
            let isWhole = window.count == region.audio.samples.count
            session.update(with: timings, region: region, decodedSamples: isWhole ? nil : window.count)
            if isWhole { return }
        }
    }

    private func report() {
        guard session.hasNewText else { return }
        session.hasNewText = false
        partialCallback?(session.transcript)
    }
}
