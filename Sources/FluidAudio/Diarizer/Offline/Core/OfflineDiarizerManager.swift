#if Diarizer
import Accelerate
@preconcurrency import CoreML
import Foundation
import OSLog

@available(macOS 14.0, iOS 17.0, *)
private enum OfflinePreparationWorkerResult: Sendable {
    case segmentation(SegmentationOutput, TimeInterval)
    case embeddings([TimedEmbedding], TimeInterval)
}

@available(macOS 14.0, iOS 17.0, *)
public final class OfflineDiarizerManager {
    private let logger = AppLogger(category: "OfflineDiarizer")
    private let config: OfflineDiarizerConfig

    // CoreML models are not Sendable but are used read-only after initialization.
    // We manage the safety ourselves by only writing during initialization.
    nonisolated(unsafe) private var models: OfflineDiarizerModels?
    /// Runs `embedSpans`; replaced with the models, like them only written during initialization.
    nonisolated(unsafe) private var spanEmbedder: OfflineSpanEmbedder?

    public init(config: OfflineDiarizerConfig = .default) {
        self.config = config
    }

    public func initialize(models: OfflineDiarizerModels) {
        if Self.isBnnsCrashProneOS(ProcessInfo.processInfo.operatingSystemVersion) {
            logger.warning(
                "macOS 14 has a known Apple BNNS bug that can crash offline "
                    + "diarization (EXC_BAD_ACCESS in libBNNS) when predictions run on the "
                    + "BNNS CPU path. Reproduced 1200/1200 with .cpuAndNeuralEngine on "
                    + "hosts without an ANE; serialization does not help. GPU-enabled "
                    + "routing (.all) is reported to stop reproduction but is unverified. "
                    + "Fixed in macOS 15. "
                    + "See https://github.com/FluidInference/FluidAudio/issues/878")
        }
        self.models = models
        self.spanEmbedder = OfflineSpanEmbedder(models: models, config: config)
        logger.info("Offline diarizer models initialized")
    }

    #if os(macOS)
    private static let runningOnMacOS = true
    #else
    private static let runningOnMacOS = false
    #endif

    /// macOS 14 carries an Apple BNNS bug that crashes Core ML predictions on
    /// the BNNS CPU path (`BNNSGraphContextExecute_v2` → `_platform_memmove`,
    /// #661/#878). Deterministic on machines without an ANE, intermittent on
    /// Apple Silicon when predictions fall back from the ANE. Serialization does
    /// not avoid it. The #878 matrix only tested `.cpuAndNeuralEngine`; its
    /// harness notes that GPU-enabled routing (`.all`) stops reproduction, which
    /// is unverified as a mitigation. Apple fixed it in macOS 15. iOS is
    /// unflagged — no reproduction has been reported on the iOS 17 line.
    static func isBnnsCrashProneOS(
        _ version: OperatingSystemVersion, onMacOS: Bool = runningOnMacOS
    ) -> Bool {
        onMacOS && version.majorVersion == 14
    }

    /// Ensure offline diarizer models are available, downloading and compiling them when needed.
    /// - Parameters:
    ///   - directory: Custom cache directory. Defaults to `OfflineDiarizerModels.defaultModelsDirectory()`.
    ///   - configuration: Optional CoreML configuration to use during compilation.
    ///   - forceRedownload: When `true`, the cached repo is deleted before attempting to load.
    public func prepareModels(
        directory: URL? = nil,
        configuration: MLModelConfiguration? = nil,
        forceRedownload: Bool = false
    ) async throws {
        if !forceRedownload, models != nil {
            logger.debug("Offline diarizer models already prepared; skipping load")
            return
        }

        let targetDirectory =
            directory?.standardizedFileURL
            ?? OfflineDiarizerModels.defaultModelsDirectory().standardizedFileURL

        if forceRedownload {
            do {
                try purgeDiarizerRepo(at: targetDirectory)
            } catch {
                logger.warning(
                    "Failed to purge diarizer cache during forced reload: \(error.localizedDescription)")
            }
        }

        do {
            let loadedModels = try await OfflineDiarizerModels.load(
                from: targetDirectory,
                configuration: configuration
            )
            initialize(models: loadedModels)
            await prewarmModelsIfNeeded(loadedModels)
            logger.info("Offline diarizer models loaded from \(targetDirectory.path)")
        } catch {
            logger.error(
                "Initial offline diarizer model load failed: \(error.localizedDescription)")
            logger.info("Attempting fallback download and compilation")

            do {
                try purgeDiarizerRepo(at: targetDirectory)
            } catch {
                logger.warning(
                    "Failed to remove cached diarizer repo before fallback: \(error.localizedDescription)")
            }

            do {
                let reloadedModels = try await OfflineDiarizerModels.load(
                    from: targetDirectory,
                    configuration: configuration
                )
                initialize(models: reloadedModels)
                await prewarmModelsIfNeeded(reloadedModels)

                let durationText = String(format: "%.2f", reloadedModels.compilationDuration)
                logger.info(
                    "Fallback download + compile completed in \(durationText)s at \(targetDirectory.path)")
            } catch {
                logger.error(
                    "Fallback offline diarizer model load failed: \(error.localizedDescription)")
                throw error
            }
        }
    }

    /// - Parameters:
    ///   - audio: Mono audio samples at the model's target sample rate.
    ///   - progressCallback: Optional callback receiving `(chunksProcessed, totalChunks)` after each segmentation chunk.
    public func process(
        audio: [Float], progressCallback: (@Sendable (Int, Int) -> Void)? = nil
    )
        async throws -> DiarizationResult
    {
        try await process(
            audioSource: ArrayAudioSampleSource(samples: audio),
            audioLoadingSeconds: 0,
            progressCallback: progressCallback
        )
    }

    /// Process audio from a file URL using memory-mapped streaming for efficiency.
    /// Automatically converts the audio to the target sample rate and processes in chunks.
    /// - Parameters:
    ///   - url: Path to the audio file.
    ///   - progressCallback: Optional callback receiving `(chunksProcessed, totalChunks)` after each segmentation chunk.
    /// - Returns: Diarization result with speaker segments
    public func process(
        _ url: URL, progressCallback: (@Sendable (Int, Int) -> Void)? = nil
    )
        async throws -> DiarizationResult
    {
        let factory = AudioSourceFactory()
        let (source, loadDuration) = try factory.makeDiskBackedSource(
            from: url,
            targetSampleRate: config.segmentation.sampleRate
        )
        defer { source.cleanup() }

        return try await process(
            audioSource: source,
            audioLoadingSeconds: loadDuration,
            progressCallback: progressCallback
        )
    }

    /// - Parameters:
    ///   - audioSource: Audio sample source to process.
    ///   - audioLoadingSeconds: Time spent loading/converting the audio, included in timing logs.
    ///   - progressCallback: Optional callback receiving `(chunksProcessed, totalChunks)` after each segmentation chunk.
    public func process(
        audioSource: AudioSampleSource,
        audioLoadingSeconds: TimeInterval,
        progressCallback: (@Sendable (Int, Int) -> Void)? = nil
    ) async throws -> DiarizationResult {
        let prepared = try await prepare(
            audioSource: audioSource,
            audioLoadingSeconds: audioLoadingSeconds,
            progressCallback: progressCallback
        )
        return try cluster(prepared)
    }

    /// Runs deterministic segmentation and embedding extraction over `audio`.
    ///
    /// - Parameters:
    ///   - audio: Mono audio samples at the model's target sample rate.
    ///   - progressCallback: Optional callback receiving `(chunksProcessed, totalChunks)` after each segmentation chunk.
    public func prepare(
        audio: [Float],
        progressCallback: (@Sendable (Int, Int) -> Void)? = nil
    ) async throws -> PreparedDiarization {
        try await prepare(
            audioSource: ArrayAudioSampleSource(samples: audio),
            audioLoadingSeconds: 0,
            progressCallback: progressCallback
        )
    }

    /// Runs deterministic segmentation and embedding extraction over `audioSource`.
    public func prepare(
        audioSource: AudioSampleSource,
        audioLoadingSeconds: TimeInterval = 0,
        progressCallback: (@Sendable (Int, Int) -> Void)? = nil
    ) async throws -> PreparedDiarization {
        try config.validate()
        if models == nil {
            try await prepareModels()
        }

        guard let models else {
            throw OfflineDiarizationError.modelNotLoaded("offline-diarizer")
        }

        let prepareStart = Date()
        let totalChunks = max(
            1, (audioSource.sampleCount + config.samplesPerStep - 1) / config.samplesPerStep)

        let streamPair = AsyncThrowingStream<SegmentationChunk, Error>.makeStream()
        let chunkStream = streamPair.stream
        let chunkContinuation = streamPair.continuation

        let capturedModels = models
        let capturedConfig = config

        let results = try await withThrowingTaskGroup(
            of: OfflinePreparationWorkerResult.self,
            returning: (
                segmentation: (SegmentationOutput, TimeInterval),
                embeddings: ([TimedEmbedding], TimeInterval)
            ).self
        ) { group in
            group.addTask(priority: .userInitiated) { [capturedModels, capturedConfig] in
                let processor = OfflineSegmentationProcessor()
                let start = Date()
                do {
                    let segmentation = try await processor.process(
                        audioSource: audioSource,
                        segmentationModel: capturedModels.segmentationModel,
                        config: capturedConfig,
                        chunkHandler: { chunk in
                            progressCallback?(chunk.chunkIndex + 1, totalChunks)
                            switch chunkContinuation.yield(chunk) {
                            case .enqueued, .dropped:
                                return .continue
                            case .terminated:
                                return .stop
                            @unknown default:
                                return .stop
                            }
                        }
                    )
                    chunkContinuation.finish()
                    return .segmentation(
                        segmentation,
                        Date().timeIntervalSince(start)
                    )
                } catch {
                    chunkContinuation.finish(throwing: error)
                    throw error
                }
            }

            group.addTask(priority: .userInitiated) { [capturedModels, capturedConfig] in
                let extractor = OfflineEmbeddingExtractor(
                    fbankModel: capturedModels.fbankModel,
                    embeddingModel: capturedModels.embeddingModel,
                    pldaTransform: PLDATransform(
                        pldaRhoModel: capturedModels.pldaRhoModel,
                        psi: capturedModels.pldaPsi
                    ),
                    config: capturedConfig
                )
                let start = Date()
                let embeddings = try await extractor.extractEmbeddings(
                    audioSource: audioSource,
                    segmentationStream: chunkStream
                )
                return .embeddings(
                    embeddings,
                    Date().timeIntervalSince(start)
                )
            }

            var segmentationResult: (SegmentationOutput, TimeInterval)?
            var embeddingResult: ([TimedEmbedding], TimeInterval)?

            do {
                while let result = try await group.next() {
                    switch result {
                    case .segmentation(let segmentation, let duration):
                        segmentationResult = (segmentation, duration)
                    case .embeddings(let embeddings, let duration):
                        embeddingResult = (embeddings, duration)
                    }
                }
            } catch {
                group.cancelAll()
                chunkContinuation.finish(throwing: error)
                throw error
            }

            guard let segmentationResult, let embeddingResult else {
                throw OfflineDiarizationError.processingFailed(
                    "Offline preparation workers ended without complete results"
                )
            }
            return (segmentationResult, embeddingResult)
        }

        let segmentationResult = results.segmentation
        let embeddingResult = results.embeddings

        let (segmentation, segmentationTime) = segmentationResult
        logger.debug("Segmentation completed in \(segmentationTime)s (async)")

        let (timedEmbeddings, embeddingTime) = embeddingResult
        logger.debug("Embedding extraction produced \(timedEmbeddings.count) vectors in \(embeddingTime)s (async)")

        return PreparedDiarization(
            audioSource: audioSource,
            features: DiarizationFeatures(
                configurationKey: DiarizationFeatures.configurationKey(for: config),
                segmentation: segmentation,
                timedEmbeddings: timedEmbeddings
            ),
            audioLoadingSeconds: audioLoadingSeconds,
            segmentationSeconds: segmentationTime,
            embeddingExtractionSeconds: embeddingTime,
            prepareWallSeconds: Date().timeIntervalSince(prepareStart)
        )
    }

    /// Segmentation and embeddings for a single window of audio, at most
    /// `config.samplesPerWindow` samples, placed at time zero.
    ///
    /// For callers that diarize as audio arrives: prepare each window once, keep the
    /// features (they are `Codable`), join them with
    /// ``DiarizationFeatures/concatenating(_:startTimes:)`` and cluster with
    /// ``PreparedDiarization/init(features:audioSource:)``.
    ///
    /// Unlike `prepare(audio:)` on the same samples, it runs the segmentation model once
    /// rather than once per step, and a window shorter than the model's input keeps no
    /// speech in the padding past its end. Reconstruction still counts those padded
    /// frames when it averages speakers over time, so once later audio covers a short
    /// window's padding, prepare that window again with the longer audio. It also
    /// skips the zero-input warmup
    /// predictions, which would otherwise run on every call; use `prepareModels()` to
    /// prewarm explicitly.
    public func prepareWindow(audio: [Float]) async throws -> DiarizationFeatures {
        try Task.checkCancellation()
        try config.validate()
        if models == nil {
            try await prepareModels()
        }
        guard let models else {
            throw OfflineDiarizationError.modelNotLoaded("offline-diarizer")
        }
        guard !audio.isEmpty, audio.count <= config.samplesPerWindow else {
            throw OfflineDiarizationError.invalidConfiguration(
                "prepareWindow expects 1...\(config.samplesPerWindow) samples, got \(audio.count)")
        }

        let source = ArrayAudioSampleSource(samples: audio)
        let raw = try await OfflineSegmentationProcessor().process(
            audioSource: source,
            segmentationModel: models.segmentationModel,
            config: config,
            windowStarts: [0],
            warmUp: false
        )

        // The model always sees a full window; clear frames that lie in its zero padding.
        let audioSeconds = Double(audio.count) / Double(config.segmentation.sampleRate)
        let weights = raw.speakerWeights.map { frames in
            frames.enumerated().map { index, frame in
                Double(index + 1) * raw.frameDuration > audioSeconds
                    ? [Float](repeating: 0, count: frame.count) : frame
            }
        }
        let segmentation = SegmentationOutput(
            logProbs: raw.logProbs,
            speakerWeights: weights,
            numChunks: raw.numChunks,
            numFrames: raw.numFrames,
            numSpeakers: raw.numSpeakers,
            chunkOffsets: raw.chunkOffsets,
            frameDuration: raw.frameDuration
        )

        let extractor = OfflineEmbeddingExtractor(
            fbankModel: models.fbankModel,
            embeddingModel: models.embeddingModel,
            pldaTransform: PLDATransform(pldaRhoModel: models.pldaRhoModel, psi: models.pldaPsi, warmUp: false),
            config: config,
            warmUp: false
        )
        let embeddings = try await extractor.extractEmbeddings(audio: audio, segmentation: segmentation)
        try Task.checkCancellation()

        let features = DiarizationFeatures(
            configurationKey: DiarizationFeatures.configurationKey(for: config),
            segmentation: segmentation,
            timedEmbeddings: embeddings
        )
        try features.validate()
        return features
    }

    /// Clusters and reconstructs a prepared diarization without repeating model inference.
    ///
    /// The receiving instance supplies its models and configuration, and must already be
    /// initialized. Reusing a prepared value is supported. Throws if the features were
    /// prepared with different feature settings (see `DiarizationFeatures.configurationKey`).
    public func cluster(_ prepared: PreparedDiarization) throws -> DiarizationResult {
        guard let models else {
            throw OfflineDiarizationError.modelNotLoaded("offline-diarizer")
        }
        guard prepared.features.configurationKey == DiarizationFeatures.configurationKey(for: config) else {
            throw OfflineDiarizationError.invalidConfiguration(
                "Diarization features were prepared with different settings")
        }

        let clusterPhaseStart = Date()
        let audioSource = prepared.audioSource
        let segmentation = prepared.segmentation
        let timedEmbeddings = prepared.timedEmbeddings

        let pldaTransform = PLDATransform(pldaRhoModel: models.pldaRhoModel, psi: models.pldaPsi)

        guard !timedEmbeddings.isEmpty else {
            throw OfflineDiarizationError.noSpeechDetected
        }

        let embeddingFeatures = timedEmbeddings.map { $0.embedding256.map { Double($0) } }
        let rhoFeatures = timedEmbeddings.map { $0.rho128 }

        let clusteringStart = Date()
        let trainingIndices = Self.selectTrainingEmbeddings(
            timedEmbeddings: timedEmbeddings,
            segmentation: segmentation
        )

        let trainingEmbeddings = trainingIndices.map { embeddingFeatures[$0] }
        let trainingRho = trainingIndices.map { rhoFeatures[$0] }

        logger.debug(
            "Clustering will train on \(trainingEmbeddings.count)/\(timedEmbeddings.count) embeddings (finite, clean speech)"
        )

        let initialClusters: [Int]
        if trainingEmbeddings.count >= 2 {
            initialClusters = AHCClustering().cluster(
                embeddingFeatures: trainingEmbeddings,
                threshold: config.clusteringThreshold
            )
        } else {
            initialClusters = Array(repeating: 0, count: trainingEmbeddings.count)
        }

        let vbxOutput: VBxOutput
        if !trainingRho.isEmpty, !initialClusters.isEmpty {
            let hasConstraints =
                config.clustering.numSpeakers != nil
                || config.clustering.minSpeakers != nil
                || config.clustering.maxSpeakers != nil

            let constraints: SpeakerCountConstraints? =
                hasConstraints
                ? SpeakerCountConstraints.resolve(
                    numEmbeddings: trainingEmbeddings.count,
                    numSpeakers: config.clustering.numSpeakers,
                    minSpeakers: config.clustering.minSpeakers,
                    maxSpeakers: config.clustering.maxSpeakers
                )
                : nil

            vbxOutput = VBxClustering(config: config, pldaTransform: pldaTransform).refineWithConstraints(
                rhoFeatures: trainingRho,
                trainingEmbeddings: trainingEmbeddings,
                initialClusters: initialClusters,
                constraints: constraints
            )
        } else {
            vbxOutput = VBxOutput(
                gamma: [],
                pi: [],
                hardClusters: [initialClusters],
                centroids: [],
                numClusters: initialClusters.max().map { $0 + 1 } ?? 0,
                elbos: []
            )
        }

        let (centroids, assignments) = clusterAssignments(
            vbxOutput: vbxOutput,
            trainingEmbeddings: trainingEmbeddings,
            embeddingFeatures: embeddingFeatures,
            initialClusters: initialClusters,
            chunkIndices: timedEmbeddings.map(\.chunkIndex)
        )

        let chunkAssignments = buildChunkAssignments(
            segmentation: segmentation,
            timedEmbeddings: timedEmbeddings,
            assignments: assignments,
            clusterCount: centroids.count
        )

        let clusteringTime = Date().timeIntervalSince(clusteringStart)
        if !assignments.isEmpty {
            let histogram = assignments.reduce(into: [:]) { partialResult, cluster in
                partialResult[cluster, default: 0] += 1
            }
            logger.debug(
                "Clustering completed in \(clusteringTime)s with \(centroids.count) centroids (assignment histogram: \(histogram))"
            )
        } else {
            logger.debug("Clustering completed in \(clusteringTime)s with no assignments")
        }

        // Zero-vote runs carry no clustering evidence, so reconstruction re-embeds their
        // exact audio span to pick a speaker. Extraction needs models + audio, which the
        // reconstruction helper doesn't own — hand it a closure instead.
        let spanEmbedder: ((Double, Double) -> [Float]?)?
        if config.zeroVoteReembed.enabled, !centroids.isEmpty {
            let extractor = OfflineEmbeddingExtractor(
                fbankModel: models.fbankModel,
                embeddingModel: models.embeddingModel,
                pldaTransform: pldaTransform,
                config: config
            )
            spanEmbedder = { startSeconds, endSeconds in
                try? extractor.embedSpan(
                    audioSource: audioSource,
                    startSeconds: startSeconds,
                    endSeconds: endSeconds
                )
            }
        } else {
            spanEmbedder = nil
        }

        let reconstruction = OfflineReconstruction(config: config)
        let segments = reconstruction.buildSegments(
            segmentation: segmentation,
            hardClusters: chunkAssignments,
            centroids: centroids,
            spanEmbedder: spanEmbedder
        )

        let speakerDatabase = reconstruction.buildSpeakerDatabase(segments: segments)

        if let exportPath = config.embeddingExportPath {
            try exportEmbeddings(
                embeddings: timedEmbeddings,
                assignments: assignments,
                path: exportPath
            )
        }

        let publicChunkEmbeddings: [ChunkEmbedding]? =
            config.exposeChunkEmbeddings
            ? Self.buildPublicChunkEmbeddings(
                timedEmbeddings: timedEmbeddings,
                assignments: assignments,
                logger: logger
            )
            : nil

        // Total pipeline wall time: the prepare phase plus this cluster phase. When called
        // back-to-back via `process(...)` this equals the pre-split single-call measurement.
        let totalProcessing = prepared.prepareWallSeconds + Date().timeIntervalSince(clusterPhaseStart)
        let timings = PipelineTimings(
            modelCompilationSeconds: models.compilationDuration,
            audioLoadingSeconds: prepared.audioLoadingSeconds,
            segmentationSeconds: prepared.segmentationSeconds,
            embeddingExtractionSeconds: prepared.embeddingExtractionSeconds,
            speakerClusteringSeconds: clusteringTime,
            postProcessingSeconds: max(
                0,
                totalProcessing - prepared.segmentationSeconds - prepared.embeddingExtractionSeconds
                    - clusteringTime
            )
        )

        return DiarizationResult(
            segments: segments,
            speakerDatabase: speakerDatabase,
            chunkEmbeddings: publicChunkEmbeddings,
            timings: timings
        )
    }

    /// Embeds time spans of `audioSource` directly, without segmentation or clustering.
    ///
    /// Returns one raw (not L2-normalized) 256-dim speaker embedding per span, in order: the same
    /// kind of vector as `DiarizationResult.speakerDatabase` values. Use it when the speaker turns
    /// are already known, e.g. to get a voice embedding per turn from another diarizer's output.
    ///
    /// Each span is repeated to fill the model window and every frame is weighted, so only the
    /// span's own audio counts. Spans longer than a window are cut into equal pieces of at most
    /// one window and their embeddings averaged. Predictions run in batches of up to
    /// `embedding.batchSize` windows.
    ///
    /// The Core ML work runs off the caller's executor, and calls on one manager run one at a
    /// time (they share its models). Cancellation is checked between batches. Don't call it
    /// while `process(audio:)` or `prepare` is running on the same manager.
    ///
    /// - Parameters:
    ///   - audioSource: Mono audio at the model's sample rate.
    ///   - spans: Time spans in seconds; each must be finite and start within the audio.
    /// - Returns: One embedding per span.
    /// - Throws: `OfflineDiarizationError.invalidSpan` for a non-finite or reversed span or one
    ///   that starts after the audio ends, `.processingFailed` for a span with no samples, and
    ///   `.invalidConfiguration` / `.invalidBatchSize` when the config doesn't validate.
    public func embedSpans(
        audioSource: AudioSampleSource,
        spans: [Range<TimeInterval>]
    ) async throws -> [[Float]] {
        try config.validate()
        if models == nil {
            try await prepareModels()
        }
        guard let spanEmbedder else {
            throw OfflineDiarizationError.modelNotLoaded("offline-diarizer")
        }
        return try await spanEmbedder.embedSpans(audioSource: audioSource, spans: spans)
    }

    /// Map the internal `[TimedEmbedding] + assignments` pair to the public
    /// `[ChunkEmbedding]` representation. Speaker IDs follow the same
    /// "S\(cluster + 1)" convention used by `OfflineReconstruction.buildSegments`,
    /// so chunk embeddings can be aligned to `DiarizationResult.segments[*].speakerId`
    /// by string equality.
    ///
    /// Returns `[]` if the input arrays disagree on length — this is treated as
    /// a logged invariant violation so an unexpected mismatch surfaces in
    /// production logs rather than silently breaking the public API contract.
    ///
    /// `internal` so unit tests in `OfflineModuleTests` can exercise the
    /// mapping without needing a full pipeline run.
    static func buildPublicChunkEmbeddings(
        timedEmbeddings: [TimedEmbedding],
        assignments: [Int],
        logger: AppLogger
    ) -> [ChunkEmbedding] {
        guard timedEmbeddings.count == assignments.count else {
            logger.warning(
                "buildPublicChunkEmbeddings: timedEmbeddings.count (\(timedEmbeddings.count)) "
                    + "!= assignments.count (\(assignments.count)); chunkEmbeddings will be empty"
            )
            return []
        }
        return zip(timedEmbeddings, assignments).map { te, cluster in
            ChunkEmbedding(
                speakerId: "S\(cluster + 1)",
                chunkIndex: te.chunkIndex,
                speakerIndex: te.speakerIndex,
                startTimeSeconds: te.startTime,
                endTimeSeconds: te.endTime,
                embedding256: te.embedding256,
                rho128: te.rho128
            )
        }
    }

    private func purgeDiarizerRepo(at baseDirectory: URL) throws {
        let repoDirectory = baseDirectory.appendingPathComponent(
            Repo.diarizer.folderName,
            isDirectory: true
        )
        if FileManager.default.fileExists(atPath: repoDirectory.path) {
            try FileManager.default.removeItem(at: repoDirectory)
        }
    }

    private func prewarmModelsIfNeeded(_ models: OfflineDiarizerModels) async {
        do {
            let start = Date()
            try await prewarmSegmentationModel(models.segmentationModel)
            let elapsed = Date().timeIntervalSince(start)
            let elapsedString = String(format: "%.3f", elapsed)
            logger.debug("Segmentation model prewarmed in \(elapsedString)s")
        } catch {
            logger.debug("Segmentation prewarm skipped: \(error.localizedDescription)")
        }

        do {
            let start = Date()
            try await prewarmEmbeddingStack(models: models)
            let elapsed = Date().timeIntervalSince(start)
            let elapsedString = String(format: "%.3f", elapsed)
            logger.debug("Embedding stack prewarmed in \(elapsedString)s")
        } catch {
            logger.debug("Embedding prewarm skipped: \(error.localizedDescription)")
        }
    }

    /// Prewarm the segmentation model using Core ML's async prediction API.
    ///
    /// The original implementation invoked `MLModel.prediction(from:options:)` synchronously,
    /// which blocks the current thread while waiting for compute units on the Neural Engine.
    /// When the ANE is contended (for example after model compilation), the synchronous call
    /// can hang indefinitely because there is no way to specify a timeout. iOS 17 introduces
    /// an asynchronous prediction API that integrates with Swift concurrency. By marking
    /// this method `async throws` and awaiting the prediction, we let the task yield while
    /// Core ML schedules the work, avoid deadlocks, and allow cancellation if the caller
    /// decides to abort prewarming.
    private func prewarmSegmentationModel(_ model: MLModel) async throws {
        let shape: [NSNumber] = [
            1,
            1,
            NSNumber(value: config.samplesPerWindow),
        ]
        let array = try MLMultiArray(shape: shape, dataType: .float32)
        let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
        vDSP_vclr(pointer, 1, vDSP_Length(array.count))

        let provider = ZeroCopyDiarizerFeatureProvider(
            features: ["audio": MLFeatureValue(multiArray: array)]
        )
        let options = MLPredictionOptions()
        array.prefetchToNeuralEngine()
        _ = try await model.prediction(from: provider, options: options)
    }

    private func prewarmEmbeddingStack(models: OfflineDiarizerModels) async throws {
        let extractor = OfflineEmbeddingExtractor(
            fbankModel: models.fbankModel,
            embeddingModel: models.embeddingModel,
            pldaTransform: PLDATransform(pldaRhoModel: models.pldaRhoModel, psi: models.pldaPsi),
            config: config
        )

        let dummyAudio = [Float](repeating: 0, count: config.samplesPerWindow)
        let dummySegmentation = SegmentationOutput(
            logProbs: [[[0]]],
            speakerWeights: [[[1.0]]],
            numChunks: 1,
            numFrames: 1,
            numSpeakers: 1,
            chunkOffsets: [0],
            frameDuration: max(1e-3, config.windowDuration)
        )

        _ = try await extractor.extractEmbeddings(
            audio: dummyAudio,
            segmentation: dummySegmentation
        )
    }

    /// pyannote's `min_active_ratio`: the share of a segmentation window a local
    /// speaker must occupy alone for their embedding to train the clusters.
    static let minimumCleanFrameRatio = 0.2

    /// Chooses the embeddings that train AHC and VBx, as pyannote's
    /// `BaseClustering.filter_embeddings` does: finite, and with the local speaker
    /// active alone in at least `minimumCleanFrameRatio` of the window's frames.
    /// Short or overlapped embeddings are still assigned to a cluster afterwards;
    /// they just don't shape the centroids.
    ///
    /// If fewer than two pass (a clip too short or overlapped for clean
    /// windows), falls back to every finite embedding (then every embedding),
    /// as before, rather than training on one embedding and forcing one speaker.
    static func selectTrainingEmbeddings(
        timedEmbeddings: [TimedEmbedding],
        segmentation: SegmentationOutput
    ) -> [Int] {
        var finite: [Int] = []
        var selected: [Int] = []
        finite.reserveCapacity(timedEmbeddings.count)
        selected.reserveCapacity(timedEmbeddings.count)

        for (index, embedding) in timedEmbeddings.enumerated() {
            guard embedding.embedding256.allSatisfy(\.isFinite) else { continue }
            finite.append(index)

            guard segmentation.speakerWeights.indices.contains(embedding.chunkIndex) else { continue }
            let frames = segmentation.speakerWeights[embedding.chunkIndex]
            guard !frames.isEmpty else { continue }
            var cleanFrames = 0
            for frame in frames where frame.indices.contains(embedding.speakerIndex) {
                // Segmentation weights are binary here (1 for each winning speaker).
                guard frame[embedding.speakerIndex] > 0.5 else { continue }
                if frame.lazy.filter({ $0 > 0.5 }).count == 1 { cleanFrames += 1 }
            }
            if Double(cleanFrames) >= minimumCleanFrameRatio * Double(frames.count) {
                selected.append(index)
            }
        }

        if selected.count >= 2 { return selected }
        if !finite.isEmpty { return finite }
        return Array(timedEmbeddings.indices)
    }

    /// Turns a VBx output into per-embedding cluster assignments.
    ///
    /// Split out of `cluster(_:)` so the centroid census and the assignment rule
    /// can be exercised together without CoreML models: given a `VBxOutput`, the
    /// rest of this stage is pure arithmetic. The speaker count a caller finally
    /// observes is `Set(assignments).count`, which is what speaker count
    /// constraints have to hold for.
    func clusterAssignments(
        vbxOutput: VBxOutput,
        trainingEmbeddings: [[Double]],
        embeddingFeatures: [[Double]],
        initialClusters: [Int],
        chunkIndices: [Int]
    ) -> (centroids: [[Double]], assignments: [Int]) {
        let centroidComputation = computeCentroids(
            trainingEmbeddings: trainingEmbeddings,
            vbxOutput: vbxOutput,
            initialClusters: initialClusters
        )
        var centroids = centroidComputation.centroids
        if centroids.isEmpty {
            centroids = computeFallbackCentroids(from: embeddingFeatures)
        }
        // pyannote parity: constrain co-chunk speakers to distinct clusters, but
        // not when the count was forced via K-Means — the constraint can then
        // artificially inflate the number of speakers.
        let useConstrainedAssignment =
            config.clustering.constrainedAssignment
            && !vbxOutput.wasAdjusted
            && centroids.count > 1
        let assignments: [Int]
        if useConstrainedAssignment {
            assignments = ConstrainedClusterAssignment.assign(
                scores: centroidScores(
                    embeddingFeatures: embeddingFeatures,
                    centroids: centroids
                ),
                chunkIndices: chunkIndices
            )
        } else {
            assignments = assignEmbeddings(
                embeddingFeatures: embeddingFeatures,
                centroids: centroids
            )
        }
        return (centroids, assignments)
    }

    private func computeCentroids(
        trainingEmbeddings: [[Double]],
        vbxOutput: VBxOutput,
        initialClusters: [Int]
    ) -> (centroids: [[Double]], mapping: [Int: Int]) {
        guard let dimension = trainingEmbeddings.first?.count else {
            return ([], [:])
        }

        // When K-Means was applied due to speaker count constraints,
        // use the K-Means centroids directly instead of computing from gamma/pi
        if vbxOutput.wasAdjusted, !vbxOutput.centroids.isEmpty {
            let mapping = Dictionary(
                uniqueKeysWithValues: (0..<vbxOutput.centroids.count).map { ($0, $0) }
            )
            return (vbxOutput.centroids, mapping)
        }

        let epsilon = 1e-7
        let gamma = vbxOutput.gamma
        let pi = vbxOutput.pi

        if !gamma.isEmpty, !pi.isEmpty {
            let activeSpeakers = pi.enumerated().filter { $0.element > epsilon }
            if !activeSpeakers.isEmpty {
                var centroids: [[Double]] = []
                centroids.reserveCapacity(activeSpeakers.count)
                var mapping: [Int: Int] = [:]

                for (index, speaker) in activeSpeakers.enumerated() {
                    let speakerIdx = speaker.offset
                    mapping[speakerIdx] = index
                    var numerator = [Double](repeating: 0, count: dimension)
                    var denominator = 0.0
                    let frameLimit = min(gamma.count, trainingEmbeddings.count)

                    for frameIdx in 0..<frameLimit {
                        let weight = gamma[frameIdx][speakerIdx]
                        guard weight > 0 else { continue }
                        denominator += weight
                        let embedding = trainingEmbeddings[frameIdx]
                        precondition(
                            embedding.count == dimension,
                            "Jagged training embeddings are not supported"
                        )
                        embedding.withUnsafeBufferPointer { sourcePointer in
                            numerator.withUnsafeMutableBufferPointer { destinationPointer in
                                guard
                                    let sourceBase = sourcePointer.baseAddress,
                                    let destinationBase = destinationPointer.baseAddress
                                else { return }
                                cblas_daxpy(
                                    Int32(dimension),
                                    weight,
                                    sourceBase,
                                    1,
                                    destinationBase,
                                    1
                                )
                            }
                        }
                    }

                    if denominator > 0 {
                        centroids.append(numerator.map { $0 / denominator })
                    } else {
                        centroids.append([Double](repeating: 0, count: dimension))
                    }
                }

                return (centroids, mapping)
            }
        }

        return computeCentroidsFromClusters(
            embeddings: trainingEmbeddings,
            clusters: initialClusters
        )
    }

    private func computeCentroidsFromClusters(
        embeddings: [[Double]],
        clusters: [Int]
    ) -> (centroids: [[Double]], mapping: [Int: Int]) {
        guard !embeddings.isEmpty, embeddings.count == clusters.count else {
            return ([], [:])
        }

        var grouped: [Int: (sum: [Double], count: Int)] = [:]
        for (embedding, cluster) in zip(embeddings, clusters) {
            if grouped[cluster] == nil {
                grouped[cluster] = (sum: [Double](repeating: 0, count: embedding.count), count: 0)
            }
            precondition(
                embedding.count == grouped[cluster]!.sum.count,
                "Jagged training embeddings are not supported"
            )
            var entry = grouped[cluster]!
            embedding.withUnsafeBufferPointer { sourcePointer in
                entry.sum.withUnsafeMutableBufferPointer { destinationPointer in
                    guard
                        let sourceBase = sourcePointer.baseAddress,
                        let destinationBase = destinationPointer.baseAddress
                    else { return }
                    cblas_daxpy(
                        Int32(embedding.count),
                        1.0,
                        sourceBase,
                        1,
                        destinationBase,
                        1
                    )
                }
            }
            entry.count += 1
            grouped[cluster] = entry
        }

        let sortedKeys = grouped.keys.sorted()
        var centroids: [[Double]] = []
        var mapping: [Int: Int] = [:]

        for (newIndex, key) in sortedKeys.enumerated() {
            mapping[key] = newIndex
            let entry = grouped[key]!
            if entry.count > 0 {
                centroids.append(entry.sum.map { $0 / Double(entry.count) })
            } else {
                centroids.append(entry.sum)
            }
        }

        return (centroids, mapping)
    }

    private func computeFallbackCentroids(from embeddings: [[Double]]) -> [[Double]] {
        guard let first = embeddings.first else { return [] }
        var accumulator = [Double](repeating: 0, count: first.count)
        for vector in embeddings {
            precondition(
                vector.count == first.count,
                "Jagged training embeddings are not supported"
            )
            vector.withUnsafeBufferPointer { sourcePointer in
                accumulator.withUnsafeMutableBufferPointer { destinationPointer in
                    guard
                        let sourceBase = sourcePointer.baseAddress,
                        let destinationBase = destinationPointer.baseAddress
                    else { return }
                    cblas_daxpy(
                        Int32(first.count),
                        1.0,
                        sourceBase,
                        1,
                        destinationBase,
                        1
                    )
                }
            }
        }
        var scale = 1.0 / Double(embeddings.count)
        accumulator.withUnsafeMutableBufferPointer { pointer in
            guard let baseAddress = pointer.baseAddress else { return }
            vDSP_vsmulD(
                baseAddress,
                1,
                &scale,
                baseAddress,
                1,
                vDSP_Length(first.count)
            )
        }
        return [accumulator]
    }

    /// Cosine similarity of every embedding against every centroid.
    private func centroidScores(
        embeddingFeatures: [[Double]],
        centroids: [[Double]]
    ) -> [[Double]] {
        let normalizedCentroids = centroids.map(normalize)
        return embeddingFeatures.map { embedding in
            let normalizedEmbedding = normalize(embedding)
            return normalizedCentroids.map { dot(normalizedEmbedding, $0) }
        }
    }

    private func assignEmbeddings(
        embeddingFeatures: [[Double]],
        centroids: [[Double]]
    ) -> [Int] {
        guard !embeddingFeatures.isEmpty else { return [] }
        guard !centroids.isEmpty else {
            return Array(repeating: 0, count: embeddingFeatures.count)
        }

        let scores = centroidScores(
            embeddingFeatures: embeddingFeatures,
            centroids: centroids
        )
        return scores.map { row in
            var bestIndex = 0
            var bestScore = -Double.infinity
            for (index, score) in row.enumerated() where score > bestScore {
                bestScore = score
                bestIndex = index
            }
            return bestIndex
        }
    }

    private func normalize(_ vector: [Double]) -> [Double] {
        guard !vector.isEmpty else { return vector }
        var sumSquares = 0.0
        vector.withUnsafeBufferPointer { pointer in
            guard let baseAddress = pointer.baseAddress else { return }
            vDSP_dotprD(
                baseAddress,
                1,
                baseAddress,
                1,
                &sumSquares,
                vDSP_Length(vector.count)
            )
        }
        if sumSquares <= 0 {
            return vector
        }
        var scale = 1.0 / sqrt(sumSquares)
        var normalized = [Double](repeating: 0, count: vector.count)
        vector.withUnsafeBufferPointer { sourcePointer in
            normalized.withUnsafeMutableBufferPointer { destinationPointer in
                guard
                    let sourceBase = sourcePointer.baseAddress,
                    let destinationBase = destinationPointer.baseAddress
                else { return }
                vDSP_vsmulD(
                    sourceBase,
                    1,
                    &scale,
                    destinationBase,
                    1,
                    vDSP_Length(vector.count)
                )
            }
        }
        return normalized
    }

    private func dot(_ lhs: [Double], _ rhs: [Double]) -> Double {
        guard lhs.count == rhs.count else { return 0 }
        if lhs.isEmpty { return 0 }
        var result = 0.0
        lhs.withUnsafeBufferPointer { lhsPointer in
            rhs.withUnsafeBufferPointer { rhsPointer in
                guard
                    let lhsBase = lhsPointer.baseAddress,
                    let rhsBase = rhsPointer.baseAddress
                else { return }
                vDSP_dotprD(
                    lhsBase,
                    1,
                    rhsBase,
                    1,
                    &result,
                    vDSP_Length(lhs.count)
                )
            }
        }
        return result
    }

    private func buildChunkAssignments(
        segmentation: SegmentationOutput,
        timedEmbeddings: [TimedEmbedding],
        assignments: [Int],
        clusterCount: Int
    ) -> [[Int]] {
        var matrix = Array(
            repeating: Array(repeating: -2, count: segmentation.numSpeakers),
            count: segmentation.numChunks
        )

        for (embedding, cluster) in zip(timedEmbeddings, assignments) {
            guard
                embedding.chunkIndex >= 0,
                embedding.chunkIndex < matrix.count,
                embedding.speakerIndex >= 0,
                embedding.speakerIndex < matrix[embedding.chunkIndex].count,
                cluster >= 0,
                cluster < clusterCount
            else {
                continue
            }
            matrix[embedding.chunkIndex][embedding.speakerIndex] = cluster
        }

        return matrix
    }

    private func exportEmbeddings(
        embeddings: [TimedEmbedding],
        assignments: [Int],
        path: String
    ) throws {
        struct ExportPayload: Codable {
            let chunkIndex: Int
            let speakerIndex: Int
            let startFrame: Int
            let endFrame: Int
            let startTime: Double
            let endTime: Double
            let embedding256: [Float]
            let rho128: [Double]
            let cluster: Int
        }

        var payload: [ExportPayload] = []
        payload.reserveCapacity(embeddings.count)
        for (index, embedding) in embeddings.enumerated() {
            let cluster =
                assignments.indices.contains(index)
                ? assignments[index] : -1
            payload.append(
                ExportPayload(
                    chunkIndex: embedding.chunkIndex,
                    speakerIndex: embedding.speakerIndex,
                    startFrame: embedding.startFrame,
                    endFrame: embedding.endFrame,
                    startTime: embedding.startTime,
                    endTime: embedding.endTime,
                    embedding256: embedding.embedding256,
                    rho128: embedding.rho128,
                    cluster: cluster
                )
            )
        }

        let data = try JSONEncoder().encode(payload)
        let url = URL(fileURLWithPath: path)
        try data.write(to: url)
        logger.info("Exported \(payload.count) embeddings to \(path)")
    }
}

/// Owns the extractor `embedSpans` uses. Being an actor, it runs one call at a time on the shared
/// Core ML models and keeps that synchronous work off the caller's executor; the extractor (model
/// descriptions, shapes, no PLDA) is built on first use and kept.
@available(macOS 14.0, iOS 17.0, *)
private actor OfflineSpanEmbedder {
    private let models: OfflineDiarizerModels
    private let config: OfflineDiarizerConfig
    private var extractor: OfflineEmbeddingExtractor?

    init(models: OfflineDiarizerModels, config: OfflineDiarizerConfig) {
        self.models = models
        self.config = config
    }

    func embedSpans(audioSource: AudioSampleSource, spans: [Range<TimeInterval>]) throws -> [[Float]] {
        let extractor =
            self.extractor
            ?? OfflineEmbeddingExtractor(
                fbankModel: models.fbankModel,
                embeddingModel: models.embeddingModel,
                pldaTransform: nil,
                config: config
            )
        self.extractor = extractor
        return try extractor.embedSpans(audioSource: audioSource, spans: spans)
    }
}

#endif
