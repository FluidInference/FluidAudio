#if Diarizer
import Foundation

/// The model output that `cluster(_:)` consumes, without the audio: segmentation for
/// each window and a PLDA-ready embedding for each local speaker.
///
/// Features are `Codable`, so a caller can keep them and cluster again later without
/// re-running the models, and windows prepared at different times can be joined with
/// ``concatenating(_:startTimes:)``. They only make sense with the models and feature
/// settings that produced them: ``configurationKey`` records the settings and the
/// model files. Stored features keep only what clustering reads: segmentation
/// log-probabilities and per-frame embedding weights are left out.
@available(macOS 13.0, iOS 16.0, *)
public struct DiarizationFeatures: Sendable, Codable {
    /// Bumped when the stored layout changes; older data fails to decode.
    public static let currentFormatVersion = 1

    public let formatVersion: Int

    /// The feature settings these were prepared with.
    /// `OfflineDiarizerManager.cluster(_:)` refuses features with a different key.
    public let configurationKey: String

    public let segmentation: SegmentationOutput

    let timedEmbeddings: [TimedEmbedding]

    public var windowCount: Int { segmentation.numChunks }

    public var embeddingCount: Int { timedEmbeddings.count }

    init(configurationKey: String, segmentation: SegmentationOutput, timedEmbeddings: [TimedEmbedding]) {
        self.formatVersion = Self.currentFormatVersion
        self.configurationKey = configurationKey
        self.segmentation = segmentation
        self.timedEmbeddings = timedEmbeddings
    }

    private enum CodingKeys: String, CodingKey {
        case formatVersion, configurationKey, segmentation, timedEmbeddings
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        formatVersion = try container.decode(Int.self, forKey: .formatVersion)
        // Check the version before the payload, whose layout it defines.
        guard formatVersion == Self.currentFormatVersion else {
            throw DecodingError.dataCorruptedError(
                forKey: .formatVersion, in: container,
                debugDescription: "Unsupported diarization features format \(formatVersion)")
        }
        configurationKey = try container.decode(String.self, forKey: .configurationKey)
        segmentation = try container.decode(SegmentationOutput.self, forKey: .segmentation)
        timedEmbeddings = try container.decode([TimedEmbedding].self, forKey: .timedEmbeddings)
        do {
            try validate()
        } catch {
            throw DecodingError.dataCorrupted(
                .init(codingPath: decoder.codingPath, debugDescription: "\(error)", underlyingError: error))
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(formatVersion, forKey: .formatVersion)
        try container.encode(configurationKey, forKey: .configurationKey)
        // `cluster(_:)` never reads the log-probabilities (589 x 7 per window).
        try container.encode(
            SegmentationOutput(
                logProbs: [],
                speakerWeights: segmentation.speakerWeights,
                numChunks: segmentation.numChunks,
                numFrames: segmentation.numFrames,
                numSpeakers: segmentation.numSpeakers,
                chunkOffsets: segmentation.chunkOffsets,
                frameDuration: segmentation.frameDuration
            ),
            forKey: .segmentation)
        try container.encode(timedEmbeddings, forKey: .timedEmbeddings)
    }

    /// The settings that change what segmentation and embedding extraction produce,
    /// and the model files that produce it (a fixed model ships under a new file name).
    /// Clustering and reconstruction settings, the whole-file step and the speech
    /// onset threshold (the powerset segmentation ignores it) are left out: they can
    /// differ between preparing and clustering.
    static func configurationKey(for config: OfflineDiarizerConfig) -> String {
        var parts = [
            "window=\(config.segmentation.windowDurationSeconds)",
            "rate=\(config.segmentation.sampleRate)",
            "excludeOverlap=\(config.embedding.excludeOverlap)",
            "minSegment=\(config.embedding.minSegmentDurationSeconds)",
            "skip=\(String(describing: config.embedding.skipStrategy))",
        ]
        // The ratio decides which embeddings exist. It is left out at the value it had
        // before it was configurable, so keys stored by earlier versions still match.
        if config.embedding.minActiveRatio != legacyMinActiveRatio {
            parts.append("minActiveRatio=\(config.embedding.minActiveRatio)")
        }
        parts.append("models=" + ModelNames.OfflineDiarizer.requiredModels.sorted().joined(separator: ","))
        return parts.joined(separator: ";")
    }

    /// `OfflineDiarizerConfig.Embedding.minActiveRatio` before it became configurable.
    private static let legacyMinActiveRatio: Float = 0.2

    /// Joins windows prepared separately into one timeline. Each part's chunk offsets
    /// and embedding times are shifted by its start time (seconds), and chunk indices
    /// are renumbered. Start times must be increasing; parts may overlap in time, as
    /// sliding windows do.
    public static func concatenating(
        _ parts: [DiarizationFeatures],
        startTimes: [TimeInterval]
    ) throws -> DiarizationFeatures {
        guard let first = parts.first, parts.count == startTimes.count,
            startTimes.allSatisfy({ $0.isFinite && $0 >= 0 }),
            zip(startTimes, startTimes.dropFirst()).allSatisfy({ $0 < $1 })
        else {
            throw OfflineDiarizationError.invalidConfiguration(
                "Diarization features need one increasing, non-negative start time per part")
        }

        let keepsLogProbs = parts.allSatisfy { !$0.segmentation.logProbs.isEmpty }
        var logProbs: [[[Float]]] = []
        var weights: [[[Float]]] = []
        var offsets: [Double] = []
        var embeddings: [TimedEmbedding] = []
        for (part, start) in zip(parts, startTimes) {
            guard part.configurationKey == first.configurationKey,
                part.segmentation.numFrames == first.segmentation.numFrames,
                part.segmentation.numSpeakers == first.segmentation.numSpeakers,
                part.segmentation.frameDuration == first.segmentation.frameDuration
            else {
                throw OfflineDiarizationError.invalidConfiguration(
                    "Diarization features were prepared with different settings")
            }
            let base = offsets.count
            // Stored parts carry no log-probabilities; keep them only if every part has them.
            if keepsLogProbs { logProbs += part.segmentation.logProbs }
            weights += part.segmentation.speakerWeights
            offsets += part.segmentation.chunkOffsets.map { $0 + start }
            embeddings += part.timedEmbeddings.map { $0.shifted(chunks: base, seconds: start) }
        }

        let joined = DiarizationFeatures(
            configurationKey: first.configurationKey,
            segmentation: SegmentationOutput(
                logProbs: logProbs,
                speakerWeights: weights,
                numChunks: offsets.count,
                numFrames: first.segmentation.numFrames,
                numSpeakers: first.segmentation.numSpeakers,
                chunkOffsets: offsets,
                frameDuration: first.segmentation.frameDuration
            ),
            timedEmbeddings: embeddings
        )
        try joined.validate()
        return joined
    }

    /// Checks the shapes `cluster(_:)` relies on, so damaged stored data fails here
    /// rather than as an out-of-range index later.
    func validate() throws {
        let s = segmentation
        func fail(_ reason: String) -> OfflineDiarizationError {
            .processingFailed("Invalid diarization features: \(reason)")
        }
        guard s.numChunks > 0, s.numFrames > 0, s.numSpeakers > 0 else { throw fail("empty segmentation") }
        guard s.frameDuration.isFinite, s.frameDuration > 0 else { throw fail("frame duration") }
        guard s.speakerWeights.count == s.numChunks, s.chunkOffsets.count == s.numChunks,
            s.logProbs.isEmpty || s.logProbs.count == s.numChunks
        else { throw fail("chunk count") }
        guard s.chunkOffsets.allSatisfy({ $0.isFinite && $0 >= 0 }) else { throw fail("chunk offsets") }
        for chunk in s.speakerWeights {
            guard chunk.count == s.numFrames else { throw fail("frame count") }
            for frame in chunk {
                guard frame.count == s.numSpeakers, frame.allSatisfy({ $0.isFinite && (0...1).contains($0) })
                else { throw fail("speaker weights") }
            }
        }
        for embedding in timedEmbeddings {
            guard (0..<s.numChunks).contains(embedding.chunkIndex),
                (0..<s.numSpeakers).contains(embedding.speakerIndex)
            else { throw fail("embedding index") }
            guard embedding.embedding256.count == 256, embedding.rho128.count == 128 else {
                throw fail("embedding size")
            }
            guard embedding.startTime.isFinite, embedding.endTime.isFinite,
                embedding.endTime >= embedding.startTime
            else { throw fail("embedding time") }
        }
    }
}

@available(macOS 13.0, iOS 16.0, *)
extension TimedEmbedding {
    func shifted(chunks: Int, seconds: Double) -> TimedEmbedding {
        TimedEmbedding(
            chunkIndex: chunkIndex + chunks,
            speakerIndex: speakerIndex,
            startFrame: startFrame,
            endFrame: endFrame,
            frameWeights: frameWeights,
            startTime: startTime + seconds,
            endTime: endTime + seconds,
            embedding256: embedding256,
            rho128: rho128
        )
    }
}
#endif
