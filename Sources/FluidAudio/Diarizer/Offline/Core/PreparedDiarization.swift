#if Diarizer
import Foundation

/// Cacheable result of deterministic segmentation and embedding extraction.
///
/// Pass it to `OfflineDiarizerManager.cluster(_:)` to re-run clustering without repeating
/// model inference. To keep it beyond the audio's lifetime, store ``features`` and rebuild
/// with ``init(features:audioSource:)``.
@available(macOS 14.0, iOS 17.0, *)
public struct PreparedDiarization: Sendable {
    let audioSource: AudioSampleSource

    /// The model output, without the audio. `Codable`.
    public let features: DiarizationFeatures

    let audioLoadingSeconds: TimeInterval

    let segmentationSeconds: TimeInterval

    let embeddingExtractionSeconds: TimeInterval

    let prepareWallSeconds: TimeInterval

    var segmentation: SegmentationOutput { features.segmentation }

    var timedEmbeddings: [TimedEmbedding] { features.timedEmbeddings }

    public var embeddingCount: Int { features.embeddingCount }

    public var segmentationChunkCount: Int { features.windowCount }

    /// Pairs stored or concatenated features with their audio, on the same clock:
    /// time zero in the features is the source's first sample. The audio is read only
    /// when reconstruction re-embeds a span (`zeroVoteReembed`). Preparation timings
    /// are reported as zero.
    public init(features: DiarizationFeatures, audioSource: AudioSampleSource) {
        self.init(
            audioSource: audioSource,
            features: features,
            audioLoadingSeconds: 0,
            segmentationSeconds: 0,
            embeddingExtractionSeconds: 0,
            prepareWallSeconds: 0
        )
    }

    init(
        audioSource: AudioSampleSource,
        features: DiarizationFeatures,
        audioLoadingSeconds: TimeInterval,
        segmentationSeconds: TimeInterval,
        embeddingExtractionSeconds: TimeInterval,
        prepareWallSeconds: TimeInterval
    ) {
        self.audioSource = audioSource
        self.features = features
        self.audioLoadingSeconds = audioLoadingSeconds
        self.segmentationSeconds = segmentationSeconds
        self.embeddingExtractionSeconds = embeddingExtractionSeconds
        self.prepareWallSeconds = prepareWallSeconds
    }
}
#endif
