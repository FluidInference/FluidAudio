import XCTest

@testable import FluidAudio

/// pyannote `BaseClustering.filter_embeddings(min_active_ratio=0.2)`: an
/// embedding trains the clusters only if its local speaker is active alone in
/// at least 20% of the window's frames.
@available(macOS 14.0, iOS 17.0, *)
final class TrainingEmbeddingSelectionTests: XCTestCase {

    private func embedding(speaker: Int, value: Float = 1) -> TimedEmbedding {
        TimedEmbedding(
            chunkIndex: 0, speakerIndex: speaker, startFrame: 0, endFrame: 588,
            frameWeights: Array(repeating: 1, count: 589), startTime: 0, endTime: 10,
            embedding256: Array(repeating: value, count: 256), rho128: Array(repeating: 1, count: 128))
    }

    /// 589 frames: speaker 0 alone for 118 (20.03%), speaker 1 alone for 117
    /// (19.86%), both together for 354. Overlapped frames never count.
    private let segmentation: SegmentationOutput = {
        let frames =
            Array(repeating: [Float(1), 0, 0], count: 118)
            + Array(repeating: [Float(0), 1, 0], count: 117)
            + Array(repeating: [Float(1), 1, 0], count: 354)
        return SegmentationOutput(
            logProbs: [], speakerWeights: [frames], numChunks: 1,
            numFrames: 589, numSpeakers: 3, chunkOffsets: [0], frameDuration: 10.0 / 589)
    }()

    func testOnlySpeakersAloneForAFifthOfTheWindowTrain() {
        let selected = OfflineDiarizerManager.selectTrainingEmbeddings(
            timedEmbeddings: [
                embedding(speaker: 0), embedding(speaker: 1), embedding(speaker: 2), embedding(speaker: 0),
            ],
            segmentation: segmentation)
        XCTAssertEqual(selected, [0, 3])
    }

    func testNonFiniteEmbeddingsNeverTrain() {
        let selected = OfflineDiarizerManager.selectTrainingEmbeddings(
            timedEmbeddings: [embedding(speaker: 0, value: .nan), embedding(speaker: 0), embedding(speaker: 0)],
            segmentation: segmentation)
        XCTAssertEqual(selected, [1, 2])
    }

    func testFallsBackToFiniteEmbeddingsWhenNoneQualify() {
        let selected = OfflineDiarizerManager.selectTrainingEmbeddings(
            timedEmbeddings: [embedding(speaker: 1), embedding(speaker: 2, value: .nan), embedding(speaker: 2)],
            segmentation: segmentation)
        XCTAssertEqual(selected, [0, 2])
    }

    func testFallsBackWhenOnlyOneQualifies() {
        // One clean embedding would train a single cluster and merge every speaker.
        let selected = OfflineDiarizerManager.selectTrainingEmbeddings(
            timedEmbeddings: [embedding(speaker: 0), embedding(speaker: 1)],
            segmentation: segmentation)
        XCTAssertEqual(selected, [0, 1])
    }
}
