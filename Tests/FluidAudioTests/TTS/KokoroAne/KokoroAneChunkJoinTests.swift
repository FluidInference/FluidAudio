#if TTS
import Foundation
import XCTest

@testable import FluidAudio

/// `KokoroAneSynthesisResult.droppingLeadingSilence`: the join handling for v3 sentence chunks.
final class KokoroAneChunkJoinTests: XCTestCase {

    /// A result of `frames` acoustic frames (600 samples each) whose per-frame peak
    /// level is `levels[frame]`, with the given BOS duration first.
    private func result(levels: [Float], durations: [Int32]) -> KokoroAneSynthesisResult {
        var samples: [Float] = []
        for level in levels {
            samples += (0..<600).map { level * ($0 % 2 == 0 ? 1 : -1) }
        }
        XCTAssertEqual(durations.reduce(0) { $0 + Int($1) }, levels.count)
        return KokoroAneSynthesisResult(
            samples: samples, sampleRate: 24_000, encoderTokens: durations.count, acousticFrames: levels.count,
            timings: KokoroAneStageTimings(), inputIds: Array(repeating: 0, count: durations.count),
            predictedDurations: durations, normalizedText: "text", phonemes: "ab", usedFastVocoder: true)
    }

    func testDropsSilentBosFramesAndKeepsTheOnset() {
        // BOS 5 frames: three silent, the word starts in the fourth.
        let original = result(levels: [0, 0, 0, 0.05, 0.1, 0.2, 0.2, 0, 0], durations: [5, 2, 1, 1])
        let trimmed = original.droppingLeadingSilence()
        XCTAssertEqual(trimmed.acousticFrames, 6)
        XCTAssertEqual(trimmed.predictedDurations, [2, 2, 1, 1])
        XCTAssertEqual(trimmed.samples, Array(original.samples[1800...]))
        XCTAssertEqual(trimmed.samples.count, trimmed.acousticFrames * 600)
        XCTAssertEqual(trimmed.inputIds, original.inputIds)
        XCTAssertEqual(trimmed.encoderTokens, original.encoderTokens)
        XCTAssertEqual(trimmed.normalizedText, "text")
        XCTAssertEqual(trimmed.phonemes, "ab")
        XCTAssertTrue(trimmed.usedFastVocoder)
    }

    func testNeverDropsPastTheBosDuration() {
        // Five silent frames but BOS is two: the frames after BOS belong to a word.
        let original = result(levels: [0, 0, 0, 0, 0, 0.1], durations: [2, 3, 1])
        let trimmed = original.droppingLeadingSilence()
        XCTAssertEqual(trimmed.acousticFrames, 4)
        XCTAssertEqual(trimmed.predictedDurations, [0, 3, 1])
    }

    func testFaintFirstFrameFollowsTheSecondButALoudOneStays() {
        // A faint burst in the first hop (CPU-route iSTFT, -48 dBFS) does not keep the silence.
        let burst = result(levels: [0.004, 0, 0, 0.1, 0.1], durations: [4, 1])
        XCTAssertEqual(burst.droppingLeadingSilence().predictedDurations, [1, 1])
        // Up to the -40 dBFS burst ceiling the first frame still follows the second.
        let belowCeiling = result(levels: [0.0099, 0, 0.1, 0.1], durations: [3, 1])
        XCTAssertEqual(belowCeiling.droppingLeadingSilence().predictedDurations, [1, 1])
        // At or above the ceiling the first frame is speech: it is never dropped, so a
        // silent second frame is a gap inside the utterance and stays too.
        for level in [Float(0.01), 0.011, 0.1] {
            let loud = result(levels: [level, 0, 0.1, 0.1], durations: [3, 1])
            XCTAssertEqual(loud.droppingLeadingSilence().predictedDurations, [3, 1], "\(level)")
            XCTAssertEqual(loud.droppingLeadingSilence().samples, loud.samples, "\(level)")
        }
        // A loud first frame with BOS of one frame: nothing to drop either.
        let single = result(levels: [0.1, 0.1], durations: [1, 1])
        XCTAssertEqual(single.droppingLeadingSilence().predictedDurations, [1, 1])
        // Silent first frame before an onset in the second: only the first goes.
        let onset = result(levels: [0, 0.1, 0.1, 0.1], durations: [3, 1])
        XCTAssertEqual(onset.droppingLeadingSilence().predictedDurations, [2, 1])
        // The ceiling is a parameter: raising it restores the old rule for the loud case.
        let raised = result(levels: [0.1, 0, 0.1, 0.1], durations: [3, 1])
        XCTAssertEqual(raised.droppingLeadingSilence(burstCeiling: 0.2).predictedDurations, [1, 1])
    }

    func testNothingToDropReturnsTheResultUnchanged() {
        let immediate = result(levels: [0.1, 0.1, 0.1], durations: [1, 2])
        XCTAssertEqual(immediate.droppingLeadingSilence().samples, immediate.samples)
        let noDurations = KokoroAneSynthesisResult(
            samples: Array(repeating: 0, count: 1200), sampleRate: 24_000, encoderTokens: 2, acousticFrames: 2,
            timings: KokoroAneStageTimings())
        XCTAssertEqual(noDurations.droppingLeadingSilence().samples.count, 1200)
        // A level just above the threshold is not silence.
        let quiet = result(levels: [0.0011, 0.0011, 0.1], durations: [2, 1])
        XCTAssertEqual(quiet.droppingLeadingSilence().acousticFrames, 3)
    }
}
#endif
