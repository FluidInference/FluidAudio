import XCTest

@testable import FluidAudio

final class CtcUnavailableAlignmentTests: XCTestCase {
    private func constrained(_ tokens: [Int], frames: [[Float]]) -> (score: Float, startFrame: Int, endFrame: Int) {
        CtcDPAlgorithm.ctcWordSpotConstrained(
            logProbs: frames, keywordTokens: tokens,
            searchStartFrame: 0, searchEndFrame: frames.count, blankId: 2)
    }

    func testInvalidTokenSentinelsNeverBecomeLengthEvidence() {
        let frames = Array(repeating: [Float]([-0.1, -1, -0.2]), count: 12)
        var scores: [Float] = []
        for count in [2, 3, 4] {
            let result = constrained(Array(repeating: 99, count: count), frames: frames)
            XCTAssertEqual(result.score, -.infinity)
            XCTAssertEqual(result.startFrame, 0)
            XCTAssertEqual(result.endFrame, 0)
            scores.append(result.score)
        }
        // Both directions seen on-device, plus every other token-count pair.
        for original in scores {
            for vocabulary in scores {
                XCTAssertNil(CtcScoreComparison.shouldReplace(original: original, vocabulary: vocabulary, boost: 4.5))
            }
        }
    }

    func testRepeatedTokensNeedAnInterveningBlank() {
        // T == N passes the coarse frame-count guard but cannot align [0, 0].
        let result = constrained([0, 0], frames: [[-0.1, -1, -0.2], [-0.1, -1, -0.2]])
        XCTAssertEqual(result.score, -.infinity)
        XCTAssertEqual(result.endFrame, 0)
    }

    func testImpossibleEmissionsAndEmptyWindowsAreUnavailable() {
        let impossible = Array(repeating: [Float]([-.infinity, -.infinity, 0]), count: 6)
        XCTAssertEqual(constrained([0, 1], frames: impossible).score, -.infinity)
        XCTAssertEqual(constrained([0], frames: []).score, -.infinity)
        XCTAssertEqual(constrained([], frames: [[-0.1, -1, -0.2]]).score, -.infinity)
    }

    func testMultipleNeverEmitsUnreachableEvenWithoutAThreshold() {
        for (tokens, frames) in [
            ([99, 99], Array(repeating: [Float]([-0.1, -1, -0.2]), count: 6)),
            ([0, 0], Array(repeating: [Float]([-0.1, -1, -0.2]), count: 2)),
        ] {
            for merge in [false, true] {
                let result = CtcDPAlgorithm.ctcWordSpotMultiple(
                    logProbs: frames, keywordTokens: tokens,
                    minScore: -.infinity, mergeOverlap: merge, blankId: 2)
                XCTAssertTrue(result.isEmpty)
            }
        }
    }

    func testHealthyAlignmentRetainsItsScoreAndCoordinates() {
        let result = constrained([0, 1], frames: [[-0.1, -10, -3], [-10, -0.2, -3]])
        XCTAssertEqual(result.score, -0.15, accuracy: 0.00001)
        XCTAssertEqual(result.startFrame, 0)
        XCTAssertEqual(result.endFrame, 2)
        let repeated = constrained([0, 0], frames: [[-0.1, -10, -3], [-10, -10, -0.2], [-0.1, -10, -3]])
        XCTAssertEqual(repeated.score, -0.2, accuracy: 0.00001)
    }

    func testNormalizationRejectsSentinelBeforeDividing() {
        for count in [0, 1, 2, 3, 4, 100] {
            for raw: Float in [-Float.greatestFiniteMagnitude, -.infinity, .infinity, .nan] {
                XCTAssertEqual(CtcDPAlgorithm.normalizedAlignmentScore(raw, tokenCount: count), -.infinity)
            }
        }
        XCTAssertEqual(CtcDPAlgorithm.normalizedAlignmentScore(-12, tokenCount: 3), -4)
        XCTAssertEqual(CtcDPAlgorithm.normalizedAlignmentScore(-12, tokenCount: 0), -12)
    }

    func testComparisonNeedsBothAlignmentsAndFiniteBoost() {
        for unavailable: Float in [-.infinity, .infinity, .nan] {
            XCTAssertNil(CtcScoreComparison.shouldReplace(original: unavailable, vocabulary: -2, boost: 4.5))
            XCTAssertNil(CtcScoreComparison.shouldReplace(original: -4, vocabulary: unavailable, boost: 4.5))
            XCTAssertNil(CtcScoreComparison.shouldReplace(original: -4, vocabulary: -2, boost: unavailable))
        }
        XCTAssertNil(
            CtcScoreComparison.shouldReplace(
                original: -4, vocabulary: Float.greatestFiniteMagnitude, boost: Float.greatestFiniteMagnitude))
    }

    func testHealthyComparisonStillReplacesKeepsAndRejectsTies() {
        XCTAssertEqual(CtcScoreComparison.shouldReplace(original: -4.28, vocabulary: -2.75, boost: 4.5), true)
        XCTAssertEqual(CtcScoreComparison.shouldReplace(original: -1, vocabulary: -10, boost: 4.5), false)
        XCTAssertEqual(CtcScoreComparison.shouldReplace(original: -1, vocabulary: -5.5, boost: 4.5), false)
    }

    func testExactAliasReplacesWhenOnlyTheOriginalIsUnavailable() {
        XCTAssertEqual(
            CtcScoreComparison.shouldReplace(original: -.infinity, vocabulary: -2, boost: 0, exactAlias: true), true)
        XCTAssertNil(
            CtcScoreComparison.shouldReplace(original: -.infinity, vocabulary: -2, boost: 0, exactAlias: false))
        XCTAssertNil(
            CtcScoreComparison.shouldReplace(
                original: -.infinity, vocabulary: -.infinity, boost: 0, exactAlias: true))
        XCTAssertEqual(
            CtcScoreComparison.shouldReplace(original: -1, vocabulary: -10, boost: 4.5, exactAlias: true), false,
            "with both alignments the comparison still decides")
    }
}
