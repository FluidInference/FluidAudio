import Foundation
import XCTest

@testable import FluidAudio

final class PocketTtsEndPolicyTests: XCTestCase {

    /// The steps after which the default policy ends the chunk, given the EOS logit of each step.
    private func endedSteps(_ logits: [Float], framesAfterEos: Int) -> [Int] {
        var end = PocketTtsEosEnd(framesAfterEos: framesAfterEos)
        return logits.enumerated()
            .filter { end.ended(afterFrame: [], step: $0.offset, eosLogit: $0.element) }
            .map(\.offset)
    }

    func testChunkEndsFramesAfterEosAfterTheFirstEos() {
        // EOS at step 7, 3 frames after it: frames 7, 8 and 9 are made, the chunk ends after frame 9.
        let logits: [Float] = (0..<14).map { $0 >= 7 ? 0 : -8 }
        XCTAssertEqual(endedSteps(logits, framesAfterEos: 3).first, 9)
    }

    func testEosOnTheFirstFramesIsIgnored() {
        XCTAssertEqual(PocketTtsConstants.minFramesBeforeEos, 6)
        let early: [Float] = (0..<10).map { $0 == 2 ? 0 : -8 }
        XCTAssertTrue(endedSteps(early, framesAfterEos: 3).isEmpty)
        let atMinimum: [Float] = (0..<10).map { $0 == 6 ? 0 : -8 }
        XCTAssertEqual(endedSteps(atMinimum, framesAfterEos: 3).first, 8)
    }

    func testLogitAtTheThresholdIsNotEos() {
        let logits = [Float](repeating: PocketTtsConstants.eosThreshold, count: 12)
        XCTAssertTrue(endedSteps(logits, framesAfterEos: 1).isEmpty)
    }

    func testMakerBuildsOnePolicyPerChunk() {
        struct EndAtStep: PocketTtsEndPolicy {
            let step: Int
            mutating func ended(afterFrame samples: [Float], step: Int, eosLogit: Float) -> Bool {
                step >= self.step
            }
        }
        let maker: PocketTtsEndPolicyMaker = { text, _ in EndAtStep(step: text.count) }
        var policy = maker("Ciao.", 3)
        XCTAssertFalse(policy.ended(afterFrame: [], step: 4, eosLogit: 0))
        XCTAssertTrue(policy.ended(afterFrame: [], step: 5, eosLogit: -8))
    }
}
