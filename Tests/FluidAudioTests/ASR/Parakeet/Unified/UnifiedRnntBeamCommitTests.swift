import CoreML
import XCTest

@testable import FluidAudio

/// Which beam hypotheses `commit` keeps, and at which frames. Pure bookkeeping, no models (#1279).
final class UnifiedRnntBeamCommitTests: XCTestCase {

    private typealias Emission = UnifiedRnntDecoder.Emission

    /// A hypothesis from `(token, frame)` pairs. The predictor state is never read by `commit`.
    private func path(_ steps: [(token: Int, frame: Int)], score: Double) throws -> UnifiedRnntBeamSearch.Path {
        let state = try MLMultiArray(shape: [1], dataType: .float32)
        var path = UnifiedRnntBeamSearch.Path(prediction: .init(output: state, h: state, c: state))
        path.tokens = steps.map { $0.token }
        path.alignment = steps.map { Emission(token: $0.token, frame: $0.frame, prob: 1) }
        path.score = score
        path.alignmentScore = score
        return path
    }

    func testRivalInsideTheHorizonSurvivesWithFramesMovedUp() throws {
        // The best path times the shared token at frame 100, the rival at 97, and the rival's
        // next token (99) comes before 100 but well inside the horizon (80). Before the fix the
        // rival was dropped here, six frames after it split off.
        var paths = [
            try path([(1, 100), (2, 104)], score: -2.0),
            try path([(1, 97), (3, 99)], score: -2.1),
        ]
        let emitted = UnifiedRnntBeamSearch.commit(&paths, through: 80)

        XCTAssertEqual(emitted.map(\.token), [1])
        XCTAssertEqual(emitted.map(\.frame), [100])
        XCTAssertEqual(paths.map(\.tokens), [[2], [3]])
        XCTAssertEqual(
            paths.map { $0.alignment.map(\.frame) }, [[104], [100]], "frames never go back before the commit")
    }

    func testRivalThatDisagreesWithCommittedOldTokensIsPruned() throws {
        // Both tokens of the best path are older than the horizon, so both are committed; the
        // rival's second token differs and goes.
        var paths = [
            try path([(1, 70), (2, 75)], score: -2.0),
            try path([(1, 70), (3, 78)], score: -2.1),
        ]
        let emitted = UnifiedRnntBeamSearch.commit(&paths, through: 80)

        XCTAssertEqual(emitted.map(\.token), [1, 2])
        XCTAssertEqual(paths.count, 1)
        XCTAssertEqual(paths[0].tokens, [])
    }

    func testRivalWithAnUncommittedTokenBeforeTheHorizonIsPruned() throws {
        // The shared token is committed; the rival's next token (79) is at or before the horizon
        // (80), where the best path has none, so the two still disagree past the traceback limit.
        var paths = [
            try path([(1, 78), (2, 90)], score: -2.0),
            try path([(1, 78), (3, 79)], score: -2.1),
        ]
        let emitted = UnifiedRnntBeamSearch.commit(&paths, through: 80)

        XCTAssertEqual(emitted.map(\.token), [1])
        XCTAssertEqual(paths.map(\.tokens), [[2]])
    }
}
