#if Diarizer
import XCTest

@testable import FluidAudio

@available(macOS 14.0, iOS 17.0, *)
final class PLDAWarmupGateTests: XCTestCase {

    func testWarmupRunsOnceAcrossSequentialCalls() async {
        let gate = PLDATransform.WarmupGate()
        let first = await gate.acquire()
        XCTAssertTrue(first)
        await gate.finish(completed: true)

        let second = await gate.acquire()
        XCTAssertFalse(second)
    }

    func testConcurrentCallersWaitUntilInFlightWarmupCompletes() async {
        let gate = PLDATransform.WarmupGate()
        let firstAcquired = await gate.acquire()
        XCTAssertTrue(firstAcquired)

        let waiter = Task {
            await gate.acquire()
        }
        try? await Task.sleep(nanoseconds: 20_000_000)
        await gate.finish(completed: true)

        let secondAcquired = await waiter.value
        XCTAssertFalse(secondAcquired)
    }

    func testCancelledWarmupResetsGateForNextCaller() async {
        let gate = PLDATransform.WarmupGate()
        let first = await gate.acquire()
        XCTAssertTrue(first)

        // Simulate CancellationError resetting the gate back to idle.
        await gate.finish(completed: false)

        let retry = await gate.acquire()
        XCTAssertTrue(retry)
        await gate.finish(completed: true)

        let afterComplete = await gate.acquire()
        XCTAssertFalse(afterComplete)
    }
}
#endif
