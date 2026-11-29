#if TTS
import Foundation
import XCTest

@testable import FluidAudio

/// The on-first-use table behind the v3 decoder buckets, with loaders that only count and wait:
/// one load per key, shared by concurrent callers, loads one at a time, failures remembered per key.
final class KokoroAneLazyTableTests: XCTestCase {

    /// Counts loads and the number in flight at once, from any task.
    private actor Counter {
        private(set) var loads: [Int: Int] = [:]
        private(set) var inFlight = 0
        private(set) var peakInFlight = 0
        private(set) var order: [Int] = []

        func begin(_ key: Int) {
            loads[key, default: 0] += 1
            order.append(key)
            inFlight += 1
            peakInFlight = max(peakInFlight, inFlight)
        }

        func end() { inFlight -= 1 }
    }

    private struct LoadFailure: Error, Equatable {
        let key: Int
    }

    func testLoadsOnFirstUseAndKeepsTheValue() async throws {
        let table = KokoroAneLazyTable<Int, String>()
        let counter = Counter()
        XCTAssertFalse(table.isLoaded(120))
        XCTAssertEqual(table.loadedKeys, [])
        func load(_ key: Int) async throws -> String {
            try await table.value(for: key) {
                await counter.begin(key)
                try await Task.sleep(for: .milliseconds(5))
                await counter.end()
                return "bucket \(key)"
            }
        }
        let first = try await load(120)
        XCTAssertEqual(first, "bucket 120")
        XCTAssertTrue(table.isLoaded(120))
        XCTAssertFalse(table.isLoading(120))
        XCTAssertFalse(table.hasFailed(120))
        XCTAssertEqual(table.loadedKeys, [120])
        // The second call returns the kept value without loading again.
        let second = try await load(120)
        XCTAssertEqual(second, first)
        let loads = await counter.loads
        XCTAssertEqual(loads, [120: 1])
        // Another key loads on its own first use; the first stays loaded.
        _ = try await load(200)
        XCTAssertEqual(table.loadedKeys.sorted(), [120, 200])
        let both = await counter.loads
        XCTAssertEqual(both, [120: 1, 200: 1])
    }

    func testConcurrentCallersShareOneLoad() async throws {
        let table = KokoroAneLazyTable<Int, Int>()
        let counter = Counter()
        let results = try await withThrowingTaskGroup(of: Int.self) { group in
            for _ in 0..<16 {
                group.addTask {
                    try await table.value(for: 160) {
                        await counter.begin(160)
                        try await Task.sleep(for: .milliseconds(30))
                        await counter.end()
                        return 160
                    }
                }
            }
            var values: [Int] = []
            for try await value in group { values.append(value) }
            return values
        }
        XCTAssertEqual(results, Array(repeating: 160, count: 16))
        let loads = await counter.loads
        XCTAssertEqual(loads, [160: 1], "sixteen concurrent callers, one load")
        XCTAssertTrue(table.isLoaded(160))
    }

    func testLoadsRunOneAtATimeInRequestOrder() async throws {
        let table = KokoroAneLazyTable<Int, Int>()
        let counter = Counter()
        // Four keys asked for at once: their loads never overlap and start in the order asked.
        let keys = [240, 100, 180, 140]
        try await withThrowingTaskGroup(of: Void.self) { group in
            for key in keys {
                group.addTask {
                    _ = try await table.value(for: key) {
                        await counter.begin(key)
                        try await Task.sleep(for: .milliseconds(10))
                        await counter.end()
                        return key
                    }
                }
                // Let each task reach the table before the next is started, so the order is defined.
                try await Task.sleep(for: .milliseconds(2))
            }
            try await group.waitForAll()
        }
        let peak = await counter.peakInFlight
        XCTAssertEqual(peak, 1, "loads are serialized")
        let order = await counter.order
        XCTAssertEqual(order, keys)
        XCTAssertEqual(table.loadedKeys.sorted(), keys.sorted())
    }

    func testFailureIsRememberedPerKeyAndLeavesOtherKeysUsable() async throws {
        let table = KokoroAneLazyTable<Int, Int>()
        let counter = Counter()
        func load(_ key: Int, failing: Bool) async throws -> Int {
            try await table.value(for: key) {
                await counter.begin(key)
                await counter.end()
                if failing { throw LoadFailure(key: key) }
                return key
            }
        }
        do {
            _ = try await load(120, failing: true)
            XCTFail("the failing load did not throw")
        } catch let error as LoadFailure {
            XCTAssertEqual(error, LoadFailure(key: 120))
        }
        XCTAssertTrue(table.hasFailed(120))
        XCTAssertFalse(table.isLoaded(120))
        XCTAssertEqual(table.loadedKeys, [])
        // The failure is remembered: the same error, without another load, even with a loader that works.
        do {
            _ = try await load(120, failing: false)
            XCTFail("a failed key loaded again")
        } catch let error as LoadFailure {
            XCTAssertEqual(error.key, 120)
        }
        // Other keys are unaffected.
        let middle = try await load(160, failing: false)
        XCTAssertEqual(middle, 160)
        let wide = try await load(200, failing: false)
        XCTAssertEqual(wide, 200)
        XCTAssertEqual(table.loadedKeys.sorted(), [160, 200])
        XCTAssertFalse(table.hasFailed(160))
        let loads = await counter.loads
        XCTAssertEqual(loads, [120: 1, 160: 1, 200: 1], "the failed key was loaded once")
    }

    func testFailureIsSharedByConcurrentWaiters() async throws {
        let table = KokoroAneLazyTable<Int, Int>()
        let counter = Counter()
        let errors = await withTaskGroup(of: Bool.self) { group in
            for _ in 0..<8 {
                group.addTask {
                    do {
                        _ = try await table.value(for: 140) {
                            await counter.begin(140)
                            try await Task.sleep(for: .milliseconds(20))
                            await counter.end()
                            throw LoadFailure(key: 140)
                        }
                        return false
                    } catch is LoadFailure {
                        return true
                    } catch {
                        return false
                    }
                }
            }
            var failed = 0
            for await threw in group where threw { failed += 1 }
            return failed
        }
        XCTAssertEqual(errors, 8, "every waiter gets the load's error")
        let loads = await counter.loads
        XCTAssertEqual(loads, [140: 1])
        XCTAssertTrue(table.hasFailed(140))
    }

    /// A caller cancelled while it waits does not cancel the shared load: the next caller finds the
    /// value loaded.
    func testCancelledWaiterLeavesTheLoadToOthers() async throws {
        let table = KokoroAneLazyTable<Int, Int>()
        let counter = Counter()
        let waiter = Task {
            try await table.value(for: 100) {
                await counter.begin(100)
                try await Task.sleep(for: .milliseconds(40))
                await counter.end()
                return 100
            }
        }
        try await Task.sleep(for: .milliseconds(5))
        XCTAssertTrue(table.isLoading(100))
        waiter.cancel()
        let value = try await table.value(for: 100) {
            XCTFail("loaded twice")
            return -1
        }
        XCTAssertEqual(value, 100)
        XCTAssertTrue(table.isLoaded(100))
        let loads = await counter.loads
        XCTAssertEqual(loads, [100: 1])
    }

    /// `KokoroAneV3Pipeline` picks the smallest bucket that holds the frames, skipping buckets whose
    /// load failed, and the base chain above every bucket.
    func testBucketSelectionSkipsFailedBuckets() {
        let buckets = [100, 120, 140, 160, 180, 200, 240]
        XCTAssertEqual(KokoroAneV3Pipeline.bucket(fitting: 56, in: buckets), 100)
        XCTAssertEqual(KokoroAneV3Pipeline.bucket(fitting: 100, in: buckets), 100)
        XCTAssertEqual(KokoroAneV3Pipeline.bucket(fitting: 101, in: buckets), 120)
        XCTAssertEqual(KokoroAneV3Pipeline.bucket(fitting: 133, in: buckets), 140)
        XCTAssertEqual(KokoroAneV3Pipeline.bucket(fitting: 190, in: buckets), 200)
        XCTAssertEqual(KokoroAneV3Pipeline.bucket(fitting: 226, in: buckets), 240)
        XCTAssertEqual(KokoroAneV3Pipeline.bucket(fitting: 240, in: buckets), 240)
        XCTAssertNil(KokoroAneV3Pipeline.bucket(fitting: 241, in: buckets), "above every bucket the base chain runs")
        XCTAssertEqual(KokoroAneV3Pipeline.bucket(fitting: 133, in: buckets, excluding: [140]), 160)
        XCTAssertEqual(KokoroAneV3Pipeline.bucket(fitting: 133, in: buckets, excluding: [140, 160, 180]), 200)
        XCTAssertNil(KokoroAneV3Pipeline.bucket(fitting: 226, in: buckets, excluding: [240]))
        XCTAssertEqual(KokoroAneV3Pipeline.bucket(fitting: 133, in: [120, 160, 200]), 160, "the pinned set")
        XCTAssertNil(KokoroAneV3Pipeline.bucket(fitting: 10, in: []))
    }
}
#endif
