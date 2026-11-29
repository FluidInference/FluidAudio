#if TTS
import Foundation
import XCTest

@testable import FluidAudio

/// Scheduling of `KokoroAneChunkPipeline` without models: order, overlap, errors and cancellation,
/// with stages that only record and wait.
final class KokoroAneChunkPipelineTests: XCTestCase {

    /// Records stage events in the order they happen, from any task.
    private actor Log {
        private(set) var events: [String] = []
        func add(_ event: String) { events.append(event) }
    }

    func testDeliversInOrderWithTheNextEncodeDuringTheDecode() async throws {
        let log = Log()
        var delivered: [(Int, String)] = []
        try await KokoroAneChunkPipeline.run(
            [10, 20, 30, 40],
            encode: { chunk in
                await log.add("encode \(chunk) start")
                try await Task.sleep(for: .milliseconds(5))
                await log.add("encode \(chunk) end")
                return "e\(chunk)"
            },
            decode: { index, chunk, encoded in
                await log.add("decode \(chunk) start")
                try await Task.sleep(for: .milliseconds(20))
                await log.add("decode \(chunk) end")
                return "\(index):\(encoded)"
            },
            deliver: { index, output in delivered.append((index, output)) })
        XCTAssertEqual(delivered.map(\.0), [0, 1, 2, 3])
        XCTAssertEqual(delivered.map(\.1), ["0:e10", "1:e20", "2:e30", "3:e40"])
        let events = await log.events
        // Every chunk is encoded once and decoded once.
        XCTAssertEqual(events.filter { $0.hasPrefix("encode") && $0.hasSuffix("start") }.count, 4)
        XCTAssertEqual(events.filter { $0.hasPrefix("decode") && $0.hasSuffix("start") }.count, 4)
        // Chunk k+1's encode runs inside chunk k's decode: it starts after that decode starts and
        // ends before it ends (5 ms against 20 ms).
        for (current, next) in zip([10, 20, 30], [20, 30, 40]) {
            let decodeStart = try XCTUnwrap(events.firstIndex(of: "decode \(current) start"))
            let decodeEnd = try XCTUnwrap(events.firstIndex(of: "decode \(current) end"))
            let encodeStart = try XCTUnwrap(events.firstIndex(of: "encode \(next) start"))
            let encodeEnd = try XCTUnwrap(events.firstIndex(of: "encode \(next) end"))
            XCTAssertGreaterThan(encodeStart, decodeStart, "encode \(next) waits for decode \(current) to be in flight")
            XCTAssertLessThan(encodeEnd, decodeEnd, "encode \(next) finishes under decode \(current)")
        }
        // The decodes never overlap each other.
        for (current, next) in zip([10, 20, 30], [20, 30, 40]) {
            let decodeEnd = try XCTUnwrap(events.firstIndex(of: "decode \(current) end"))
            let nextStart = try XCTUnwrap(events.firstIndex(of: "decode \(next) start"))
            XCTAssertLessThan(decodeEnd, nextStart)
        }
    }

    func testSingleAndEmptyInputs() async throws {
        var delivered: [String] = []
        try await KokoroAneChunkPipeline.run(
            ["only"], encode: { $0.uppercased() }, decode: { _, _, encoded in encoded + "!" },
            deliver: { _, output in delivered.append(output) })
        XCTAssertEqual(delivered, ["ONLY!"])
        var count = 0
        try await KokoroAneChunkPipeline.run(
            [String](), encode: { $0 }, decode: { _, _, encoded in encoded }, deliver: { _, _ in count += 1 })
        XCTAssertEqual(count, 0)
    }

    private struct StageError: Error, Equatable {
        let chunk: Int
    }

    func testAFailedEncodeIsThrownAfterTheChunkBeforeItIsDelivered() async throws {
        var delivered: [Int] = []
        do {
            try await KokoroAneChunkPipeline.run(
                [0, 1, 2, 3],
                encode: { chunk in
                    if chunk == 2 { throw StageError(chunk: chunk) }
                    return chunk
                },
                decode: { _, _, encoded in
                    try await Task.sleep(for: .milliseconds(10))
                    return encoded
                },
                deliver: { _, output in delivered.append(output) })
            XCTFail("the failed encode was not thrown")
        } catch let error as StageError {
            XCTAssertEqual(error, StageError(chunk: 2))
        }
        // Chunk 1 decoded while chunk 2's encode failed; it is still delivered, chunk 2 is not.
        XCTAssertEqual(delivered, [0, 1])
    }

    func testAFailedDecodeCancelsTheEncodeRunningAhead() async throws {
        let log = Log()
        var delivered: [Int] = []
        do {
            try await KokoroAneChunkPipeline.run(
                [0, 1, 2],
                encode: { chunk in
                    guard chunk == 1 else { return chunk }
                    // Runs beside chunk 0's decode, which fails: this encode is cancelled.
                    do {
                        try await Task.sleep(for: .seconds(10))
                        await log.add("encode 1 finished")
                    } catch is CancellationError {
                        await log.add("encode 1 cancelled")
                        throw CancellationError()
                    }
                    return chunk
                },
                decode: { _, chunk, _ in
                    try await Task.sleep(for: .milliseconds(10))
                    throw StageError(chunk: chunk)
                },
                deliver: { _, output in delivered.append(output) })
            XCTFail("the failed decode was not thrown")
        } catch let error as StageError {
            XCTAssertEqual(error, StageError(chunk: 0))
        }
        XCTAssertEqual(delivered, [])
        let events = await log.events
        XCTAssertEqual(events, ["encode 1 cancelled"])
    }

    func testCancellationStopsBothStagesPromptly() async throws {
        let log = Log()
        let clock = ContinuousClock()
        let start = clock.now
        let task = Task {
            var delivered: [Int] = []
            do {
                try await KokoroAneChunkPipeline.run(
                    [0, 1, 2, 3],
                    encode: { chunk in
                        guard chunk >= 2 else { return chunk }
                        do {
                            try await Task.sleep(for: .seconds(10))
                        } catch is CancellationError {
                            await log.add("encode \(chunk) cancelled")
                            throw CancellationError()
                        }
                        return chunk
                    },
                    decode: { _, chunk, encoded in
                        guard chunk >= 1 else { return encoded }
                        do {
                            try await Task.sleep(for: .seconds(10))
                        } catch is CancellationError {
                            await log.add("decode \(chunk) cancelled")
                            throw CancellationError()
                        }
                        return encoded
                    },
                    deliver: { _, output in delivered.append(output) })
                XCTFail("cancellation was not thrown")
            } catch {
                XCTAssertTrue(error is CancellationError, "\(error)")
            }
            return delivered
        }
        // Chunk 0 is delivered at once; chunk 1's decode and chunk 2's encode then wait.
        try await Task.sleep(for: .milliseconds(100))
        task.cancel()
        let delivered = await task.value
        XCTAssertLessThan(start.duration(to: clock.now), .seconds(2), "both stages stopped at the cancellation")
        XCTAssertEqual(delivered, [0])
        let events = await log.events
        XCTAssertEqual(Set(events), ["decode 1 cancelled", "encode 2 cancelled"])
    }
}
#endif
