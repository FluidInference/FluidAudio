import Foundation
import XCTest
import os

@testable import FluidAudio

/// Contract test for `AsrManager.setRepairHandler`: a round counts from 0 to
/// its fixed gap count, and listening does not change the transcript. Uses a
/// real recording with gaps to probe and the cached models; skips without them
/// (e.g. on CI).
final class RepairProgressTests: XCTestCase {

    func testEveryRoundCountsUpToItsGapCount() async throws {
        let directory = AsrModels.defaultCacheDirectory()
        try XCTSkipUnless(AsrModels.modelsExist(at: directory), "Requires cached Parakeet v3 models")
        let manager = AsrManager(models: try AsrModels.loadLocal(from: directory))
        let recording = try XCTUnwrap(
            Bundle.module.url(forResource: "Fixtures/03-diff-explanation-16.9s", withExtension: "wav"))
        let samples = try AudioConverter().resampleAudioFile(recording)

        func transcribe(_ samples: [Float]) async throws -> ASRResult {
            var state = try TdtDecoderState()
            return try await manager.transcribe(samples, decoderState: &state)
        }

        let reports = OSAllocatedUnfairLock<[AsrManager.RepairProgress]>(initialState: [])
        let expected = try await transcribe(samples)
        await manager.setRepairHandler { progress in reports.withLock { $0.append(progress) } }
        let result = try await transcribe(samples)

        let repairs = reports.withLock { $0 }
        XCTAssertFalse(repairs.isEmpty, "The recording must have a gap to probe")
        let roundCount = try XCTUnwrap(repairs.last).round
        var counted: [[Int]] = []
        for round in 1...roundCount {
            let gapCount = try XCTUnwrap(repairs.first { $0.round == round }).gapCount
            XCTAssertGreaterThan(gapCount, 0)
            counted += (0...gapCount).map { [round, $0, gapCount] }
        }
        XCTAssertEqual(repairs.map { [$0.round, $0.finishedCount, $0.gapCount] }, counted)

        XCTAssertEqual(result.text, expected.text)
        XCTAssertEqual(result.tokenTimings?.map(\.tokenId), expected.tokenTimings?.map(\.tokenId))
        XCTAssertEqual(result.tokenTimings?.map(\.startTime), expected.tokenTimings?.map(\.startTime))

        // A single window has no seam, so the pass never runs.
        reports.withLock { $0.removeAll() }
        _ = try await transcribe(Array(samples.prefix(ASRConstants.maxModelSamples)))
        XCTAssertTrue(reports.withLock { $0.isEmpty })
    }
}
