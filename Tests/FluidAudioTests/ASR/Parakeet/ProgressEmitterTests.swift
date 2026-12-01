import Foundation
import XCTest

@testable import FluidAudio

final class ProgressEmitterTests: XCTestCase {

    func testShortThenDiskBackedProgressSurvivesAnOverlappingFileError() async throws {
        let directory = AsrModels.defaultCacheDirectory()
        try XCTSkipUnless(AsrModels.modelsExist(at: directory), "Requires cached Parakeet v3 models")
        let config = ASRConfig(parallelChunkConcurrency: 1, streamingThreshold: ASRConstants.maxModelSamples)
        let manager = AsrManager(config: config, models: try AsrModels.loadLocal(from: directory))
        var state = try TdtDecoderState()
        let short = try XCTUnwrap(Bundle.module.url(forResource: "Fixtures/Vocabulary/quilter", withExtension: "wav"))
        let long = try XCTUnwrap(
            Bundle.module.url(forResource: "Fixtures/01-validation-request-21.4s", withExtension: "wav"))

        var shortProgress = await manager.transcriptionProgressStream.makeAsyncIterator()
        let initial = try await shortProgress.next()
        XCTAssertEqual(initial, 0)
        let samples = try AudioConverter().resampleAudioFile(short)
        _ = try await manager.transcribe(samples, decoderState: &state)

        var longProgress = await manager.transcriptionProgressStream.makeAsyncIterator()
        let longTask = Task {
            var decoder = try TdtDecoderState()
            return try await manager.transcribe(long, decoderState: &decoder)
        }
        let start = try await longProgress.next()
        XCTAssertEqual(start, 0)
        let intermediate = try await longProgress.next()
        XCTAssertTrue(intermediate.map { $0 > 0 && $0 < 1 } ?? false)

        // A second call may fail while the disk-backed recording is still transcribing.
        do {
            _ = try await manager.transcribe(long.appendingPathComponent("missing.wav"), decoderState: &state)
            XCTFail("Expected the missing file to fail")
        } catch {}

        _ = try await longTask.value
        var last = intermediate
        while let value = try await longProgress.next() { last = value }
        XCTAssertEqual(last, 1)

        let complete = try await shortProgress.next()
        XCTAssertEqual(complete, 1)
        let end = try await shortProgress.next()
        XCTAssertNil(end)
    }

    func testFailedShortTranscriptionDoesNotReuseItsStreamForTheNextFile() async throws {
        let short = try XCTUnwrap(Bundle.module.url(forResource: "Fixtures/Vocabulary/quilter", withExtension: "wav"))
        let long = try XCTUnwrap(
            Bundle.module.url(forResource: "Fixtures/01-validation-request-21.4s", withExtension: "wav"))
        let manager = AsrManager()
        var state = try TdtDecoderState()

        func transcribeWithoutModels(_ file: URL) async throws {
            do {
                _ = try await manager.transcribe(file, decoderState: &state)
                XCTFail("Expected transcription to fail without models")
            } catch ASRError.notInitialized {}
        }

        var shortProgress = await manager.transcriptionProgressStream.makeAsyncIterator()
        let initial = try await shortProgress.next()
        XCTAssertEqual(initial, 0)
        try await transcribeWithoutModels(short)

        var longProgress = await manager.transcriptionProgressStream.makeAsyncIterator()
        try await transcribeWithoutModels(long)
        let nextInitial = try await longProgress.next()
        XCTAssertEqual(nextInitial, 0)
        do {
            _ = try await shortProgress.next()
            XCTFail("The short file's observer must receive its transcription error")
        } catch ASRError.notInitialized {}
    }

    // MARK: - Session Lifecycle

    func testEnsureSessionYieldsInitialZero() async throws {
        let emitter = ProgressEmitter()
        let stream = await emitter.ensureSession()

        var values: [Double] = []
        for try await value in stream {
            values.append(value)
            if values.count >= 1 { break }
        }

        XCTAssertEqual(values.first, 0.0, "First yielded value should be 0.0")
    }

    func testOnlyOneCallCanClaimProgressUntilItFinishes() async throws {
        let emitter = ProgressEmitter()
        let stream = await emitter.ensureSession()
        let first = await emitter.claimSession()
        let overlapping = await emitter.claimSession()
        XCTAssertTrue(first)
        XCTAssertFalse(overlapping)

        await emitter.report(progress: 0.5)
        await emitter.finishSession()
        var values: [Double] = []
        for try await value in stream { values.append(value) }
        XCTAssertEqual(values, [0, 0.5, 1])

        let next = await emitter.claimSession()
        XCTAssertTrue(next)
    }

    // MARK: - Progress Clamping

    func testReportClampsToZeroOne() async throws {
        let emitter = ProgressEmitter()
        let stream = await emitter.ensureSession()

        await emitter.report(progress: -0.5)
        await emitter.report(progress: 1.5)
        await emitter.finishSession()

        var values: [Double] = []
        for try await value in stream {
            values.append(value)
        }

        // Initial 0.0, clamped -0.5 -> 0.0, clamped 1.5 -> 1.0, finish 1.0
        for value in values {
            XCTAssertGreaterThanOrEqual(value, 0.0, "All values should be >= 0")
            XCTAssertLessThanOrEqual(value, 1.0, "All values should be <= 1")
        }
    }

    // MARK: - Report Without Session

    func testReportWithoutSessionDoesNotCrash() async {
        let emitter = ProgressEmitter()
        // Should silently ignore since no session is active
        await emitter.report(progress: 0.5)
    }

    // MARK: - Fail Session

    func testFailSessionThrowsError() async {
        let emitter = ProgressEmitter()
        let stream = await emitter.ensureSession()

        struct TestError: Error {}
        await emitter.failSession(TestError())

        var threwError = false
        do {
            for try await _ in stream {
                // consume
            }
        } catch {
            threwError = true
        }

        XCTAssertTrue(threwError, "Stream should throw after failSession")
    }
}
