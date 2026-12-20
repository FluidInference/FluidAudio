import AVFoundation
import Foundation
import XCTest

@testable import FluidAudio

/// Window reuse across `transcribeLong` calls on one growing recording (#1268): the last call
/// matches one cold call, and anything that changes a window's output decodes it again.
@available(macOS 14, iOS 17, *)
final class CohereWindowReuseContextTests: XCTestCase {

    private let window = Int(CohereAsrConfig.maxAudioSeconds) * CohereAsrConfig.sampleRate

    // MARK: - Without models

    func testAReusedWindowKeepsItsOutputButNoModelTime() {
        let output = CoherePipeline.WindowOutput(
            result: CoherePipeline.TranscriptionResult(
                text: "Ship it.", tokenIds: [13, 7, 2], encoderSeconds: 0.4, decoderSeconds: 0.9,
                totalSeconds: 1.5, cappedWindows: 1,
                wordTimings: [WordTiming(word: "Ship", startTime: 30.0, endTime: 30.3)],
                alignmentError: "1 word untimed", alignmentSeconds: 0.2),
            timedWordTokenRanges: [0..<1])

        let reused = output.reused(totalSeconds: 0.001)

        XCTAssertEqual(reused.result.text, "Ship it.")
        XCTAssertEqual(reused.result.tokenIds, [13, 7, 2])
        XCTAssertEqual(reused.result.cappedWindows, 1, "A reused window still counts as capped")
        XCTAssertEqual(reused.result.wordTimings?.map(\.startTime), [30.0])
        XCTAssertEqual(reused.result.alignmentError, "1 word untimed")
        XCTAssertEqual(reused.timedWordTokenRanges, [0..<1])
        XCTAssertEqual(reused.result.encoderSeconds, 0)
        XCTAssertEqual(reused.result.decoderSeconds, 0)
        XCTAssertEqual(reused.result.alignmentSeconds, 0)
        XCTAssertEqual(reused.result.totalSeconds, 0.001)
    }

    // MARK: - Cohere Transcribe 2.0 Nano (opt-in)

    /// Calls at 35 s and 45 s while the recording grows, then one at its end. The last call
    /// matches a cold call, and only windows no earlier call decoded run the models.
    func testGrowingRecordingMatchesOneColdCall() async throws {
        let models = try await loadNano()
        let audio = try speech()
        let pipeline = CoherePipeline()
        let cold = try await pipeline.transcribeLong(audio: audio, models: models)

        let reuse = CohereWindowReuseContext()
        _ = try await pipeline.transcribeLong(audio: Array(audio.prefix(window)), models: models, reuse: reuse)
        _ = try await pipeline.transcribeLong(audio: Array(audio.prefix(45 * 16_000)), models: models, reuse: reuse)
        let last = try await pipeline.transcribeLong(audio: audio, models: models, reuse: reuse)

        assertSameTranscript(last, cold)
        // 35 s decodes [0, 35 s) as one window; 45 s reuses it and decodes [30 s, 45 s);
        // the last call reuses it again and decodes [30 s, end).
        let stats = await reuse.statistics()
        XCTAssertEqual(stats.hits, 2)
        XCTAssertEqual(stats.misses, 3)
        XCTAssertEqual(stats.entries, 3)
    }

    /// A call whose windows were all decoded before runs no model and adds no model time.
    func testARepeatedCallRunsNoModel() async throws {
        let models = try await loadNano()
        let audio = try speech()
        let pipeline = CoherePipeline()
        let reuse = CohereWindowReuseContext()
        let first = try await pipeline.transcribeLong(audio: audio, models: models, reuse: reuse)
        let again = try await pipeline.transcribeLong(audio: audio, models: models, reuse: reuse)

        assertSameTranscript(again, first)
        XCTAssertEqual(again.encoderSeconds, 0)
        XCTAssertEqual(again.decoderSeconds, 0)
        XCTAssertEqual(again.alignmentSeconds, 0)
        let stats = await reuse.statistics()
        XCTAssertEqual(stats.hits, 2)
        XCTAssertEqual(stats.misses, 2)
    }

    /// Other audio, a language, a mode or a token budget decode the window again.
    func testChangedAudioOrSettingsDecodeAgain() async throws {
        let models = try await loadNano()
        let recording = try speech()
        let audio = Array(recording.prefix(window))
        let pipeline = CoherePipeline()
        let reuse = CohereWindowReuseContext()

        _ = try await pipeline.transcribeLong(audio: audio, models: models, reuse: reuse)
        _ = try await pipeline.transcribeLong(audio: Array(recording[1...window]), models: models, reuse: reuse)
        _ = try await pipeline.transcribeLong(audio: audio, models: models, language: .german, reuse: reuse)
        _ = try await pipeline.transcribeLong(audio: audio, models: models, transcriptMode: .clean, reuse: reuse)
        _ = try await pipeline.transcribeLong(audio: audio, models: models, maxNewTokens: 40, reuse: reuse)
        let changed = await reuse.statistics()
        XCTAssertEqual(changed.hits, 0)
        XCTAssertEqual(changed.misses, 5)

        _ = try await pipeline.transcribeLong(audio: audio, models: models, reuse: reuse)
        let same = await reuse.statistics()
        XCTAssertEqual(same.hits, 1)
    }

    /// The context keeps at most `maximumEntries` windows, dropping the least recently used.
    func testAFullContextDropsTheOldestWindow() async throws {
        let models = try await loadNano()
        let audio = try speech()
        let pipeline = CoherePipeline()
        let reuse = CohereWindowReuseContext(maximumEntries: 1)
        let first = try await pipeline.transcribeLong(audio: audio, models: models, reuse: reuse)
        let kept = await reuse.statistics()
        XCTAssertEqual(kept.entries, 1)
        XCTAssertEqual(kept.pcmBytes, (audio.count - 30 * 16_000) * MemoryLayout<Float>.size)

        let again = try await pipeline.transcribeLong(audio: audio, models: models, reuse: reuse)
        assertSameTranscript(again, first)
        let stats = await reuse.statistics()
        XCTAssertEqual(stats.hits, 0, "Each window pushes the other one out")
        XCTAssertEqual(stats.misses, 4)
    }

    // MARK: - Helpers

    private func assertSameTranscript(
        _ actual: CoherePipeline.TranscriptionResult, _ expected: CoherePipeline.TranscriptionResult,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertFalse(expected.text.isEmpty, file: file, line: line)
        XCTAssertEqual(actual.text, expected.text, file: file, line: line)
        XCTAssertEqual(actual.tokenIds, expected.tokenIds, file: file, line: line)
        XCTAssertEqual(actual.cappedWindows, expected.cappedWindows, file: file, line: line)
        XCTAssertEqual(actual.alignmentError, expected.alignmentError, file: file, line: line)
        XCTAssertNotNil(expected.wordTimings, "The Nano models time words", file: file, line: line)
        XCTAssertEqual(actual.wordTimings?.map(\.word), expected.wordTimings?.map(\.word), file: file, line: line)
        XCTAssertEqual(
            actual.wordTimings?.map(\.startTime), expected.wordTimings?.map(\.startTime), file: file, line: line)
        XCTAssertEqual(
            actual.wordTimings?.map(\.endTime), expected.wordTimings?.map(\.endTime), file: file, line: line)
        XCTAssertEqual(
            actual.tokenTimings?.map(\.confidence), expected.tokenTimings?.map(\.confidence), file: file,
            line: line)
    }

    /// Cohere Transcribe 2.0 Nano `q8` from the default models folder, downloaded when missing.
    private func loadNano() async throws -> CoherePipeline.LoadedModels {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_COHERE_WINDOW_REUSE"] == "1",
            "Set FLUIDAUDIO_RUN_COHERE_WINDOW_REUSE=1 to run against the Cohere Transcribe 2.0 Nano models")
        let model = CohereAsrConfig.Model.transcribe2Nano
        try await ModelHub.download(model.repo, to: MLModelConfigurationUtils.defaultModelsDirectory())
        let directory = MLModelConfigurationUtils.defaultModelsDirectory(for: model.repo)
        return try await CoherePipeline.loadModels(
            encoderDir: directory, decoderDir: directory, vocabDir: directory, model: model)
    }

    /// Three recorded requests back to back: 58.1 s of speech, two sliding windows.
    private func speech() throws -> [Float] {
        let names = [
            "01-validation-request-21.4s.wav",
            "02-release-readiness-19.8s.wav",
            "03-diff-explanation-16.9s.wav",
        ]
        let audio = try names.flatMap { try loadSamples(fixtureURL($0)) }
        XCTAssertGreaterThan(audio.count, window + 5 * 16_000, "two windows of speech")
        return audio
    }

    private func fixtureURL(_ name: String) throws -> URL {
        guard
            let url = Bundle.module.url(forResource: "Fixtures/\(name)", withExtension: nil)
                ?? Bundle.module.url(forResource: name, withExtension: nil)
        else {
            throw XCTSkip("fixture \(name) missing from test bundle")
        }
        return url
    }

    /// Decode a fixture to 16 kHz mono Float32 samples.
    private func loadSamples(_ url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        XCTAssertEqual(format.sampleRate, 16_000, "fixtures are 16 kHz")
        XCTAssertEqual(format.channelCount, 1, "fixtures are mono")
        guard
            let buffer = AVAudioPCMBuffer(
                pcmFormat: format, frameCapacity: AVAudioFrameCount(file.length))
        else {
            throw XCTSkip("could not allocate a buffer for \(url.lastPathComponent)")
        }
        try file.read(into: buffer)
        guard let channel = buffer.floatChannelData?[0] else {
            throw XCTSkip("fixture \(url.lastPathComponent) is not float PCM")
        }
        return Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
    }
}
