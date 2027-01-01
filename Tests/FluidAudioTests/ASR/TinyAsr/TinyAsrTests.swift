import CoreML
import Foundation
import XCTest

@testable import FluidAudio

final class TinyAsrTests: XCTestCase {

    // MARK: - Window

    func testLargestWindowFitsTheEncoder() {
        let samples = TinyAsrConfig.maxWindowSamples + TinyAsrConfig.trailingSilence
        let frames = TinyAsrFeatures.frameCount(sampleCount: samples)
        XCTAssertLessThanOrEqual(frames, TinyAsrConfig.windowFrames)
        XCTAssertEqual((frames - TinyAsrConfig.frontEndFrames) % TinyAsrConfig.frameMultiple, 0)
        XCTAssertGreaterThan(TinyAsrConfig.maxWindowSamples, TinyAsrConfig.pauseContextSamples)
    }

    func testFrameCountRoundsToTheNearestHop() {
        XCTAssertEqual(TinyAsrFeatures.frameCount(sampleCount: 79), 0)
        XCTAssertEqual(TinyAsrFeatures.frameCount(sampleCount: 80), 1)
        XCTAssertEqual(TinyAsrFeatures.frameCount(sampleCount: 16_000), 100)
    }

    func testSilenceSitsOnTheLogFloor() throws {
        let features = try TinyAsrFeatures().extract([Float](repeating: 0, count: 1600))
        XCTAssertEqual(features.count, 10 * TinyAsrConfig.melBins)
        XCTAssertTrue(features.allSatisfy { $0 == log(Float.ulpOfOne) })
    }

    // MARK: - Segmentation

    private func tokens(_ pieces: [(String, TimeInterval)]) -> [TokenTiming] {
        pieces.map { TokenTiming(token: $0.0, tokenId: 1, startTime: $0.1, endTime: $0.1 + 0.04, confidence: 1) }
    }

    func testWordsGroupPiecesAndDropBareSpaces() {
        let words = TinyAsrSegmenter.words(from: tokens([("▁नम", 0), ("स्ते", 0.2), (",", 0.4), ("▁", 0.5), ("▁जी", 1)]))
        XCTAssertEqual(words.map { $0.map(\.token).joined() }, ["▁नमस्ते,", "▁जी"])
    }

    func testCutPrefersTheLastSentenceEnd() throws {
        let words = TinyAsrSegmenter.words(
            from: tokens([("▁a", 0), (".", 0.4), ("▁b", 1), ("۔", 1.2), ("▁c", 2), ("▁d", 9), (".", 9.2)]))
        let cut = try XCTUnwrap(TinyAsrSegmenter.cut(words))
        XCTAssertEqual(cut.wordCount, 2)
        XCTAssertEqual(cut.sample, 25_600)
        XCTAssertEqual(cut.contextSamples, TinyAsrConfig.sentenceContextSamples)
    }

    func testCutSeesASentenceEndInsideQuotes() throws {
        let words = TinyAsrSegmenter.words(from: tokens([("▁a", 0), (".", 0.2), ("\"", 0.24), ("▁b", 1), ("▁c", 5)]))
        XCTAssertEqual(try XCTUnwrap(TinyAsrSegmenter.cut(words)).wordCount, 1)
    }

    func testCutFallsBackToTheLongestPause() throws {
        let words = TinyAsrSegmenter.words(from: tokens([("▁a", 0), ("▁b", 0.4), ("▁c", 2.4), ("▁d", 2.8)]))
        let cut = try XCTUnwrap(TinyAsrSegmenter.cut(words))
        XCTAssertEqual(cut.wordCount, 2)
        XCTAssertEqual(cut.sample, 22_400)
        XCTAssertEqual(cut.contextSamples, TinyAsrConfig.pauseContextSamples)
    }

    func testCutNeedsTwoWords() {
        XCTAssertNil(TinyAsrSegmenter.cut([]))
        XCTAssertNil(TinyAsrSegmenter.cut(TinyAsrSegmenter.words(from: tokens([("▁a.", 0)]))))
    }

    func testContextWordsAreDropped() {
        let words = TinyAsrSegmenter.words(from: tokens([("▁a", 1), ("▁b", 2), ("▁c", 3)]))
        XCTAssertEqual(TinyAsrSegmenter.words(words, startingAt: 2).count, 2)
    }

    // MARK: - Registration

    func testRequiredModelsFollowPrecision() {
        XCTAssertEqual(
            ModelNames.getRequiredModelNames(for: .tinyAsrHiMrUr, variant: "int4"),
            ["encoder_int4.mlmodelc", "decoder.mlmodelc", "joint.mlmodelc"])
        XCTAssertEqual(
            ModelNames.getRequiredModelNames(for: .tinyAsrHiMrUr, variant: "fp16"),
            ["encoder_fp16.mlmodelc", "decoder.mlmodelc", "joint.mlmodelc"])
    }

    func testRepoIsOneFolderOfTheSharedHubRepo() {
        let repo = Repo.tinyAsrHiMrUr
        XCTAssertEqual(repo.remotePath, "Amit-I/tinyasr-coreml")
        XCTAssertEqual(repo.subPath, "hi-mr-ur")
        XCTAssertEqual(repo.revision, "2a228548670cf67ae35ad9b82ea304447fb12787")
        XCTAssertEqual(repo.folderName, "tinyasr-hi-mr-ur")
    }

    func testDefaultEncoderRunsOnTheNeuralEngineEverywhere() {
        XCTAssertEqual(
            ModelNames.getRequiredModelNames(for: .tinyAsrHiMrUr, variant: nil),
            ModelNames.getRequiredModelNames(for: .tinyAsrHiMrUr, variant: "fp16"))
        XCTAssertNoThrow(try TinyAsrEncoderPrecision.fp16.checkSupported())
        XCTAssertEqual(TinyAsrEncoderPrecision.fp16.computeUnits, .cpuAndNeuralEngine)
    }

    // MARK: - Real models

    /// Set `FLUIDAUDIO_TINYASR_MODELS` to the model directory and `FLUIDAUDIO_TINYASR_AUDIO` to a directory of `hi_in*.wav` recordings
    /// with matching `.txt` transcripts.
    func testTranscribesRealSpeech() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let modelPath = environment["FLUIDAUDIO_TINYASR_MODELS"],
            let audioPath = environment["FLUIDAUDIO_TINYASR_AUDIO"]
        else {
            throw XCTSkip("FLUIDAUDIO_TINYASR_MODELS and FLUIDAUDIO_TINYASR_AUDIO are not set")
        }
        let files = try FileManager.default.contentsOfDirectory(
            at: URL(fileURLWithPath: audioPath), includingPropertiesForKeys: nil
        ).filter { $0.lastPathComponent.hasPrefix("hi_in") && $0.pathExtension == "wav" }
        let file = try XCTUnwrap(files.min { $0.path < $1.path })
        let samples = try AudioConverter(sampleRate: 16_000).resampleAudioFile(file)
        let manager = try TinyAsrManager(models: TinyAsrModels.load(from: URL(fileURLWithPath: modelPath)))

        for width in [1, TinyAsrConfig.maxBeamWidth] {
            let once = try await manager.transcribeDetailed(audio: samples, language: .hindi, beamWidth: width)
            XCTAssertFalse(once.text.isEmpty)
            XCTAssertEqual(once.text, once.wordTimings.map(\.word).joined(separator: " "))
            XCTAssertEqual(once.tokenTimings.map(\.startTime), once.tokenTimings.map(\.startTime).sorted())

            // The same speech several times over crosses window cuts and must not lose or repeat much text.
            let repeats = 4
            let long = try await manager.transcribeDetailed(
                audio: Array(repeatElement(samples, count: repeats).joined()), language: .hindi, beamWidth: width)
            let ratio = Double(long.wordTimings.count) / Double(once.wordTimings.count * repeats)
            XCTAssertEqual(ratio, 1, accuracy: 0.1)
        }
        let empty = try await manager.transcribe(audio: [], language: .hindi)
        XCTAssertEqual(empty, "")
    }
}
