import Foundation
import XCTest

@testable import FluidAudio

@available(macOS 14, iOS 17, *)
final class CohereAntiLoopFilterTests: XCTestCase {
    func testNoRepeatNgramBlocksRepeatedBigrams() async throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_COHERE_ANTI_LOOP"] == "1",
            "Set FLUIDAUDIO_RUN_COHERE_ANTI_LOOP=1 to run against Cohere Transcribe 2.0 Nano")
        let model = CohereAsrConfig.Model.transcribe2Nano
        try await ModelHub.download(model.repo, to: MLModelConfigurationUtils.defaultModelsDirectory())
        let directory = MLModelConfigurationUtils.defaultModelsDirectory(for: model.repo)
        let models = try await CoherePipeline.loadModels(
            encoderDir: directory, decoderDir: directory, vocabDir: directory, model: model)
        let url = try XCTUnwrap(
            Bundle.module.url(forResource: "Fixtures/02-release-readiness-19.8s", withExtension: "wav"))
        let audio = try AudioConverter().resampleAudioFile(url)

        func repeatedBigrams(_ n: Int) async throws -> Int {
            let result = try await CoherePipeline().transcribe(
                audio: audio, models: models, language: .english, noRepeatNgram: n)
            XCTAssertEqual(result.cappedWindows, 0)
            let ids = result.tokenIds
            XCTAssertGreaterThan(ids.count, 2)
            let pairs = zip(ids, ids.dropFirst()).map { [$0, $1] }
            return pairs.count - Set(pairs).count
        }

        let control = try await repeatedBigrams(0)
        XCTAssertGreaterThan(control, 0)
        let filtered = try await repeatedBigrams(2)
        XCTAssertEqual(filtered, 0)
    }
}
