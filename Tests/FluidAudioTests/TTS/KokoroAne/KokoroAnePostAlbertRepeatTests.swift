import CoreML
import XCTest

@testable import FluidAudio

/// PostAlbert on `.cpuAndNeuralEngine` fails on the second and later calls at
/// some input lengths ("Tile: Shape deduction failed as reps[0]=<garbage>",
/// #1155, #1200). Reproduced on an M2 Pro / macOS 26.3 with the sentences
/// below (48 tokens): the first call works, every later one throws.
final class KokoroAnePostAlbertRepeatTests: XCTestCase {

    func testShippedPresetsKeepPostAlbertOnCpuOnly() {
        XCTAssertEqual(KokoroAneComputeUnits.aneTailCpu.postAlbert, .cpuOnly)
        XCTAssertEqual(KokoroAneComputeUnits.aneTailGpu.postAlbert, .cpuOnly)
        XCTAssertEqual(KokoroAneComputeUnits.default.postAlbert, .cpuOnly)
    }

    /// Needs downloaded models: set KOKORO_ANE_MODELS_DIR to a models root
    /// (a `KokoroAneManager(directory:)` folder). Fails on v0.18.4's routing.
    func testRepeatedShortSentenceSynthesizesEveryTime() async throws {
        guard let path = ProcessInfo.processInfo.environment["KOKORO_ANE_MODELS_DIR"] else {
            throw XCTSkip("set KOKORO_ANE_MODELS_DIR to run the model-backed repro")
        }
        let sentences = [
            "Large the and garlic and and the milk with a a.",
            "Thinly large a a minute to bring with and, for.",
        ]
        for version in [KokoroAneVersion.legacy, .v3] {
            let manager = KokoroAneManager(directory: URL(fileURLWithPath: path, isDirectory: true), version: version)
            try await manager.initialize()
            for sentence in sentences {
                for attempt in 1...3 {
                    do {
                        let result = try await manager.synthesizeDetailed(text: sentence, voice: "af_heart")
                        XCTAssertFalse(result.samples.isEmpty)
                    } catch {
                        XCTFail("\(version) attempt \(attempt) of \"\(sentence)\": \(error)")
                    }
                }
            }
        }
    }
}
