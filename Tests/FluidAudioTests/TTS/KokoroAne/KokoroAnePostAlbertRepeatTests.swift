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
        XCTAssertEqual(KokoroAneComputeUnits().postAlbert, .cpuOnly)
    }

    /// Real models, gated like the other Kokoro-ANE E2E tests. Fails on v0.18.4's routing.
    func testRepeatedShortSentenceSynthesizesEveryTime() async throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_KOKOROANE_E2E"] == "1",
            "Set FLUIDAUDIO_RUN_KOKOROANE_E2E=1 to run end-to-end Kokoro-ANE synth tests."
        )
        let sentences = [
            "Large the and garlic and and the milk with a a.",
            "Thinly large a a minute to bring with and, for.",
        ]
        for version in [KokoroAneVersion.legacy, .v3] {
            let manager = KokoroAneManager(version: version)
            try await manager.initialize()
            for sentence in sentences {
                for attempt in 1...3 {
                    do {
                        let result = try await manager.synthesizeDetailed(text: sentence, voice: "af_heart")
                        XCTAssertEqual(result.encoderTokens, 48, "the trigger is PostAlbert's default shape")
                        XCTAssertFalse(result.samples.isEmpty)
                    } catch {
                        XCTFail("\(version) attempt \(attempt) of \"\(sentence)\": \(error)")
                    }
                }
            }
        }
    }
}
