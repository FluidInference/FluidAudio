import Foundation
import XCTest

@testable import FluidAudio

/// `initialize()` on the English variant builds the Misaki frontend, so the
/// first text request does not pay the lexicon load; other entry points keep
/// building it on first use.
final class KokoroAneEnglishFrontendWarmupTests: XCTestCase {

    func testFrontendIsNotBuiltBeforeInitialize() async {
        let manager = KokoroAneManager()
        let ready = await manager.isEnglishPhonemizerReady
        XCTAssertFalse(ready)
    }

    func testInitializeBuildsTheEnglishFrontend() async throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_KOKOROANE_E2E"] == "1",
            "Set FLUIDAUDIO_RUN_KOKOROANE_E2E=1 to run against the real Kokoro-ANE models.")
        let manager = KokoroAneManager()
        try await manager.initialize()
        let ready = await manager.isEnglishPhonemizerReady
        XCTAssertTrue(ready, "initialize() must leave the lexicon-backed frontend built")

        // The warm frontend gives the lexicon weak form, not the BART citation form.
        let phonemes = try await manager.phonemes(for: "I want to go.")
        XCTAssertEqual(phonemes, "ˈI wˈɑnt tu ɡˌO.")

        // Overrides invalidate the cached frontend; it is rebuilt on first use.
        await manager.setEnglishCustomLexicon(["to": "tə"])
        let cleared = await manager.isEnglishPhonemizerReady
        XCTAssertFalse(cleared)
        let overridden = try await manager.phonemes(for: "I want to go.")
        XCTAssertEqual(overridden, "ˈI wˈɑnt tə ɡˌO.")
        let rebuilt = await manager.isEnglishPhonemizerReady
        XCTAssertTrue(rebuilt)
    }
}
