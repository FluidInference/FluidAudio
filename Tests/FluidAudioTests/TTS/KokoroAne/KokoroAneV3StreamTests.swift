#if TTS
import Foundation
import XCTest

@testable import FluidAudio

/// Real-model check of v3 sentence chunking and the streaming API, opt-in with
/// `FLUIDAUDIO_RUN_KOKORO_V3=1` (see `KokoroAneV3Tests` for the routing and cache knobs).
final class KokoroAneV3StreamTests: XCTestCase {

    static let paragraph =
        "The birch canoe slid on the smooth planks. Glue the sheet to the dark blue background. "
        + "It's easy to tell the depth of a well. These days a chicken leg is a rare dish. "
        + "Rice is often served in round bowls. The juice of lemons makes fine punch. "
        + "The box was thrown beside the parked truck. The hogs were fed chopped corn and garbage."

    private static var routing: KokoroAneComputeUnits {
        switch ProcessInfo.processInfo.environment["KOKORO_V3_TEST_UNITS"] {
        case "aneTailGpu": return .aneTailGpu
        case "aneTailCpu": return .aneTailCpu
        default: return .default
        }
    }

    func testStreamChunksConcatenateToTheDetailedResult() async throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_KOKORO_V3"] == "1",
            "Explicitly enable the bounded real-model integration check")
        let directory = ProcessInfo.processInfo.environment["KOKORO_V3_TEST_CACHE"].map { URL(fileURLWithPath: $0) }
        let manager = KokoroAneManager(directory: directory, computeUnits: Self.routing, version: .v3)
        try await manager.initialize()

        let phonemes = try await manager.phonemes(for: Self.paragraph)
        let expected = KokoroAneManager.chunks(of: phonemes, sources: nil, version: .v3)
        XCTAssertEqual(expected.count, 8, "one Harvard sentence per chunk")

        var parts: [KokoroAneSynthesisResult] = []
        for try await part in manager.synthesizeStream(text: Self.paragraph) {
            parts.append(part)
        }
        XCTAssertEqual(parts.map(\.phonemes), expected.map(\.phonemes))
        for (index, part) in parts.enumerated() {
            XCTAssertLessThanOrEqual(part.encoderTokens, 64, "every chunk fits the 64-token Albert bucket")
            XCTAssertEqual(part.normalizedText, Self.paragraph)
            XCTAssertEqual(part.samples.count, part.acousticFrames * 600)
            XCTAssertEqual(part.predictedDurations.reduce(0) { $0 + Int($1) }, part.acousticFrames)
            XCTAssertEqual(part.usedFastVocoder, KokoroAneV3Pipeline.usesFastVocoder(Self.routing))
            guard index > 0 else { continue }
            // The utterance-initial silence is gone: the chunk opens on its first word
            // (or BOS had no silent frame left to drop).
            let first = part.samples.prefix(600).reduce(Float(0)) { $0 + $1 * $1 }
            XCTAssertTrue(
                (first / 600).squareRoot() >= 1e-3 || part.predictedDurations.first == 0,
                "chunk \(index + 1) still starts with silence")
        }

        // The one-shot API renders the same chunks and joins them.
        let detailed = try await manager.synthesizeDetailed(text: Self.paragraph)
        let joined = KokoroAneSynthesisResult.concatenating(parts)
        XCTAssertEqual(detailed.phonemes, phonemes)
        XCTAssertEqual(detailed.normalizedText, Self.paragraph)
        XCTAssertEqual(detailed.inputIds, joined.inputIds)
        XCTAssertEqual(detailed.predictedDurations, joined.predictedDurations)
        XCTAssertEqual(detailed.acousticFrames, joined.acousticFrames)
        XCTAssertEqual(detailed.encoderTokens, joined.encoderTokens)
        XCTAssertEqual(detailed.samples.count, joined.samples.count)
        // Same chunks, same audio: two passes over the same input differ by about 1e-3 on
        // the fp16 stages (run to run), never by a shifted or missing frame.
        let difference = zip(detailed.samples, joined.samples).map { abs($0 - $1) }.max() ?? 1
        XCTAssertLessThan(difference, 0.01, "same chunks, same audio")

        // A short text is a single element, identical to the detailed result.
        var single: [KokoroAneSynthesisResult] = []
        for try await part in manager.synthesizeStream(text: "Hello world.") {
            single.append(part)
        }
        XCTAssertEqual(single.count, 1)
        XCTAssertEqual(single.first?.normalizedText, "Hello world.")
        let hello = try await manager.synthesizeDetailed(text: "Hello world.")
        XCTAssertEqual(single.first?.inputIds, hello.inputIds)

        // Leaving the loop cancels the rest; the manager stays usable.
        var delivered = 0
        for try await _ in manager.synthesizeStream(text: Self.paragraph) {
            delivered += 1
            break
        }
        XCTAssertEqual(delivered, 1)
        let after = try await manager.synthesizeDetailed(text: "Hello again.")
        XCTAssertGreaterThan(after.samples.count, 0)
        await manager.cleanup()
    }
}
#endif
