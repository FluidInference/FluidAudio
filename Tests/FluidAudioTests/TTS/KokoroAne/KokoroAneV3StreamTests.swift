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

    /// One 32-word sentence: well over the 64-token bucket, so it is a single pass
    /// through the base Albert, never cut at a clause.
    static let storm =
        "Although the storm had passed by midnight, the river kept rising for two more days, and the town "
        + "council finally ordered everyone living near the old mill to move to higher ground."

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
        let store = KokoroAneModelStore(directory: directory, computeUnits: Self.routing, version: .v3)
        let manager = KokoroAneManager(directory: directory, modelStore: store)
        try await manager.initialize()
        let phonemes = try await manager.phonemes(for: Self.paragraph)
        // The manager's default policy: the first sentence alone, the rest packed to the frames the
        // largest decoder bucket holds (one sentence per chunk with the pinned 200-frame bucket alone).
        let cap = try await manager.packCap(speed: 1)
        let expected = KokoroAneManager.chunks(
            of: phonemes, sources: nil, version: .v3, policy: .firstSentenceThenPacked, packCap: cap)
        XCTAssertTrue((2...8).contains(expected.count), "\(expected.count) chunks at a cap of \(cap) phonemes")
        XCTAssertEqual(
            KokoroAneManager.chunks(of: phonemes, sources: nil, version: .v3).count, 8, "one Harvard sentence per 62")

        var parts: [KokoroAneSynthesisResult] = []
        for try await part in manager.synthesizeStreaming(text: Self.paragraph) {
            parts.append(part)
        }
        // The decoder buckets serve a chunk on the GPU route, and on the Metal-free route when the
        // folded generator's packages passed the gate (checked by the first chunk that loaded one).
        let folded = await store.isFoldedGeneratorActive
        let bucketed = KokoroAneV3Pipeline.usesFastVocoder(Self.routing) || folded
        XCTAssertEqual(parts.map(\.phonemes), expected.map(\.phonemes))
        let maxStaticTokens = await store.v3MaxStaticTokens
        for (index, part) in parts.enumerated() {
            XCTAssertLessThanOrEqual(part.encoderTokens, maxStaticTokens, "every chunk fits a static Albert bucket")
            XCTAssertEqual(part.normalizedText, Self.paragraph)
            XCTAssertEqual(part.samples.count, part.acousticFrames * 600)
            XCTAssertEqual(part.predictedDurations.reduce(0) { $0 + Int($1) }, part.acousticFrames)
            XCTAssertEqual(part.usedFastVocoder, bucketed, "chunk \(index + 1)")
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
        for try await part in manager.synthesizeStreaming(text: "Hello world.") {
            single.append(part)
        }
        XCTAssertEqual(single.count, 1)
        XCTAssertEqual(single.first?.normalizedText, "Hello world.")
        let hello = try await manager.synthesizeDetailed(text: "Hello world.")
        XCTAssertEqual(single.first?.inputIds, hello.inputIds)

        // A long sentence is one pass: never cut at a clause, so it needs the base
        // Albert, which the text API loads on demand for it.
        var loaded = await store.isBaseAlbertLoaded
        XCTAssertFalse(loaded, "the paragraph's sentences all fit the static buckets")
        var long: [KokoroAneSynthesisResult] = []
        for try await part in manager.synthesizeStreaming(text: Self.storm) {
            long.append(part)
        }
        XCTAssertEqual(long.count, 1, "one 32-word sentence, one pass")
        let storm = try XCTUnwrap(long.first)
        XCTAssertGreaterThan(storm.encoderTokens, 64)
        XCTAssertEqual(storm.samples.count, storm.acousticFrames * 600)
        XCTAssertEqual(storm.normalizedText, Self.storm)
        let stormPhonemes = try await manager.phonemes(for: Self.storm)
        XCTAssertEqual(storm.phonemes, stormPhonemes)
        XCTAssertEqual(KokoroAneManager.chunks(of: stormPhonemes, sources: nil, version: .v3).count, 1)
        loaded = await store.isBaseAlbertLoaded
        XCTAssertTrue(loaded, "the long sentence loaded the base Albert")
        // Over 200 frames (10 s of speech): the base chain on every route.
        XCTAssertGreaterThan(storm.acousticFrames, 200)
        XCTAssertFalse(storm.usedFastVocoder)
        // A sentence past the 64-token bucket but within 200 frames (80 tokens, ~190 frames)
        // is one pass too: the 128-token bucket where present, else the base Albert, then the
        // decoder bucket where the route has one.
        let river = "The river was quiet that morning, and nobody spoke until the boats came in."
        var riverParts: [KokoroAneSynthesisResult] = []
        for try await part in manager.synthesizeStreaming(text: river) {
            riverParts.append(part)
        }
        XCTAssertEqual(riverParts.count, 1, "never cut at the comma")
        let riverPass = try XCTUnwrap(riverParts.first)
        XCTAssertGreaterThan(riverPass.encoderTokens, 64)
        XCTAssertLessThanOrEqual(riverPass.acousticFrames, 200)
        XCTAssertEqual(riverPass.usedFastVocoder, bucketed)

        // Leaving the loop cancels the rest; the manager stays usable.
        var delivered = 0
        for try await _ in manager.synthesizeStreaming(text: Self.paragraph) {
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
