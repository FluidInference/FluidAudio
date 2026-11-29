#if TTS
import Foundation
import XCTest

@testable import FluidAudio

/// The decoder buckets loaded on first use, on the real v3 models: opt-in with `FLUIDAUDIO_RUN_KOKORO_V3=1`
/// (routing and cache knobs as in `KokoroAneV3Tests`). The pure parts of the mechanism are in
/// `KokoroAneLazyTableTests`.
final class KokoroAneV3LazyBucketTests: XCTestCase {

    private static var enabled: Bool { ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_KOKORO_V3"] == "1" }
    private static var cacheRoot: URL? {
        ProcessInfo.processInfo.environment["KOKORO_V3_TEST_CACHE"].map { URL(fileURLWithPath: $0) }
    }
    private static var routing: KokoroAneComputeUnits {
        switch ProcessInfo.processInfo.environment["KOKORO_V3_TEST_UNITS"] {
        case "aneTailGpu": return .aneTailGpu
        case "aneTailCpu": return .aneTailCpu
        default: return .default
        }
    }

    /// 91 phonemes, 226 frames (5.65 s) at speed 1 on the English frontend: above the 200-frame bucket,
    /// within the 240 one (pinned since `8707eee7`).
    static let longSentence =
        "But it is, returned she, for Missus Long has just been here, and she told me all about it."

    private static func rms(_ values: [Float]) -> Double {
        (values.reduce(0) { $0 + Double($1) * Double($1) } / Double(max(values.count, 1))).squareRoot()
    }

    /// RMS per 600-sample acoustic frame (25 ms at 24 kHz).
    private static func envelope(_ samples: [Float], hop: Int = 600) -> [Float] {
        stride(from: 0, to: samples.count - hop + 1, by: hop).map { start in
            var sum = 0.0
            for index in start..<(start + hop) { sum += Double(samples[index]) * Double(samples[index]) }
            return Float((sum / Double(hop)).squareRoot())
        }
    }

    private static func correlation(_ a: [Float], _ b: [Float]) -> Double {
        let count = Double(min(a.count, b.count))
        let meanA = a.reduce(0) { $0 + Double($1) } / count
        let meanB = b.reduce(0) { $0 + Double($1) } / count
        var cross = 0.0
        var squareA = 0.0
        var squareB = 0.0
        for (x, y) in zip(a, b) {
            cross += (Double(x) - meanA) * (Double(y) - meanB)
            squareA += (Double(x) - meanA) * (Double(x) - meanA)
            squareB += (Double(y) - meanB) * (Double(y) - meanB)
        }
        return cross / (squareA * squareB).squareRoot()
    }

    /// `initialize()` loads no decoder bucket; the first request in a bucket loads that bucket alone,
    /// charged to it as `BucketLoad`; the next request in it finds it loaded; two requests racing for
    /// the same unloaded bucket share one load; `prewarm` loads the rest.
    func testBucketsLoadOnFirstUse() async throws {
        try XCTSkipUnless(Self.enabled, "Explicitly enable the bounded real-model integration check")
        let store = KokoroAneModelStore(directory: Self.cacheRoot, computeUnits: Self.routing, version: .v3)
        let manager = KokoroAneManager(directory: Self.cacheRoot, modelStore: store)
        try await manager.initialize()
        let buckets = await store.v3DecoderBuckets
        try XCTSkipIf(buckets.isEmpty, "no decoder buckets on this route (base chain)")
        var loaded = await store.v3LoadedBuckets
        XCTAssertEqual(loaded, [], "initialize() loads no bucket")
        let largest = await store.v3LargestDecoderBucket
        XCTAssertEqual(largest, buckets.last)

        // A short sentence: the smallest bucket that holds its frames, loaded by this request.
        let short = try await manager.synthesizeDetailed(text: "Your next meeting is the design review at four.")
        let folded = await store.isFoldedGeneratorActive
        try XCTSkipUnless(
            KokoroAneV3Pipeline.usesFastVocoder(Self.routing) || folded,
            "The compute plan refused the fold packages on this Neural Engine")
        XCTAssertTrue(short.usedFastVocoder)
        let shortBucket = try XCTUnwrap(KokoroAneV3Pipeline.bucket(fitting: short.acousticFrames, in: buckets))
        loaded = await store.v3LoadedBuckets
        XCTAssertEqual(loaded, [shortBucket], "only the bucket the request landed in")
        XCTAssertGreaterThan(short.timings.decoder, 0)

        // The same request again: loaded already, so the decoder time is the predict alone.
        let again = try await manager.synthesizeDetailed(text: "Your next meeting is the design review at four.")
        XCTAssertEqual(again.acousticFrames, short.acousticFrames)
        XCTAssertLessThan(again.timings.decoder, short.timings.decoder, "the first request paid the load")
        XCTAssertLessThan(
            again.timings.decoder, 150, "a warm decoder predict, no load (-Onone input conversion included)")
        loaded = await store.v3LoadedBuckets
        XCTAssertEqual(loaded, [shortBucket])

        // Two requests racing into another bucket: one load, both served from it.
        let medium = "The river was quiet that morning, and nobody spoke until the boats came in."
        async let first = manager.synthesizeDetailed(text: medium)
        async let second = manager.synthesizeDetailed(text: medium)
        let (a, b) = try await (first, second)
        XCTAssertEqual(a.inputIds, b.inputIds)
        XCTAssertEqual(a.acousticFrames, b.acousticFrames)
        XCTAssertTrue(a.usedFastVocoder)
        XCTAssertTrue(b.usedFastVocoder)
        let mediumBucket = try XCTUnwrap(KokoroAneV3Pipeline.bucket(fitting: a.acousticFrames, in: buckets))
        loaded = await store.v3LoadedBuckets
        XCTAssertEqual(loaded, Set([shortBucket, mediumBucket]).sorted())

        // Prewarm loads every remaining bucket.
        _ = try await store.prewarm()
        loaded = await store.v3LoadedBuckets
        XCTAssertEqual(loaded, buckets, "prewarm loads every bucket on disk")
        // cleanup() drops them; a reload starts over, unloaded.
        await manager.cleanup()
        try await store.loadIfNeeded()
        loaded = await store.v3LoadedBuckets
        XCTAssertEqual(loaded, [])
        await manager.cleanup()
    }

    /// `initialize(prewarm: .stages)` leaves no bucket to load on the first request.
    func testStagesPrewarmLoadsEveryBucket() async throws {
        try XCTSkipUnless(Self.enabled, "Explicitly enable the bounded real-model integration check")
        let store = KokoroAneModelStore(directory: Self.cacheRoot, computeUnits: Self.routing, version: .v3)
        let manager = KokoroAneManager(directory: Self.cacheRoot, modelStore: store)
        try await manager.initialize(prewarm: .stages)
        let buckets = await store.v3DecoderBuckets
        let loaded = await store.v3LoadedBuckets
        XCTAssertEqual(loaded, buckets)
        let result = try await manager.synthesizeDetailed(text: "Hello world.")
        XCTAssertEqual(result.samples.count, result.acousticFrames * 600)
        if !buckets.isEmpty {
            XCTAssertLessThan(result.timings.decoder, 150, "no bucket load on the first request")
        }
        await manager.cleanup()
    }

    /// A 5-6 s sentence (201-240 frames) takes the 240 bucket where it is on disk and speaks like the base
    /// chain it replaces: the folded generator (Metal-free route) or the fast generator (GPU route) against
    /// the base Noise/Vocoder/Tail chain, which the 120/160/200 set of `7b391e2d` sent it to.
    /// The two fp16 generators differ by phase noise that the raw waveform correlation sums over the
    /// sentence (0.986-0.996 over four sentences of 133-226 frames on an M5 Pro, 15-21 dB SNR between
    /// them, the 240 package itself at 45 dB against fp32 PyTorch in model-lab), so the check is the
    /// frame-rate energy envelope and the level, as `KokoroAneV3AlbertBucketTests` compares the two
    /// Albert graphs, with the raw correlation as a floor.
    func testLongSentenceTakesThe240BucketAndMatchesTheBaseChain() async throws {
        try XCTSkipUnless(Self.enabled, "Explicitly enable the bounded real-model integration check")
        let store = KokoroAneModelStore(directory: Self.cacheRoot, computeUnits: Self.routing, version: .v3)
        let manager = KokoroAneManager(directory: Self.cacheRoot, modelStore: store)
        try await manager.initialize()
        let buckets = await store.v3DecoderBuckets
        try XCTSkipUnless(buckets.contains(240), "no 240 bucket on disk: \(buckets)")
        let fast = try await manager.synthesizeDetailed(text: Self.longSentence)
        let folded = await store.isFoldedGeneratorActive
        try XCTSkipUnless(
            KokoroAneV3Pipeline.usesFastVocoder(Self.routing) || folded,
            "The compute plan refused the fold packages on this Neural Engine")
        XCTAssertTrue((201...240).contains(fast.acousticFrames), "\(fast.acousticFrames) frames")
        XCTAssertTrue(fast.usedFastVocoder, "the 240 bucket serves 201-240 frames")
        XCTAssertEqual(fast.timings.vocoder, 0)
        XCTAssertGreaterThan(fast.timings.generator, 0)
        let loaded = await store.v3LoadedBuckets
        XCTAssertEqual(loaded, [240])
        await manager.cleanup()

        let base = KokoroAneManager(
            directory: Self.cacheRoot, computeUnits: Self.routing, version: .v3, foldedGenerator: false)
        let baseResult: KokoroAneSynthesisResult
        if KokoroAneV3Pipeline.usesFastVocoder(Self.routing) {
            // The GPU route has no `foldedGenerator:` switch: render the same tokens above every bucket
            // by a pipeline whose decoder folder holds no 240 bucket, which the base chain then serves.
            let root = try KokoroAneV3Assets.cacheDirectory(variant: .english, directory: Self.cacheRoot)
            let pinnedOnly = FileManager.default.temporaryDirectory.appendingPathComponent(
                "kokoro-decoder-pinned-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: pinnedOnly, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: pinnedOnly) }
            let decoders = root.appendingPathComponent("decoder", isDirectory: true)
            for name in ["KokoroDecoderPre_120.mlmodelc", "KokoroDecoderPre_200.mlmodelc"] {
                try FileManager.default.createSymbolicLink(
                    at: pinnedOnly.appendingPathComponent(name),
                    withDestinationURL: decoders.appendingPathComponent(name))
            }
            let pipeline = try KokoroAneV3Pipeline(
                baseDirectory: root.appendingPathComponent("base"), fastDirectory: root.appendingPathComponent("fast"),
                decoderDirectory: pinnedOnly, computeUnits: Self.routing)
            let pack = try KokoroAneVoicePack.load(
                from: try await KokoroAneV3Assets.ensureVoice(
                    KokoroAneVariant.english.defaultVoice, variant: .english, root: root))
            let (styleS, styleTimbre) = pack.slice(for: KokoroAneVocab.phonemeLength(fast.phonemes))
            let rendered = try await pipeline.synthesize(inputIds: fast.inputIds, style: styleTimbre + styleS)
            baseResult = KokoroAneSynthesisResult(
                samples: rendered.samples, sampleRate: KokoroAneConstants.sampleRate,
                encoderTokens: fast.inputIds.count, acousticFrames: rendered.acousticFrames,
                timings: KokoroAneModelStore.stageTimings(rendered.stageMilliseconds), inputIds: fast.inputIds,
                predictedDurations: rendered.durationFrames, usedFastVocoder: rendered.usedFastVocoder)
        } else {
            baseResult = try await base.synthesizeDetailed(text: Self.longSentence)
        }
        XCTAssertFalse(baseResult.usedFastVocoder)
        XCTAssertGreaterThan(baseResult.timings.vocoder, 0)
        XCTAssertEqual(baseResult.acousticFrames, fast.acousticFrames)
        XCTAssertEqual(baseResult.samples.count, fast.samples.count)
        let correlation = Self.correlation(fast.samples, baseResult.samples)
        let envelope = Self.correlation(Self.envelope(fast.samples), Self.envelope(baseResult.samples))
        let level = 20 * log10(Self.rms(fast.samples) / Self.rms(baseResult.samples))
        XCTAssertGreaterThan(envelope, 0.99)
        XCTAssertGreaterThan(correlation, 0.98)
        XCTAssertEqual(level, 0, accuracy: 0.25)
        let chain = baseResult.timings.noise + baseResult.timings.vocoder + baseResult.timings.tail
        print(
            "240 bucket: \(fast.acousticFrames) frames, correlation \(String(format: "%.5f", correlation)) with the base "
                + "chain (envelope \(String(format: "%.5f", envelope))), level \(String(format: "%+.3f", level)) dB; generator "
                + "\(String(format: "%.1f", fast.timings.generator)) vs Noise/Vocoder/Tail "
                + "\(String(format: "%.1f", chain)) ms")
        await base.cleanup()
    }

    /// The text API packs sentences by predicted frames: every packed chunk of the eight Harvard sentences
    /// lands in a bucket (no chunk overshoots the largest one), the first chunk is the first sentence alone
    /// under the default policy, and the three policies render the same words.
    func testPackedChunksStayWithinTheBuckets() async throws {
        try XCTSkipUnless(Self.enabled, "Explicitly enable the bounded real-model integration check")
        let store = KokoroAneModelStore(directory: Self.cacheRoot, computeUnits: Self.routing, version: .v3)
        let manager = KokoroAneManager(directory: Self.cacheRoot, modelStore: store)
        try await manager.initialize()
        let buckets = await store.v3DecoderBuckets
        try XCTSkipIf(buckets.isEmpty, "no decoder buckets on this route (base chain)")
        let largest = try XCTUnwrap(buckets.last)
        let cap = try await manager.packCap(speed: 1)
        XCTAssertEqual(cap, min(KokoroAneSentenceChunker.packCap(frames: largest, speed: 1), 126))
        let phonemes = try await manager.phonemes(for: KokoroAneV3StreamTests.paragraph)
        let sentences = KokoroAneManager.chunks(
            of: phonemes, sources: nil, version: .v3, policy: .sentencePerChunk, packCap: cap)
        XCTAssertEqual(sentences.count, 8)

        var parts: [KokoroAneSynthesisResult] = []
        for try await part in manager.synthesizeStreaming(text: KokoroAneV3StreamTests.paragraph) {
            parts.append(part)
        }
        let folded = await store.isFoldedGeneratorActive
        try XCTSkipUnless(
            KokoroAneV3Pipeline.usesFastVocoder(Self.routing) || folded,
            "The compute plan refused the fold packages on this Neural Engine")
        XCTAssertEqual(parts.first?.phonemes, sentences.first?.phonemes, "the first chunk is the first sentence")
        XCTAssertLessThan(parts.count, 8, "the rest is packed")
        for (index, part) in parts.enumerated() {
            let estimate = KokoroAneSentenceChunker.estimatedFrames(
                phonemes: KokoroAneVocab.phonemeLength(part.phonemes), speed: 1)
            XCTAssertLessThanOrEqual(estimate, largest, "chunk \(index + 1) was packed within the estimate")
            XCTAssertLessThanOrEqual(
                part.acousticFrames, largest, "chunk \(index + 1): \(part.acousticFrames) frames overshoot the buckets")
            XCTAssertTrue(part.usedFastVocoder, "chunk \(index + 1) took a bucket")
        }
        // Every policy speaks the same tokens in the same order; only the per-chunk BOS/EOS and the
        // spaces at the chunk seams differ.
        let vocab = try await store.vocabulary()
        let seam: Set<Int32> = [KokoroAneConstants.bosTokenId, try vocab.encode(" ")[1]]
        let streamed = parts.flatMap(\.inputIds).filter { !seam.contains($0) }
        XCTAssertEqual(streamed.count, phonemes.unicodeScalars.filter { $0 != " " }.count)
        for policy in [KokoroAneChunkPolicy.sentencePerChunk, .packed] {
            await manager.setChunkPolicy(policy)
            let result = try await manager.synthesizeDetailed(text: KokoroAneV3StreamTests.paragraph)
            XCTAssertEqual(result.inputIds.filter { !seam.contains($0) }, streamed, "\(policy)")
            XCTAssertEqual(result.phonemes, phonemes, "\(policy)")
            XCTAssertTrue(result.usedFastVocoder, "\(policy)")
        }
        await manager.cleanup()
    }
}
#endif
