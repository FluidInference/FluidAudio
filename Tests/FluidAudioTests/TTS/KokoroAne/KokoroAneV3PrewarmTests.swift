#if TTS
import CoreML
import Foundation
import XCTest

@testable import FluidAudio

/// v3 startup: the prewarm passes and the deferred base Albert. The real-model
/// checks are opt-in with `FLUIDAUDIO_RUN_KOKORO_V3=1` (routing and cache knobs as
/// in `KokoroAneV3Tests`).
final class KokoroAneV3PrewarmTests: XCTestCase {

    // MARK: - Shapes (no models)

    func testPrewarmShapesPairEachAlbertBucketWithADecoderBucket() {
        let gpu = KokoroAneV3Pipeline.prewarmShapes(
            albertBuckets: [32, 64], decoderBuckets: [120, 200], postAlbert: .cpuOnly)
        XCTAssertEqual(gpu.map(\.tokens), [32, 64])
        XCTAssertEqual(gpu.map(\.frames), [120, 200])
        // The Metal-free route has no decoder buckets: the base chain is warmed at the same frame counts.
        let cpu = KokoroAneV3Pipeline.prewarmShapes(albertBuckets: [32, 64], decoderBuckets: [], postAlbert: .cpuOnly)
        XCTAssertEqual(cpu.map(\.tokens), [32, 64])
        XCTAssertEqual(cpu.map(\.frames), KokoroAneV3Pipeline.baseChainPrewarmFrames)
        // More Albert buckets than decoder buckets share the last one.
        let three = KokoroAneV3Pipeline.prewarmShapes(
            albertBuckets: [16, 32, 64], decoderBuckets: [120], postAlbert: .cpuOnly)
        XCTAssertEqual(three.map(\.frames), [120, 120, 120])
        // More decoder buckets than Albert buckets: every decoder bucket is still warmed, the
        // extra passes reusing the largest Albert bucket (the 160 fold bucket beside 120/200).
        let decoders = KokoroAneV3Pipeline.prewarmShapes(
            albertBuckets: [32, 64], decoderBuckets: [120, 160, 200], postAlbert: .cpuOnly)
        XCTAssertEqual(decoders.map(\.tokens), [32, 64, 64])
        XCTAssertEqual(decoders.map(\.frames), [120, 160, 200])
        for (albert, decoder) in [
            ([32, 64], [120, 160, 200]), ([32, 64, 128], [120, 160, 200]), ([32, 64], [120]),
        ] {
            let shapes = KokoroAneV3Pipeline.prewarmShapes(
                albertBuckets: albert, decoderBuckets: decoder, postAlbert: .cpuOnly)
            XCTAssertEqual(Set(shapes.map(\.frames)), Set(decoder), "every decoder bucket is in the plan")
            XCTAssertEqual(Set(shapes.map(\.tokens)), Set(albert), "every Albert bucket is in the plan")
            XCTAssertEqual(shapes.count, max(albert.count, decoder.count))
        }
        XCTAssertTrue(
            KokoroAneV3Pipeline.prewarmShapes(albertBuckets: [], decoderBuckets: [], postAlbert: .cpuOnly).isEmpty)
        XCTAssertTrue(
            KokoroAneV3Pipeline.prewarmShapes(albertBuckets: [], decoderBuckets: [120], postAlbert: .cpuOnly).isEmpty,
            "no Albert bucket, no pass")
    }

    // #1155, #1200: PostAlbert fails on its second call at exactly 48 tokens unless it runs `.cpuOnly`.
    func testPrewarmNeverRunsPostAlbertAt48TokensOffTheCpu() {
        for units in [MLComputeUnits.cpuAndNeuralEngine, .cpuAndGPU, .all] {
            let shapes = KokoroAneV3Pipeline.prewarmShapes(
                albertBuckets: [32, 48, 64], decoderBuckets: [], postAlbert: units)
            XCTAssertEqual(shapes.map(\.tokens), [32, 47, 64], "\(units.rawValue)")
        }
        let cpuOnly = KokoroAneV3Pipeline.prewarmShapes(
            albertBuckets: [32, 48, 64], decoderBuckets: [], postAlbert: .cpuOnly)
        XCTAssertEqual(cpuOnly.map(\.tokens), [32, 48, 64])
        for routing in [KokoroAneComputeUnits.aneTailGpu, .aneTailCpu, .cpuOnly, .allAne] {
            let shapes = KokoroAneV3Pipeline.prewarmShapes(
                albertBuckets: [32, 48, 64], decoderBuckets: [120, 200], postAlbert: routing.postAlbert)
            XCTAssertTrue(
                shapes.allSatisfy { $0.tokens != 48 || routing.postAlbert == .cpuOnly },
                "48-token PostAlbert warm on \(routing.postAlbert.rawValue)")
        }
    }

    func testEvenDurationsSumToTheFrames() {
        for (tokens, frames) in [(32, 120), (64, 200), (47, 200), (5, 3)] {
            let durations = KokoroAneV3Pipeline.evenDurations(tokens: tokens, frames: frames)
            XCTAssertEqual(durations.count, tokens)
            XCTAssertEqual(durations.reduce(0) { $0 + Int($1) }, frames)
            XCTAssertLessThanOrEqual((durations.max() ?? 0) - (durations.min() ?? 0), 1, "as even as possible")
        }
        XCTAssertEqual(KokoroAneV3Pipeline.evenDurations(tokens: 5, frames: 3), [1, 1, 1, 0, 0])
        XCTAssertEqual(KokoroAneV3Pipeline.evenDurations(tokens: 0, frames: 10), [])
    }

    func testPrewarmOptions() {
        XCTAssertEqual(KokoroAnePrewarm.all, [.stages, .baseAlbert])
        XCTAssertTrue(KokoroAnePrewarm().isEmpty)
        XCTAssertNotEqual(KokoroAnePrewarm.stages, .baseAlbert)
        XCTAssertTrue(KokoroAnePrewarm.all.contains(.stages))
    }

    // MARK: - Deferred base Albert states (no models)

    func testBaseAlbertStatesBeforeTheStoreLoads() async throws {
        let store = KokoroAneModelStore(version: .v3)
        var loaded = await store.isBaseAlbertLoaded
        XCTAssertFalse(loaded)
        // Nothing to load into yet: no task is started and the request is refused, not deferred.
        await store.startLoadingBaseAlbert()
        loaded = await store.isBaseAlbertLoaded
        XCTAssertFalse(loaded)
        do {
            try await store.ensureBaseAlbert()
            XCTFail("ensureBaseAlbert succeeded without a loaded store")
        } catch let error as KokoroAneError {
            guard case .modelNotLoaded = error else { return XCTFail("\(error)") }
        }
        await store.cleanup()
        loaded = await store.isBaseAlbertLoaded
        XCTAssertFalse(loaded)
        // The legacy runtime has nothing to prewarm and says so without loading anything.
        let legacy = try await KokoroAneModelStore(version: .legacy).prewarm()
        XCTAssertTrue(legacy.isEmpty)
    }

    // MARK: - Real models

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
    /// 175 phonemes, one sentence: above every static Albert bucket (the pinned 64 and a
    /// `KokoroAlbert_128` where present), so phoneme input takes the base Albert.
    private static let longPhonemes = KokoroAneSentenceChunkerTests.storm

    /// `<stage>_<bucket>` for every `<bundle><bucket>` bundle in a folder of the cache, as the
    /// pipeline discovers them: `Albert_32`/`Albert_64` in `fast/` (plus `Albert_128` where that
    /// bundle is present), `Decoder_120`/`Decoder_200` in `decoder/` (plus `Decoder_160`).
    private static func bucketStages(_ stage: String, bundle: String, in folder: String) throws -> Set<String> {
        let directory = try KokoroAneV3Assets.cacheDirectory(variant: .english, directory: cacheRoot)
            .appendingPathComponent(folder)
        let names = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { ["mlmodelc", "mlpackage"].contains($0.pathExtension) }
            .map(\.lastPathComponent).filter { $0.hasPrefix(bundle) }
        return Set(names.map { "\(stage)_" + $0.split(separator: ".")[0].dropFirst(bundle.count) })
    }

    private static func albertStages() throws -> Set<String> {
        let stages = try bucketStages("Albert", bundle: "KokoroAlbert_", in: "fast")
        XCTAssertTrue(stages.isSuperset(of: ["Albert_32", "Albert_64"]), "\(stages)")
        return stages
    }

    private static func decoderStages() throws -> Set<String> {
        let stages = try bucketStages("Decoder", bundle: "KokoroDecoderPre_", in: "decoder")
        XCTAssertTrue(stages.isSuperset(of: ["Decoder_120", "Decoder_200"]), "\(stages)")
        return stages
    }

    func testPrewarmRunsEveryStaticStageAndLeavesTheBaseAlbertAlone() async throws {
        try XCTSkipUnless(Self.enabled, "Explicitly enable the bounded real-model integration check")
        let store = KokoroAneModelStore(directory: Self.cacheRoot, computeUnits: Self.routing, version: .v3)
        let manager = KokoroAneManager(directory: Self.cacheRoot, modelStore: store)
        try await manager.initialize()
        var warmed = await store.isPrewarmed
        XCTAssertFalse(warmed)
        let timings = try await store.prewarm()
        var expected: Set<String> = try Self.albertStages().union(["PostAlbert", "Alignment", "Prosody"])
        let folded = await store.isFoldedGeneratorActive
        if KokoroAneV3Pipeline.usesFastVocoder(Self.routing) {
            expected.formUnion(try Self.decoderStages().union(["NativeSource", "SourceGenerator", "BucketLoad"]))
        } else if folded {
            // Metal-free route with the fold packages: the masked decoder feeds the folded generator. Every
            // decoder bucket on disk is loaded by its first pass here (`BucketLoad`).
            expected.formUnion(
                try Self.decoderStages().union(
                    ["NativeSource", "FoldedInputs", "FoldedGenerator", "FoldedTail", "BucketLoad"]))
        } else {
            expected.formUnion(["Noise", "Vocoder", "Tail"])
        }
        XCTAssertEqual(Set(timings.keys), expected, "one pass per static Albert bucket, every served stage once")
        XCTAssertFalse(timings.keys.contains("Albert"), "the flexible base Albert is not a static path")
        let loaded = await store.isBaseAlbertLoaded
        XCTAssertFalse(loaded, "prewarm must not load the base Albert")
        let buckets = await store.v3DecoderBuckets
        let loadedBuckets = await store.v3LoadedBuckets
        XCTAssertEqual(loadedBuckets, buckets, "prewarm loads every decoder bucket on disk")
        // Idempotent: the stages stay warm until cleanup(), so a second call runs nothing.
        warmed = await store.isPrewarmed
        XCTAssertTrue(warmed)
        let again = try await store.prewarm()
        XCTAssertTrue(again.isEmpty, "a second prewarm must not run the passes again")
        try await manager.initialize(prewarm: .stages)
        warmed = await store.isPrewarmed
        XCTAssertTrue(warmed)
        // The warmed pipeline still renders text normally.
        let result = try await manager.synthesizeDetailed(text: "Hello world.")
        XCTAssertEqual(result.samples.count, result.acousticFrames * 600)
        XCTAssertGreaterThan(result.samples.map(abs).max() ?? 0, 0.01)
        // cleanup() clears the flag; a reload warms again.
        await manager.cleanup()
        warmed = await store.isPrewarmed
        XCTAssertFalse(warmed)
        try await manager.initialize(prewarm: .stages)
        warmed = await store.isPrewarmed
        XCTAssertTrue(warmed)
        let rewarmed = try await store.prewarm()
        XCTAssertTrue(rewarmed.isEmpty)
    }

    /// The store's own prewarm runs once per load and reports the stages it ran; it says
    /// nothing before the store loads.
    func testPrewarmIsIdempotentUntilCleanup() async throws {
        try XCTSkipUnless(Self.enabled, "Explicitly enable the bounded real-model integration check")
        let store = KokoroAneModelStore(directory: Self.cacheRoot, computeUnits: Self.routing, version: .v3)
        var warmed = await store.isPrewarmed
        XCTAssertFalse(warmed)
        do {
            _ = try await store.prewarm()
            XCTFail("prewarm succeeded without a loaded store")
        } catch let error as KokoroAneError {
            guard case .modelNotLoaded = error else { return XCTFail("\(error)") }
        }
        try await store.loadIfNeeded()
        let first = try await store.prewarm()
        XCTAssertFalse(first.isEmpty)
        warmed = await store.isPrewarmed
        XCTAssertTrue(warmed)
        let second = try await store.prewarm()
        XCTAssertTrue(second.isEmpty)
        await store.cleanup()
        warmed = await store.isPrewarmed
        XCTAssertFalse(warmed)
    }

    func testBaseAlbertLoadsOnTheFirstLongInputOrInTheBackground() async throws {
        try XCTSkipUnless(Self.enabled, "Explicitly enable the bounded real-model integration check")
        let store = KokoroAneModelStore(directory: Self.cacheRoot, computeUnits: Self.routing, version: .v3)
        let manager = KokoroAneManager(directory: Self.cacheRoot, modelStore: store)
        try await manager.initialize()
        var loaded = await store.isBaseAlbertLoaded
        XCTAssertFalse(loaded, "initialize() no longer loads the base Albert")
        // Text whose sentences all fit the static buckets never needs it.
        _ = try await manager.synthesizeDetailed(text: KokoroAneV3StreamTests.paragraph)
        loaded = await store.isBaseAlbertLoaded
        XCTAssertFalse(loaded)
        // Phoneme input above every static bucket loads it on demand, once, even when two requests race.
        async let first = manager.synthesizeFromPhonemesDetailed(Self.longPhonemes)
        async let second = manager.synthesizeFromPhonemesDetailed(Self.longPhonemes)
        let (a, b) = try await (first, second)
        XCTAssertGreaterThan(a.encoderTokens, 128)
        XCTAssertEqual(a.samples.count, a.acousticFrames * 600)
        XCTAssertEqual(a.inputIds, b.inputIds)
        loaded = await store.isBaseAlbertLoaded
        XCTAssertTrue(loaded)
        // cleanup() drops it with the rest; the background option brings it back and installs
        // it without a request (or an ensureBaseAlbert call) asking for it.
        await manager.cleanup()
        loaded = await store.isBaseAlbertLoaded
        XCTAssertFalse(loaded)
        try await manager.initialize(prewarm: .baseAlbert)
        let deadline = Date().addingTimeInterval(30)
        while await !store.isBaseAlbertLoaded, Date() < deadline {
            try await Task.sleep(nanoseconds: 20_000_000)
        }
        loaded = await store.isBaseAlbertLoaded
        XCTAssertTrue(loaded, "the background load must install the base Albert on completion")
        let again = try await manager.synthesizeFromPhonemesDetailed(Self.longPhonemes)
        XCTAssertEqual(again.inputIds, a.inputIds)

        // A waiter whose own task is alive when cleanup() cancels the load gets the store's
        // "not loaded" error, not a CancellationError that would read as its own cancellation.
        await manager.cleanup()
        try await store.loadIfNeeded()
        await store.startLoadingBaseAlbert()
        let waiter = Task { try await store.ensureBaseAlbert() }
        await Task.yield()
        await store.cleanup()
        do {
            try await waiter.value
            XCTFail("ensureBaseAlbert succeeded across cleanup()")
        } catch let error as KokoroAneError {
            guard case .modelNotLoaded = error else { return XCTFail("\(error)") }
        } catch {
            XCTFail("expected KokoroAneError.modelNotLoaded, got \(error)")
        }
        XCTAssertFalse(waiter.isCancelled)
    }

    /// A failed deferred load is retried after re-verifying the assets: with the
    /// compiled bundle and its source both gone, the source is fetched (network)
    /// and compiled again. Runs on a scratch copy of the cached models.
    func testBaseAlbertLoadRecoversWhenItsBundleAndSourceAreGone() async throws {
        try XCTSkipUnless(Self.enabled, "Explicitly enable the bounded real-model integration check")
        let cached = try KokoroAneV3Assets.cacheDirectory(variant: .english, directory: Self.cacheRoot)
        try XCTSkipUnless(
            KokoroAneV3Assets.isCompiledBundle(at: cached.appendingPathComponent("base/KokoroPostAlbert.mlmodelc")),
            "needs the cached English v3 models")
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(
            "kokoro-v3-recovery-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let root = try KokoroAneV3Assets.cacheDirectory(variant: .english, directory: scratch)
        let files = FileManager.default
        try files.createDirectory(at: root.appendingPathComponent("base"), withIntermediateDirectories: true)
        // Copies, not links: `contentsOfDirectory(at:)` does not open a linked directory.
        for name in ["fast", "decoder", "voices", "manifest.json", "base-index-v3.json", "vocab.json", "af_heart.bin"]
        where files.fileExists(atPath: cached.appendingPathComponent(name).path) {
            try files.copyItem(at: cached.appendingPathComponent(name), to: root.appendingPathComponent(name))
        }
        let base = cached.appendingPathComponent("base")
        for bundle in try files.contentsOfDirectory(at: base, includingPropertiesForKeys: nil)
        where bundle.pathExtension == "mlmodelc" && bundle.lastPathComponent != "KokoroAlbert.mlmodelc" {
            try files.copyItem(at: bundle, to: root.appendingPathComponent("base/\(bundle.lastPathComponent)"))
        }

        let store = KokoroAneModelStore(directory: scratch, computeUnits: Self.routing, version: .v3)
        // Loads everything but the base Albert; its source is fetched because no compiled bundle exists.
        try await store.loadIfNeeded()
        let source = root.appendingPathComponent("base/KokoroAlbert.mlpackage")
        XCTAssertTrue(files.fileExists(atPath: source.path))
        var loaded = await store.isBaseAlbertLoaded
        XCTAssertFalse(loaded)
        // Now neither the source nor a compiled bundle exists: the first open fails, the
        // store re-verifies the assets (fetching the source) and compiles it.
        try files.removeItem(at: source)
        try await store.ensureBaseAlbert()
        loaded = await store.isBaseAlbertLoaded
        XCTAssertTrue(loaded)
        XCTAssertTrue(
            KokoroAneV3Assets.isCompiledBundle(at: root.appendingPathComponent("base/KokoroAlbert.mlmodelc")))
        let vocab = try await store.vocabulary()
        let pack = try await store.voicePack(KokoroAneVariant.english.defaultVoice)
        let ids = try vocab.encode(Self.longPhonemes)
        let (styleS, styleTimbre) = pack.slice(for: KokoroAneVocab.phonemeLength(Self.longPhonemes))
        let result = try await store.synthesizeV3(inputIds: ids, styleS: styleS, styleTimbre: styleTimbre, speed: 1)
        XCTAssertEqual(result.samples.count, result.acousticFrames * 600)
    }
}
#endif
