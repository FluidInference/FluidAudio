#if TTS
import CoreML
import Foundation
import XCTest

@testable import FluidAudio

/// The static Albert buckets of the ANE-v3 runtime: a request takes the smallest bucket that holds
/// it, and only a request above the largest one runs the flexible base Albert. With a
/// `KokoroAlbert_128` bundle beside the pinned 32/64 ones, 65-128-token sentences stay on the ANE.
/// The real-model check needs that bundle in the v3 cache's `fast/` folder and
/// `FLUIDAUDIO_RUN_KOKORO_V3=1` (routing and cache knobs as in `KokoroAneV3Tests`).
final class KokoroAneV3AlbertBucketTests: XCTestCase {

    // MARK: - Bucket choice (no models)

    func testSmallestBucketThatFitsServesTheRequest() {
        let buckets = [32, 64, 128]
        XCTAssertEqual(KokoroAneV3Pipeline.albertBucket(fitting: 2, in: buckets), 32)
        XCTAssertEqual(KokoroAneV3Pipeline.albertBucket(fitting: 32, in: buckets), 32)
        XCTAssertEqual(KokoroAneV3Pipeline.albertBucket(fitting: 33, in: buckets), 64)
        XCTAssertEqual(KokoroAneV3Pipeline.albertBucket(fitting: 64, in: buckets), 64)
        XCTAssertEqual(KokoroAneV3Pipeline.albertBucket(fitting: 65, in: buckets), 128)
        XCTAssertEqual(KokoroAneV3Pipeline.albertBucket(fitting: 80, in: buckets), 128)
        XCTAssertEqual(KokoroAneV3Pipeline.albertBucket(fitting: 128, in: buckets), 128)
        XCTAssertNil(KokoroAneV3Pipeline.albertBucket(fitting: 129, in: buckets))
        // The pinned assets alone send 65 tokens and up to the base Albert.
        XCTAssertNil(KokoroAneV3Pipeline.albertBucket(fitting: 65, in: [32, 64]))
        XCTAssertNil(KokoroAneV3Pipeline.albertBucket(fitting: 2, in: []))
    }

    func testPrewarmWarmsTheThirdBucketAtTheLastDecoderBucket() {
        let shapes = KokoroAneV3Pipeline.prewarmShapes(
            albertBuckets: [32, 64, 128], decoderBuckets: [120, 200], postAlbert: .cpuOnly)
        XCTAssertEqual(shapes.map(\.tokens), [32, 64, 128])
        XCTAssertEqual(shapes.map(\.frames), [120, 200, 200])
    }

    // MARK: - Real models

    /// An 80-token sentence runs `Albert_128` (a few milliseconds, no base Albert load) and renders
    /// the same durations and audio as the base Albert does for the same tokens.
    func testSentenceAbove64TokensStaysOnTheStaticBucket() async throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_KOKORO_V3"] == "1",
            "Explicitly enable the bounded real-model integration check")
        let directory = ProcessInfo.processInfo.environment["KOKORO_V3_TEST_CACHE"].map { URL(fileURLWithPath: $0) }
        let root = try KokoroAneV3Assets.cacheDirectory(variant: .english, directory: directory)
        let fast = root.appendingPathComponent("fast")
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: fast.appendingPathComponent("KokoroAlbert_128.mlmodelc").path),
            "KokoroAlbert_128 is not in the v3 cache")
        let routing = Self.routing
        let store = KokoroAneModelStore(directory: directory, computeUnits: routing, variant: .english, version: .v3)
        let manager = KokoroAneManager(
            variant: .english, directory: directory, computeUnits: routing, modelStore: store, version: .v3)
        try await manager.initialize(prewarm: .stages)
        let text = "The river was quiet that morning, and nobody spoke until the boats came in."
        let result = try await manager.synthesizeDetailed(text: text)
        XCTAssertTrue((65...128).contains(result.inputIds.count), "\(result.inputIds.count) tokens")
        XCTAssertEqual(result.encoderTokens, result.inputIds.count, "one pass")
        XCTAssertLessThan(result.timings.albert, 10, "static bucket, not the ~30 ms base Albert")
        let loaded = await store.isBaseAlbertLoaded
        XCTAssertFalse(loaded, "the request never asked for the base Albert")

        // The same tokens through the base Albert: a pipeline whose fast folder holds only the
        // pinned 32/64 buckets, on the same routing and generator packages.
        let pinned = FileManager.default.temporaryDirectory.appendingPathComponent("kokoro-v3-pinned-fast-\(UUID())")
        try FileManager.default.createDirectory(at: pinned, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: pinned) }
        for name in ["KokoroAlbert_32.mlmodelc", "KokoroAlbert_64.mlmodelc", "native-source.json"] {
            try FileManager.default.createSymbolicLink(
                at: pinned.appendingPathComponent(name), withDestinationURL: fast.appendingPathComponent(name))
        }
        let base = root.appendingPathComponent("base")
        let foldDirectory = KokoroAneV3FoldedGenerator.directory(v3Root: root, variant: .english)
        let reference = try KokoroAneV3Pipeline(
            baseDirectory: base, fastDirectory: pinned, decoderDirectory: root.appendingPathComponent("decoder"),
            foldDirectory: foldDirectory, computeUnits: routing)
        XCTAssertEqual(reference.maxStaticTokens, 64)
        XCTAssertTrue(reference.needsBaseAlbert(tokenCount: result.inputIds.count))
        reference.installBaseAlbert(try KokoroAneV3Pipeline.openBaseAlbert(baseDirectory: base, computeUnits: routing))
        let pack = try await store.voicePack(KokoroAneVariant.english.defaultVoice)
        let (styleS, styleTimbre) = pack.slice(for: KokoroAneVocab.phonemeLength(result.phonemes))
        let rendered = try await reference.synthesize(inputIds: result.inputIds, style: styleTimbre + styleS)
        XCTAssertNotNil(rendered.stageMilliseconds["Albert"], "the base Albert ran")
        XCTAssertEqual(rendered.durationFrames, result.predictedDurations)
        XCTAssertEqual(rendered.samples.count, result.samples.count)
        // The two Albert graphs differ by fp16 noise (relative RMSE 0.009), so the harmonics drift
        // in phase over the sentence and the raw waveform correlation falls (0.64 on an M5 Pro with
        // a per-25 ms RMS envelope correlation of 0.9998); compare what the ear and the alignment
        // see: the frame-rate energy envelope and the level.
        XCTAssertGreaterThan(Self.correlation(Self.envelope(rendered.samples), Self.envelope(result.samples)), 0.99)
        XCTAssertEqual(Self.decibels(rendered.samples), Self.decibels(result.samples), accuracy: 0.1)
        await manager.cleanup()
    }

    /// RMS per 600-sample acoustic frame (25 ms at 24 kHz).
    private static func envelope(_ samples: [Float], hop: Int = 600) -> [Float] {
        stride(from: 0, to: samples.count - hop + 1, by: hop).map { start in
            var sum = 0.0
            for index in start..<(start + hop) { sum += Double(samples[index]) * Double(samples[index]) }
            return Float((sum / Double(hop)).squareRoot())
        }
    }

    private static func decibels(_ samples: [Float]) -> Double {
        20 * log10((samples.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(max(samples.count, 1))).squareRoot())
    }

    private static var routing: KokoroAneComputeUnits {
        switch ProcessInfo.processInfo.environment["KOKORO_V3_TEST_UNITS"] {
        case "aneTailGpu": return .aneTailGpu
        case "aneTailCpu": return .aneTailCpu
        default: return .default
        }
    }

    private static func correlation(_ a: [Float], _ b: [Float]) -> Double {
        let count = min(a.count, b.count)
        guard count > 1 else { return 0 }
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        for index in 0..<count {
            dot += Double(a[index]) * Double(b[index])
            normA += Double(a[index]) * Double(a[index])
            normB += Double(b[index]) * Double(b[index])
        }
        return dot / max((normA * normB).squareRoot(), 1e-12)
    }
}
#endif
