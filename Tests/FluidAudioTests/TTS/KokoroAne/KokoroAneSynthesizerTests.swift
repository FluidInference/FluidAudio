import CoreML
import Foundation
import XCTest

@testable import FluidAudio

/// Stage bundle names must match the download set, including the renamed v2 bundles.
final class KokoroAneStageBundleNameTests: XCTestCase {

    func testStageBundlesMatchRequiredDownloadSet() {
        let bundles = Set(KokoroAneStage.allCases.map(\.bundleName))
        XCTAssertEqual(bundles, ModelNames.KokoroAne.requiredCoreMLModels)
    }

    func testProsodyUsesFp32ComputeBundle() {
        // v1 fp16 Prosody corrupts F0/N at the utterance onset for many T_a >= 400 (#947).
        XCTAssertEqual(KokoroAneStage.prosody.bundleName, "KokoroProsody_v2.mlmodelc")
        XCTAssertEqual(ModelNames.KokoroAne.prosody, "KokoroProsody_v2.mlmodelc")
    }

    func testVocoderPrecisionFollowsTheRouteAndTheFrameCount() {
        // `.automatic` (the default) decides per pass wherever the flexible fp16 graph would run on the
        // Core ML CPU path, which corrupts long openings on SME CPUs (#1135): `.cpuOnly`, and
        // `.cpuAndNeuralEngine`, where Core ML never places it on the ANE. There a pass of
        // `float32Frames` acoustic frames or more runs the fp32 v2 Vocoder and a shorter one the fp16
        // Vocoder. A GPU route keeps fp16 at every length. An explicit precision wins on every route and
        // length. Other stages are unaffected.
        XCTAssertEqual(KokoroAneStage.vocoder.bundleName, "KokoroVocoder.mlmodelc")
        XCTAssertTrue(ModelNames.KokoroAne.requiredCoreMLModels.contains("KokoroVocoder.mlmodelc"))
        XCTAssertFalse(ModelNames.KokoroAne.requiredCoreMLModels.contains(ModelNames.KokoroAne.vocoderFloat32))
        let fp16 = "KokoroVocoder.mlmodelc"
        let fp32 = "KokoroVocoder_v2.mlmodelc"
        // 640 sits just below the measured intermittent band: clean up to ~620 frames, intermittent
        // 680-770, consistently corrupt from ~780 (the 322-phoneme Harvard paragraph is 836).
        let threshold = KokoroAneVocoderPrecision.float32Frames
        XCTAssertEqual(threshold, 640)
        XCTAssertGreaterThan(threshold, 620)
        XCTAssertLessThan(threshold, 680)
        let reply = 134
        let storm = 443
        let harvard = 836
        let cpuPath: [MLComputeUnits] = [.cpuOnly, .cpuAndNeuralEngine]
        let gpuPath: [MLComputeUnits] = [.cpuAndGPU, .all]
        var expected: [(KokoroAneVocoderPrecision, MLComputeUnits, Int, String)] = []
        for units in cpuPath {
            expected += [
                (.automatic, units, reply, fp16), (.automatic, units, storm, fp16),
                (.automatic, units, 620, fp16), (.automatic, units, threshold - 1, fp16),
                (.automatic, units, threshold, fp32), (.automatic, units, 680, fp32),
                (.automatic, units, 780, fp32), (.automatic, units, harvard, fp32),
            ]
        }
        for units in gpuPath {
            expected += [
                (.automatic, units, reply, fp16), (.automatic, units, threshold, fp16),
                (.automatic, units, harvard, fp16),
            ]
        }
        for units in cpuPath + gpuPath {
            expected += [
                (.float16, units, reply, fp16), (.float16, units, harvard, fp16),
                (.float32, units, reply, fp32), (.float32, units, harvard, fp32),
            ]
        }
        for (precision, units, frames, bundle) in expected {
            let resolved = precision.resolved(vocoderUnits: units, acousticFrames: frames)
            XCTAssertEqual(resolved, bundle == fp32 ? .float32 : .float16, "\(precision) on \(units) at \(frames)")
            XCTAssertNotEqual(resolved, .automatic)
            XCTAssertEqual(resolved.bundleName, bundle, "\(precision) on \(units) at \(frames)")
        }
        // What loads with the chain: the fp16 bundle unless fp32 is forced. The v3 base chain loads the
        // same bundles, without the extension. `.automatic` adds the fp32 bundle on demand on the CPU path
        // only, where the store also fetches it; `.float32` fetches it everywhere; `.float16` never.
        for precision in KokoroAneVocoderPrecision.allCases {
            let preloaded = precision == .float32 ? fp32 : fp16
            XCTAssertEqual(precision.preloaded, precision == .float32 ? .float32 : .float16)
            XCTAssertEqual(precision.bundleName, preloaded)
            XCTAssertEqual(KokoroAneModelStore.bundleName(for: .vocoder, vocoderPrecision: precision), preloaded)
            XCTAssertEqual(
                KokoroAneV3Pipeline.baseModelName(.vocoder, vocoderPrecision: precision),
                String(preloaded.dropLast(".mlmodelc".count)))
            for stage in KokoroAneStage.allCases where stage != .vocoder {
                XCTAssertEqual(
                    KokoroAneModelStore.bundleName(for: stage, vocoderPrecision: precision), stage.bundleName)
            }
            for units in cpuPath {
                XCTAssertEqual(precision.loadsFloat32OnDemand(vocoderUnits: units), precision == .automatic)
                XCTAssertEqual(precision.mayRunFloat32(vocoderUnits: units), precision != .float16)
            }
            for units in gpuPath {
                XCTAssertFalse(precision.loadsFloat32OnDemand(vocoderUnits: units))
                XCTAssertEqual(precision.mayRunFloat32(vocoderUnits: units), precision == .float32)
            }
        }
        // Every shipped routing but the all-GPU one puts the default Vocoder on the CPU path.
        for units in [
            KokoroAneComputeUnits.default, .aneTailCpu, .aneTailGpu, .cpuOnly, .allAne, KokoroAneComputeUnits(),
        ] {
            XCTAssertTrue(KokoroAneVocoderPrecision.runsOnCpuPath(units.vocoder))
            XCTAssertEqual(
                KokoroAneVocoderPrecision.automatic.resolved(vocoderUnits: units.vocoder, acousticFrames: harvard),
                .float32)
            XCTAssertEqual(
                KokoroAneVocoderPrecision.automatic.resolved(vocoderUnits: units.vocoder, acousticFrames: storm),
                .float16)
        }
        XCTAssertFalse(KokoroAneVocoderPrecision.runsOnCpuPath(KokoroAneComputeUnits.cpuAndGpu.vocoder))
        XCTAssertEqual(
            KokoroAneVocoderPrecision.automatic.resolved(
                vocoderUnits: KokoroAneComputeUnits.cpuAndGpu.vocoder, acousticFrames: harvard),
            .float16)
        XCTAssertEqual(KokoroAneV3Pipeline.baseModelName(.noise, vocoderPrecision: .automatic), "KokoroNoise_v2")
        // The load log names both bundles, the threshold and the reason on the CPU path.
        let log = KokoroAneVocoderPrecision.automatic.loadDescription(vocoderUnits: .cpuAndNeuralEngine)
        for needle in ["float16", "float32", fp16, fp32, "\(threshold)", "#1135", "cpuAndNeuralEngine"] {
            XCTAssertTrue(log.contains(needle), "\(needle) missing from: \(log)")
        }
        let gpuLog = KokoroAneVocoderPrecision.automatic.loadDescription(vocoderUnits: .cpuAndGPU)
        XCTAssertTrue(gpuLog.contains("float16") && gpuLog.contains("GPU") && !gpuLog.contains(fp32), gpuLog)
        XCTAssertTrue(
            KokoroAneVocoderPrecision.float16.loadDescription(vocoderUnits: .cpuOnly).contains(
                "requested by the caller"))
        XCTAssertTrue(KokoroAneVocoderPrecision.float32.loadDescription(vocoderUnits: .all).contains(fp32))
    }
}

/// Joining per-chunk results for long text input (#712, #940).
final class KokoroAneResultConcatenationTests: XCTestCase {

    private func part(
        samples: [Float], ids: [Int32], durations: [Int32], albertMs: Double
    )
        -> KokoroAneSynthesisResult
    {
        var timings = KokoroAneStageTimings()
        timings.albert = albertMs
        return KokoroAneSynthesisResult(
            samples: samples, sampleRate: 24_000, encoderTokens: ids.count,
            acousticFrames: Int(durations.reduce(0, +)), timings: timings,
            inputIds: ids, predictedDurations: durations, normalizedText: "chunk", phonemes: "x")
    }

    func testConcatenatesInOrderAndSumsCounts() {
        let a = part(samples: [0.1, 0.2], ids: [0, 5, 0], durations: [1, 2, 1], albertMs: 3)
        let b = part(samples: [0.3], ids: [0, 7, 8, 0], durations: [1, 1, 1, 1], albertMs: 4)
        let joined = KokoroAneSynthesisResult.concatenating([a, b])

        XCTAssertEqual(joined.samples, [0.1, 0.2, 0.3])
        XCTAssertEqual(joined.sampleRate, 24_000)
        XCTAssertEqual(joined.inputIds, [0, 5, 0, 0, 7, 8, 0])
        XCTAssertEqual(joined.predictedDurations, [1, 2, 1, 1, 1, 1, 1])
        XCTAssertEqual(joined.inputIds.count, joined.predictedDurations.count)
        XCTAssertEqual(joined.encoderTokens, 7)
        XCTAssertEqual(joined.acousticFrames, 8)
        XCTAssertEqual(joined.timings.albert, 7)
        XCTAssertNil(joined.normalizedText)
        XCTAssertEqual(joined.phonemes, "")
    }
}

/// Lightweight tests for the pure duration-rounding helper (no models needed).
final class KokoroAnePredictedDurationTests: XCTestCase {

    func testRoundsAndClampsToMinimumOne() throws {
        let out = try KokoroAneSynthesizer.predictedDurations(
            from: [0.2, 0.5, 1.4, 2.5, 7.9, -3.0])
        // .rounded() is half-away-from-zero: 2.5 → 3.
        XCTAssertEqual(out, [1, 1, 1, 3, 8, 1])
    }

    func testNaNThrowsInsteadOfTrapping() {
        // iOS 27 betas mis-execute the dynamic-shape PostAlbert stage and
        // return NaN durations (#738); Int32(NaN) would crash the host app.
        XCTAssertThrowsError(
            try KokoroAneSynthesizer.predictedDurations(from: [1.0, .nan, 2.0])
        ) { error in
            guard case KokoroAneError.nonFiniteModelOutput(let stage, let output) = error else {
                return XCTFail("Expected nonFiniteModelOutput, got \(error)")
            }
            XCTAssertEqual(stage, KokoroAneStage.postAlbert.rawValue)
            XCTAssertEqual(output, "duration")
        }
    }

    func testInfinityThrows() {
        XCTAssertThrowsError(
            try KokoroAneSynthesizer.predictedDurations(from: [.infinity]))
        XCTAssertThrowsError(
            try KokoroAneSynthesizer.predictedDurations(from: [-.infinity]))
    }

    func testHugeFiniteValueClampsWithoutTrapping() throws {
        // Garbage runtimes can also return huge finite values; Int32(1e30)
        // would trap. Clamped to the frame cap, the downstream T_a check
        // then throws acousticFramesExceedCap.
        let out = try KokoroAneSynthesizer.predictedDurations(from: [1e30, 3.0])
        XCTAssertEqual(out[0], Int32(KokoroAneConstants.maxAcousticFrames))
        XCTAssertEqual(out[1], 3)
    }

    func testEmptyInput() throws {
        XCTAssertEqual(try KokoroAneSynthesizer.predictedDurations(from: []), [])
    }

    func testSynthesisResultTimingMetadataDefaultsForSourceCompatibility() {
        let result = KokoroAneSynthesisResult(
            samples: [0],
            sampleRate: KokoroAneConstants.sampleRate,
            encoderTokens: 1,
            acousticFrames: 1,
            timings: KokoroAneStageTimings()
        )

        XCTAssertTrue(result.inputIds.isEmpty)
        XCTAssertTrue(result.predictedDurations.isEmpty)
        XCTAssertNil(result.normalizedText)
        XCTAssertEqual(result.phonemes, "")
    }
}

/// Heavy E2E tests gated by env var (require all 7 mlmodelc + voice + vocab
/// in cache). Skipped on CI by default.
final class KokoroAneSynthesizerTests: XCTestCase {

    private var shouldRunHeavy: Bool {
        ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_KOKOROANE_E2E"] == "1"
    }

    func testPublishedBundlesContainFlexibleShapeInformation() async throws {
        try XCTSkipUnless(
            shouldRunHeavy,
            "Set FLUIDAUDIO_RUN_KOKOROANE_E2E=1 to validate the real Kokoro-ANE models."
        )

        let repoDirectory = try await KokoroAneResourceDownloader.ensureModels()
        let incompatible = KokoroAneModelCompatibility.existingBundlesRequiringMigration(
            in: repoDirectory,
            modelNames: ModelNames.KokoroAne.requiredCoreMLModels)

        XCTAssertEqual(
            incompatible,
            [],
            "Published Kokoro ANE bundles must expose FlexibleShapeInformation to OS 27")
    }

    func testSynthesizeShortPhrase() async throws {
        try XCTSkipUnless(
            shouldRunHeavy,
            "Set FLUIDAUDIO_RUN_KOKOROANE_E2E=1 to run end-to-end Kokoro-ANE synth tests."
        )

        let manager = KokoroAneManager()
        try await manager.initialize()
        let isReady = await manager.isAvailable()
        XCTAssertTrue(isReady, "Manager did not become available after initialize()")

        let result = try await manager.synthesizeDetailed(
            text: "Hello world", voice: nil, speed: 1.0)

        // Frontend provenance (issue #943): plain prose is left unchanged by
        // normalization; `inputIds` is `phonemes` minus out-of-vocab scalars
        // plus BOS/EOS, so it can never be longer than phonemes + 2.
        XCTAssertEqual(result.normalizedText, "Hello world")
        XCTAssertFalse(result.phonemes.isEmpty)
        XCTAssertLessThanOrEqual(result.inputIds.count, result.phonemes.count + 2)

        XCTAssertEqual(result.sampleRate, KokoroAneConstants.sampleRate)
        XCTAssertGreaterThan(result.samples.count, 0)
        // 24 kHz × ~0.5 s minimum for "Hello world" — generous lower bound.
        XCTAssertGreaterThan(result.samples.count, 24_000 / 2)
        XCTAssertGreaterThan(result.encoderTokens, 0)
        XCTAssertGreaterThan(result.acousticFrames, 0)
        XCTAssertLessThanOrEqual(
            result.acousticFrames, KokoroAneConstants.maxAcousticFrames)

        // Duration metadata should describe exactly the token sequence and
        // acoustic-frame count that were used by the alignment stage.
        XCTAssertEqual(result.inputIds.count, result.encoderTokens)
        XCTAssertEqual(result.predictedDurations.count, result.inputIds.count)
        XCTAssertEqual(
            result.predictedDurations.reduce(0) { $0 + Int($1) },
            result.acousticFrames)
        XCTAssertTrue(result.predictedDurations.allSatisfy { $0 >= 1 })

        // Per-stage timings should all be > 0.
        XCTAssertGreaterThan(result.timings.totalMs, 0)
        XCTAssertGreaterThan(result.timings.albert, 0)
        XCTAssertGreaterThan(result.timings.tail, 0)

        // Audio should not be all-zeros.
        let peak = result.samples.lazy.map { abs($0) }.max() ?? 0
        XCTAssertGreaterThan(peak, 0.001, "Synth produced silence")
    }

    /// #1201: these sentences come to 48 tokens, where the `KokoroAlignment` graph traps in
    /// BNNS under `.cpuAndNeuralEngine` (#1172). The legacy chain now copies Alignment natively.
    func testSynthesizesSentencesOfFortyEightTokens() async throws {
        try XCTSkipUnless(
            shouldRunHeavy,
            "Set FLUIDAUDIO_RUN_KOKOROANE_E2E=1 to run end-to-end Kokoro-ANE synth tests."
        )

        let manager = KokoroAneManager()
        for text in [
            "Your next meeting is the design review at four.", "Lunch with Sam moves to three, so plan ahead.",
        ] {
            let result = try await manager.synthesizeDetailed(text: text)
            XCTAssertEqual(result.encoderTokens, 48, text)
            XCTAssertFalse(result.samples.isEmpty, text)
        }
    }

    func testSynthesizeProducesWavData() async throws {
        try XCTSkipUnless(
            shouldRunHeavy,
            "Set FLUIDAUDIO_RUN_KOKOROANE_E2E=1 to run end-to-end Kokoro-ANE synth tests."
        )

        let manager = KokoroAneManager()
        try await manager.initialize()
        let wav = try await manager.synthesize(text: "Quick test")

        // RIFF header check.
        XCTAssertGreaterThan(wav.count, 44)
        let prefix = String(data: wav.prefix(4), encoding: .ascii)
        XCTAssertEqual(prefix, "RIFF")
        let waveTag = String(data: wav.subdata(in: 8..<12), encoding: .ascii)
        XCTAssertEqual(waveTag, "WAVE")
    }

    func testSynthesizeFromPhonemesBypassesG2P() async throws {
        try XCTSkipUnless(
            shouldRunHeavy,
            "Set FLUIDAUDIO_RUN_KOKOROANE_E2E=1 to run end-to-end Kokoro-ANE synth tests."
        )

        let manager = KokoroAneManager()
        try await manager.initialize()
        // Direct IPA — skips G2P. Not all chars need to be in vocab; missing
        // ones are dropped silently.
        let wav = try await manager.synthesizeFromPhonemes("həloʊ wɹld")
        XCTAssertGreaterThan(wav.count, 44)

        let detailed = try await manager.synthesizeFromPhonemesDetailed("həloʊ wɹld")
        XCTAssertNil(detailed.normalizedText, "bypass path has no text to normalize")
        XCTAssertEqual(detailed.phonemes, "həloʊ wɹld")
    }

    func testSynthesizeWithoutInitializeAttemptsLoadAndProceeds() async throws {
        try XCTSkipUnless(
            shouldRunHeavy,
            "Set FLUIDAUDIO_RUN_KOKOROANE_E2E=1 to run end-to-end Kokoro-ANE synth tests."
        )

        // The manager calls store.loadIfNeeded() inside synthesize; an
        // uninitialized manager should still produce audio (slower first call).
        let manager = KokoroAneManager()
        let wav = try await manager.synthesize(text: "On demand load")
        XCTAssertGreaterThan(wav.count, 44)
    }
}
