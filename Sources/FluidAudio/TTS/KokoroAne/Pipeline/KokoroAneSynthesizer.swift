#if TTS
@preconcurrency import CoreML
import Foundation

/// Orchestrates the 7-stage CoreML chain produced by laishere/kokoro-coreml.
///
/// All inputs / outputs follow `convert-coreml.py:run_chain()`. fp16 ↔ fp32
/// conversions are applied at the boundaries identified in
/// `mobius/.../docs/architecture.md`:
///   * Prosody → Noise   : fp16 → fp32
///   * Noise → Vocoder   : fp32 → fp16
///   * Vocoder → Tail    : fp16 → fp32 (and `anchor` is discarded)
public struct KokoroAneSynthesizer {

    /// One-shot synthesis from already-tokenised input ids + style slices.
    /// Used by `KokoroAneManager.synthesize(...)` after vocab + voice-pack
    /// resolution.
    public static func synthesize(
        inputIds: [Int32],
        styleS: [Float],
        styleTimbre: [Float],
        speed: Float = KokoroAneConstants.defaultSpeed,
        store: KokoroAneModelStore
    ) async throws -> KokoroAneSynthesisResult {
        try await synthesize(
            inputIds: inputIds, styleS: styleS, styleTimbre: styleTimbre, speed: speed, pauses: [], store: store)
    }

    /// ``synthesize(inputIds:styleS:styleTimbre:speed:store:)`` with the
    /// punctuation pauses of ``KokoroAnePauses``.
    static func synthesize(
        inputIds: [Int32],
        styleS: [Float],
        styleTimbre: [Float],
        speed: Float,
        pauses: [KokoroAnePauses.Span],
        store: KokoroAneModelStore
    ) async throws -> KokoroAneSynthesisResult {
        guard styleS.count == 128 else {
            throw KokoroAneError.invalidVoicePack("style_s must be length 128, got \(styleS.count)")
        }
        guard styleTimbre.count == 128 else {
            throw KokoroAneError.invalidVoicePack(
                "style_timbre must be length 128, got \(styleTimbre.count)")
        }

        try Task.checkCancellation()
        let tEnc = inputIds.count
        var timings = KokoroAneStageTimings()

        // Build base tensors used by multiple stages.
        let inputIdsArr = try KokoroAneArrays.int32Array(shape: [1, tEnc], from: inputIds)
        let attnMaskArr = try KokoroAneArrays.attentionMask(length: tEnc)
        let styleSArr = try KokoroAneArrays.float16Array(shape: [1, 128], from: styleS)
        let styleTimbreF32 = try KokoroAneArrays.float32Array(
            shape: [1, 128], from: styleTimbre)
        let styleTimbreF16 = try KokoroAneArrays.float16Array(
            shape: [1, 128], from: styleTimbre)
        let speedArr = try KokoroAneArrays.float16Array(shape: [1], from: [speed])

        // ── 1: Albert ────────────────────────────────────────────────
        let albertModel = try await store.model(for: .albert)
        let albertOut = try await predict(
            stage: .albert, model: albertModel,
            inputs: ["input_ids": inputIdsArr, "attention_mask": attnMaskArr],
            timing: &timings.albert
        )
        let bertDur = try rebuild16(albertOut, key: "bert_dur", stage: .albert)

        // ── 2: PostAlbert ────────────────────────────────────────────
        try Task.checkCancellation()
        let postModel = try await store.model(for: .postAlbert)
        let postOut = try await predict(
            stage: .postAlbert, model: postModel,
            inputs: [
                "bert_dur": bertDur,
                "input_ids": inputIdsArr,
                "style_s": styleSArr,
                "speed": speedArr,
                "attention_mask": attnMaskArr,
            ],
            timing: &timings.postAlbert
        )

        // duration → pred_dur (int32, rounded, clamped ≥ 1)
        let duration = try outputArray(postOut, key: "duration", stage: .postAlbert)
        let durFloats = KokoroAneArrays.readFloats(duration)
        var predDur = try predictedDurations(from: durFloats)
        let silentFrames = KokoroAnePauses.apply(pauses, to: &predDur)
        let tA = predDur.reduce(0) { $0 + Int($1) }
        if tA > KokoroAneConstants.maxAcousticFrames {
            throw KokoroAneError.acousticFramesExceedCap(
                have: tA, cap: KokoroAneConstants.maxAcousticFrames)
        }

        let dArr = try rebuild16(postOut, key: "d", stage: .postAlbert)
        let tEnArr = try rebuild16(postOut, key: "t_en", stage: .postAlbert)

        // ── 3: Alignment ─────────────────────────────────────────────
        // Copied natively, like v3 (#1198): the `KokoroAlignment` graph traps in BNNS
        // under `.cpuAndNeuralEngine` whenever a chunk has exactly 48 tokens (#1172,
        // #1201). The copy gives the graph's output bit for bit.
        try Task.checkCancellation()
        let clock = ContinuousClock()
        let alignStart = clock.now
        let (enArr, asrArr) = try KokoroAneV3Alignment.expand(d: dArr, tEn: tEnArr, durations: predDur)
        timings.alignment = milliseconds(alignStart.duration(to: clock.now))

        // ── 4: Prosody ───────────────────────────────────────────────
        try Task.checkCancellation()
        let prosodyModel = try await store.model(for: .prosody)
        let prosOut = try await predict(
            stage: .prosody, model: prosodyModel,
            inputs: ["en": enArr, "style_s": styleSArr],
            timing: &timings.prosody
        )
        // Fetch F0 / N once; reused fp32 by Noise and fp16 by Vocoder.
        var f0Raw = try outputArray(prosOut, key: "F0", stage: .prosody)
        let f0Shape = f0Raw.shape.map(\.intValue)
        var nRaw = try outputArray(prosOut, key: "N", stage: .prosody)
        let nShape = nRaw.shape.map(\.intValue)
        if !silentFrames.isEmpty {
            var f0 = KokoroAneArrays.readFloats(f0Raw)
            var n = KokoroAneArrays.readFloats(nRaw)
            try KokoroAnePauses.silence(f0: &f0, n: &n, frames: silentFrames, durations: predDur)
            f0Raw = try KokoroAneArrays.float32Array(shape: f0Shape, from: f0)
            nRaw = try KokoroAneArrays.float32Array(shape: nShape, from: n)
        }

        // ── 5: Noise (fp32 boundary) ─────────────────────────────────
        try Task.checkCancellation()
        let f0F32 = try KokoroAneArrays.float32Array(shape: f0Shape, from: f0Raw)
        let noiseModel = try await store.model(for: .noise)
        let noiseOut = try await predict(
            stage: .noise, model: noiseModel,
            inputs: ["F0_curve": f0F32, "style_timbre": styleTimbreF32],
            timing: &timings.noise
        )

        // ── 6: Vocoder (fp16 boundary) ───────────────────────────────
        // The bundle follows the pass's frame count under `.automatic` on the CPU path (#1135).
        try Task.checkCancellation()
        let f0F16 = try KokoroAneArrays.float16Array(shape: f0Shape, from: f0Raw)
        let nF16 = try KokoroAneArrays.float16Array(shape: nShape, from: nRaw)
        let xs0F16 = try rebuild16(noiseOut, key: "x_source_0", stage: .noise)
        let xs1F16 = try rebuild16(noiseOut, key: "x_source_1", stage: .noise)
        // The first pass that needs the fp32 bundle loads it; that wait is charged to this stage.
        let vocoderStart = clock.now
        let vocoderModel = try await store.vocoderModel(acousticFrames: tA)
        let vocoderLoad = milliseconds(vocoderStart.duration(to: clock.now))
        let vocOut = try await predict(
            stage: .vocoder, model: vocoderModel,
            inputs: [
                "asr": asrArr,
                "F0_curve": f0F16,
                "N_pred": nF16,
                "x_source_0": xs0F16,
                "x_source_1": xs1F16,
                "style_timbre": styleTimbreF16,
            ],
            timing: &timings.vocoder
        )
        timings.vocoder += vocoderLoad

        // ── 7: Tail (fp32 iSTFT) ─────────────────────────────────────
        // Discard "anchor"; use only "x_pre".
        try Task.checkCancellation()
        let xPreF32 = try rebuild32(vocOut, key: "x_pre", stage: .vocoder)
        let tailModel = try await store.model(for: .tail)
        let tailOut = try await predict(
            stage: .tail, model: tailModel,
            inputs: ["x_pre": xPreF32],
            timing: &timings.tail
        )
        let audioArr = try outputArray(tailOut, key: "audio", stage: .tail)
        let samples = KokoroAneArrays.readFloats(audioArr)

        return KokoroAneSynthesisResult(
            samples: samples,
            sampleRate: KokoroAneConstants.sampleRate,
            encoderTokens: tEnc,
            acousticFrames: tA,
            timings: timings,
            inputIds: inputIds,
            predictedDurations: predDur
        )
    }

    // MARK: - Helpers

    /// Round PostAlbert `duration` floats to per-token frame counts, clamped
    /// to [1, maxAcousticFrames]. Throws instead of trapping when the model
    /// emits NaN/±inf — broken CoreML runtimes can return non-finite outputs
    /// (iOS 27 betas mis-execute the dynamic-shape stages, issue #738), and
    /// `Int32(Float)` on those values is a fatal error in the host app.
    static func predictedDurations(from durFloats: [Float]) throws -> [Int32] {
        guard durFloats.allSatisfy({ $0.isFinite }) else {
            throw KokoroAneError.nonFiniteModelOutput(
                stage: KokoroAneStage.postAlbert.rawValue, output: "duration")
        }
        let cap = Float(KokoroAneConstants.maxAcousticFrames)
        return durFloats.map { d in
            Int32(min(max(d.rounded(), 1), cap))
        }
    }

    private static func predict(
        stage: KokoroAneStage,
        model: MLModel,
        inputs: [String: MLMultiArray],
        timing: inout Double
    ) async throws -> MLFeatureProvider {
        KokoroAneArrays.assertOverreadSafe(inputs, stage: stage.rawValue)
        let provider = try MLDictionaryFeatureProvider(
            dictionary: inputs.mapValues { MLFeatureValue(multiArray: $0) })
        let clock = ContinuousClock()
        let start = clock.now
        do {
            let out = try await model.prediction(from: provider)
            timing = milliseconds(start.duration(to: clock.now))
            return out
        } catch let error as CancellationError {
            // Preserve cancellation semantics — don't bury it as a stage failure.
            throw error
        } catch {
            throw KokoroAneError.predictionFailed(stage: stage.rawValue, underlying: error)
        }
    }

    /// Convert a monotonic `Duration` to milliseconds (1 ms = 1e15 attoseconds).
    private static func milliseconds(_ duration: Duration) -> Double {
        let c = duration.components
        return Double(c.seconds) * 1_000 + Double(c.attoseconds) / 1_000_000_000_000_000
    }

    private static func outputArray(
        _ provider: MLFeatureProvider, key: String, stage: KokoroAneStage
    ) throws -> MLMultiArray {
        guard let value = provider.featureValue(for: key)?.multiArrayValue else {
            throw KokoroAneError.unexpectedOutputShape(
                stage: stage.rawValue, expected: "MLMultiArray for '\(key)'", got: "nil")
        }
        return value
    }

    /// Fetch `key` from `provider` and rebuild as an fp16 MLMultiArray with
    /// the same shape. Single feature-dict lookup (avoids the previous
    /// `outputShape` + `outputArray` double-fetch pattern).
    private static func rebuild16(
        _ provider: MLFeatureProvider, key: String, stage: KokoroAneStage
    ) throws -> MLMultiArray {
        let arr = try outputArray(provider, key: key, stage: stage)
        return try KokoroAneArrays.float16Array(shape: arr.shape.map(\.intValue), from: arr)
    }

    /// Same as `rebuild16` but produces an fp32 MLMultiArray. Used at the
    /// Prosody → Noise and Vocoder → Tail boundaries.
    private static func rebuild32(
        _ provider: MLFeatureProvider, key: String, stage: KokoroAneStage
    ) throws -> MLMultiArray {
        let arr = try outputArray(provider, key: key, stage: stage)
        return try KokoroAneArrays.float32Array(shape: arr.shape.map(\.intValue), from: arr)
    }
}
#endif
