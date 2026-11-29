#if TTS
@preconcurrency import CoreML
import Foundation

/// ANE-v3 runtime. Owned and called synchronously by KokoroAneModelStore.
/// Supply the selected language's pinned base assets,
/// export-fast-pipeline assets, and the masked split-decoder assets separately.
/// Uses original models for requests outside available static buckets, and for
/// every request on a Metal-free routing without the folded generator packages
/// (see ``usesFastVocoder(_:)`` and ``usesFoldedGenerator(_:foldDirectory:)``).
/// A pipeline serializes calls; create separate instances for independent streams.
final class KokoroAneV3Pipeline {
    struct Result: Sendable {
        let samples: [Float]
        let acousticFrames: Int
        let durationFrames: [Int32]
        let stageMilliseconds: [String: Double]
        /// The request fit a decoder bucket and ran the masked decoder with the
        /// SourceGenerator (GPU route) or the folded ANE generator (Metal-free route).
        let usedFastVocoder: Bool
        /// The precision the base Vocoder ran with; `nil` when a decoder bucket served the request.
        let vocoderPrecision: KokoroAneVocoderPrecision?
    }
    private let logger = AppLogger(category: "KokoroAneV3Pipeline")
    private let models: [String: MLModel]
    private let vocoderPrecision: KokoroAneVocoderPrecision
    private let vocoderUnits: MLComputeUnits
    /// The fp32 Vocoder loaded on demand by the first pass of ``KokoroAneVocoderPrecision/float32Frames``
    /// frames or more under `.automatic` on the CPU path (``vocoderModel(_:acousticFrames:timings:)``);
    /// `models["Vocoder"]` is the preloaded bundle. Read and written under `lock`.
    private var vocoderFloat32: MLModel?
    private let albertBuckets: [Int]
    /// Empty when neither the fast vocoder nor the folded generator is on.
    private let decoderBuckets: [Int]
    private let source: KokoroAneV3NativeSource?
    /// Folder of the pinned base stages, for the on-demand fp32 Vocoder.
    private let baseDirectory: URL
    /// Set on the Metal-free route when the fold packages are present.
    private let foldedGenerator: KokoroAneV3FoldedGenerator?
    private let lock = NSLock()
    private typealias Arrays = KokoroAneV3Arrays

    /// `foldDirectory`: where the `KokoroGeneratorFold_<bucket>` packages are looked up on a
    /// Metal-free routing; `nil` keeps the base chain there (see ``usesFoldedGenerator(_:foldDirectory:)``).
    /// `vocoderPrecision` picks the base Vocoder bundle loaded here (``baseModelName(_:vocoderPrecision:)``)
    /// and, under `.automatic` on `computeUnits.vocoder`'s CPU path, the one each pass runs; the store logs
    /// the policy.
    init(
        baseDirectory: URL, fastDirectory: URL, decoderDirectory: URL, foldDirectory: URL? = nil,
        computeUnits: KokoroAneComputeUnits, vocoderPrecision: KokoroAneVocoderPrecision = .automatic
    ) throws {
        self.baseDirectory = baseDirectory
        self.vocoderPrecision = vocoderPrecision
        vocoderUnits = computeUnits.vocoder
        albertBuckets = try Self.buckets(in: fastDirectory, prefix: "KokoroAlbert_")
        guard !albertBuckets.isEmpty else { throw KokoroAneV3Error.missingModel("Static buckets") }
        var loaded: [String: MLModel] = [:]
        // Base stages follow the caller's routing, so the OS 27 default
        // (`aneTailCpu`) keeps Noise and Tail off Metal like the legacy chain (#1103).
        // Alignment runs natively (`KokoroAneV3Alignment`, #1172), so its graph is not loaded.
        for stage in KokoroAneStage.allCases where stage != .alignment {
            loaded[Self.baseStageName(stage)] = try Self.openModel(
                in: baseDirectory, name: Self.baseModelName(stage, vocoderPrecision: vocoderPrecision),
                units: computeUnits.units(for: stage), lowPrecision: true)
        }
        for bucket in albertBuckets {
            loaded["Albert_\(bucket)"] = try Self.openModel(
                in: fastDirectory, name: "KokoroAlbert_\(bucket)", units: .cpuAndNeuralEngine)
        }
        let fast = Self.usesFastVocoder(computeUnits)
        var buckets: [Int] = []
        var folded: KokoroAneV3FoldedGenerator?
        if fast {
            buckets = try Self.buckets(in: decoderDirectory, prefix: "KokoroDecoderPre_")
            guard !buckets.isEmpty else { throw KokoroAneV3Error.missingModel("Static buckets") }
            loaded["SourceGenerator"] = try Self.openModel(
                in: fastDirectory, name: "KokoroSourceGenerator", units: computeUnits.tail)
        } else if let foldDirectory, Self.usesFoldedGenerator(computeUnits, foldDirectory: foldDirectory) {
            // Only buckets with both a masked decoder and a fold package; the base chain covers the rest.
            let foldBuckets = KokoroAneV3FoldedGenerator.buckets(in: foldDirectory)
            buckets = try Self.buckets(in: decoderDirectory, prefix: "KokoroDecoderPre_").filter(foldBuckets.contains)
            if !buckets.isEmpty {
                folded = try KokoroAneV3FoldedGenerator(directory: foldDirectory, buckets: buckets)
            }
        }
        if buckets.isEmpty {
            source = nil
        } else {
            source = try KokoroAneV3NativeSource(
                parametersURL: fastDirectory.appendingPathComponent("native-source.json"))
            for bucket in buckets {
                loaded["Decoder_\(bucket)"] = try Self.openModel(
                    in: decoderDirectory, name: "KokoroDecoderPre_\(bucket)", units: .cpuAndNeuralEngine)
            }
        }
        decoderBuckets = buckets
        foldedGenerator = folded
        models = loaded
    }

    /// Stage key used in `models` and `Result.stageMilliseconds` (`PostAlbert`, `Noise`, ...).
    private static func baseStageName(_ stage: KokoroAneStage) -> String {
        stage.rawValue.prefix(1).uppercased() + stage.rawValue.dropFirst()
    }

    /// Bundle under `base/` a stage loads with the chain (`KokoroNoise_v2`, `KokoroVocoder`, ...): the
    /// legacy chain's names without the extension, so the Vocoder follows the same precision (#1135).
    static func baseModelName(_ stage: KokoroAneStage, vocoderPrecision: KokoroAneVocoderPrecision) -> String {
        Self.baseName(KokoroAneModelStore.bundleName(for: stage, vocoderPrecision: vocoderPrecision))
    }

    /// `KokoroVocoder_v2.mlmodelc` -> `KokoroVocoder_v2`.
    private static func baseName(_ bundle: String) -> String {
        URL(fileURLWithPath: bundle).deletingPathExtension().lastPathComponent
    }

    /// Loads `<directory>/<name>.mlmodelc`, compiling it from the sibling `.mlpackage` first when
    /// the compiled bundle is missing or no longer loads.
    static func openModel(
        in directory: URL, name: String, units: MLComputeUnits, lowPrecision: Bool = false
    ) throws -> MLModel {
        let compiled = directory.appendingPathComponent(name + ".mlmodelc")
        let package = directory.appendingPathComponent(name + ".mlpackage")
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units
        configuration.allowLowPrecisionAccumulationOnGPU = lowPrecision
        // Same "compiled" test KokoroAneV3Assets.ensure uses to skip the
        // source package (#1043), so the two never disagree about a bundle.
        if KokoroAneV3Assets.isCompiledBundle(at: compiled) {
            do {
                return try MLModel(contentsOf: compiled, configuration: configuration)
            } catch {
                // Corrupt or no-longer-loadable compiled bundle. Drop it so
                // the verified source is recompiled now, or, when the app
                // deleted the source, re-fetched by the next ensure().
                try? FileManager.default.removeItem(at: compiled)
                guard FileManager.default.fileExists(atPath: package.path) else { throw error }
            }
        } else if FileManager.default.fileExists(atPath: compiled.path) {
            // Directory without coremldata.bin: never loadable, recompile.
            try? FileManager.default.removeItem(at: compiled)
        }
        guard FileManager.default.fileExists(atPath: package.path) else {
            throw KokoroAneV3Error.missingModel(name)
        }
        let temporary = try MLModel.compileModel(at: package)
        defer { try? FileManager.default.removeItem(at: temporary) }
        let staging = compiled.appendingPathExtension(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: staging) }
        try FileManager.default.copyItem(at: temporary, to: staging)
        do {
            try FileManager.default.moveItem(at: staging, to: compiled)
        } catch {
            guard FileManager.default.fileExists(atPath: compiled.path) else { throw error }
        }
        return try MLModel(contentsOf: compiled, configuration: configuration)
    }

    /// Bucket sizes of the `<prefix><bucket>.mlpackage` / `.mlmodelc` bundles in `directory`, ascending.
    private static func buckets(in directory: URL, prefix: String) throws -> [Int] {
        let names = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        return Array(
            Set(
                names.compactMap { url -> Int? in
                    guard ["mlpackage", "mlmodelc"].contains(url.pathExtension),
                        url.lastPathComponent.hasPrefix(prefix)
                    else { return nil }
                    return Int(url.deletingPathExtension().lastPathComponent.dropFirst(prefix.count))
                })
        ).sorted()
    }

    /// The fast vocoder (masked decoder + SourceGenerator) only pays off when
    /// SourceGenerator, a dynamic-shape fp32 graph, runs on the GPU. On CPU it
    /// is ~4x slower than the base Vocoder/Noise/Tail chain (M5 Pro, #1103),
    /// so a Metal-free routing uses the base chain, or the folded ANE generator.
    static func usesFastVocoder(_ computeUnits: KokoroAneComputeUnits) -> Bool {
        computeUnits.tail == .cpuAndGPU
    }

    /// On a Metal-free routing the masked decoder feeds `KokoroGeneratorFold_<bucket>`, an all-ANE
    /// generator, instead of the base chain, when `foldDirectory` holds at least one package.
    /// The GPU route keeps the SourceGenerator.
    static func usesFoldedGenerator(_ computeUnits: KokoroAneComputeUnits, foldDirectory: URL?) -> Bool {
        guard let foldDirectory, !usesFastVocoder(computeUnits) else { return false }
        return !KokoroAneV3FoldedGenerator.buckets(in: foldDirectory).isEmpty
    }

    func synthesize(
        inputIds: [Int32], style: [Float], speed: Float = 1, pauses: [KokoroAnePauses.Span] = []
    ) throws -> Result {
        guard (2...512).contains(inputIds.count), inputIds.allSatisfy({ (0..<178).contains($0) }),
            style.count == 256, style.allSatisfy(\.isFinite), speed.isFinite, speed > 0,
            (Float(0x1p-24)...65504).contains(speed)
        else {
            throw KokoroAneV3Error.invalidInput(
                "Expected 2...512 valid tokens, finite 256-value style and positive speed")
        }
        lock.lock()
        defer { lock.unlock() }
        return try autoreleasepool { try run(inputIds: inputIds, style: style, speed: speed, pauses: pauses) }
    }

    private func run(
        inputIds: [Int32], style voice: [Float], speed: Float, pauses: [KokoroAnePauses.Span]
    ) throws -> Result {
        var timings: [String: Double] = [:]
        func time() -> Double { Self.milliseconds() }
        /// `model` overrides the stage's loaded model (the per-pass Vocoder).
        func predict(
            _ stage: String, _ input: [String: MLMultiArray], model override: MLModel? = nil
        ) throws -> MLFeatureProvider {
            guard let model = override ?? models[stage] else { throw KokoroAneV3Error.missingModel(stage) }
            let start = time()
            var prepared = input
            for (name, value) in input {
                let expected = model.modelDescription.inputDescriptionsByName[name]?.multiArrayConstraint?.dataType
                if expected == .float32 && value.dataType != .float32 { prepared[name] = try Self.single(value) }
                if expected == .float16 && value.dataType != .float16 { prepared[name] = try Self.half(value) }
            }
            KokoroAneArrays.assertOverreadSafe(prepared, stage: stage)
            try Task.checkCancellation()
            let output = try model.prediction(
                from: MLDictionaryFeatureProvider(dictionary: prepared.mapValues { MLFeatureValue(multiArray: $0) }))
            timings[stage] = time() - start
            return output
        }
        let count = inputIds.count
        let ids = try Arrays.int32Array(shape: [1, count], from: inputIds)
        let mask = try Arrays.attentionMask(length: count)
        let style = try Arrays.float16Array(shape: [1, 128], from: Array(voice.suffix(128)))
        let timbre = try Arrays.float16Array(shape: [1, 128], from: Array(voice.prefix(128)))
        let rate = try Arrays.float16Array(shape: [1], from: [speed])
        let bert: MLMultiArray
        if let bucket = albertBuckets.first(where: { $0 >= count }) {
            let paddedIds = try Arrays.int32Array(
                shape: [1, bucket], from: inputIds + [Int32](repeating: 0, count: bucket - count))
            let paddedMask = try Arrays.int32Array(shape: [1, bucket], from: (0..<bucket).map { $0 < count ? 1 : 0 })
            let output = try predict("Albert_\(bucket)", ["input_ids": paddedIds, "attention_mask": paddedMask])
            // Crop padding before any bidirectional LSTM: padding must never change its recurrence.
            let array = try Self.array(output, "bert_dur")
            bert = try Arrays.float16Array(
                shape: [1, count, 768], from: Array(Arrays.readFloats(array).prefix(count * 768)))
        } else {
            bert = try Self.half(Self.array(predict("Albert", ["input_ids": ids, "attention_mask": mask]), "bert_dur"))
        }
        let post = try predict(
            "PostAlbert", ["bert_dur": bert, "input_ids": ids, "attention_mask": mask, "style_s": style, "speed": rate])
        let values = try Arrays.readFloats(Self.array(post, "duration"))
        guard values.allSatisfy({ $0.isFinite && $0 >= 0 && $0 <= 2000 }) else {
            throw KokoroAneV3Error.invalidInput("Invalid predicted durations")
        }
        var durations = values.map { max(1, Int32($0.rounded())) }
        let silentFrames = KokoroAnePauses.apply(pauses, to: &durations)
        let frames = durations.reduce(0) { $0 + Int($1) }
        guard frames <= KokoroAneConstants.maxAcousticFrames else {
            throw KokoroAneError.acousticFramesExceedCap(have: frames, cap: KokoroAneConstants.maxAcousticFrames)
        }
        guard frames >= 2 else { throw KokoroAneV3Error.invalidInput("Expected at least 2 acoustic frames") }
        let alignmentStart = time()
        let (en, asr) = try KokoroAneV3Alignment.expand(
            d: Self.half(Self.array(post, "d")), tEn: Self.half(Self.array(post, "t_en")), durations: durations)
        timings["Alignment"] = time() - alignmentStart
        let prosody = try predict("Prosody", ["en": en, "style_s": style])
        var f0 = try Self.array(prosody, "F0")
        var noise = try Self.array(prosody, "N")
        if !silentFrames.isEmpty {
            var f0Values = Arrays.readFloats(f0)
            var noiseValues = Arrays.readFloats(noise)
            try KokoroAnePauses.silence(f0: &f0Values, n: &noiseValues, frames: silentFrames, durations: durations)
            f0 = try Arrays.float32Array(shape: f0.shape.map(\.intValue), from: f0Values)
            noise = try Arrays.float32Array(shape: noise.shape.map(\.intValue), from: noiseValues)
        }
        let f16 = try Self.half(f0)
        let n16 = try Self.half(noise)
        var xPre: MLMultiArray?
        var generatedAudio: MLMultiArray?
        var passPrecision: KokoroAneVocoderPrecision?
        var foldedAudio: [Float]?
        let bucket = decoderBuckets.first(where: { $0 >= frames })
        if let bucket, let source {
            let start = time()
            let har = try source.build(f0: Arrays.readFloats(f0))
            timings["NativeSource"] = time() - start
            let valid = (0..<bucket).map { Float($0 < frames ? 1 : 0) }
            let decoded = try predict(
                "Decoder_\(bucket)",
                [
                    "asr": Self.resizeTime(asr, to: bucket), "F0_curve": Self.resizeTime(f16, to: bucket * 2),
                    "N_pred": Self.resizeTime(n16, to: bucket * 2), "style_timbre": timbre,
                    "mask": Arrays.float16Array(shape: [1, 1, bucket], from: valid),
                ])
            let features = try Self.resizeTime(Self.array(decoded, "features"), to: frames * 2)
            if let foldedGenerator, let geometry = foldedGenerator.geometry(for: bucket) {
                // Metal-free route: the folded all-ANE generator, then the host tail.
                let inputsStart = time()
                let inputs = try KokoroAneV3FoldedGenerator.inputs(
                    features: features, har: har, styleTimbre: Array(voice.prefix(128)), acousticFrames: frames,
                    geometry: geometry)
                timings["FoldedInputs"] = time() - inputsStart
                let predictStart = time()
                let logits = try foldedGenerator.predict(bucket: bucket, inputs: inputs)
                timings["FoldedGenerator"] = time() - predictStart
                let tailStart = time()
                foldedAudio = KokoroAneV3FoldedGenerator.audio(
                    logits: logits, acousticFrames: frames, geometry: geometry)
                timings["FoldedTail"] = time() - tailStart
            } else {
                try runSourceGenerator(
                    features: features, har: har, voice: voice, timbre: timbre, frames: frames,
                    predict: { try predict($0, $1) },
                    xPre: &xPre, generatedAudio: &generatedAudio)
            }
        } else {
            let timbre32 = try Arrays.float32Array(shape: [1, 128], from: Array(voice.prefix(128)))
            let source = try predict("Noise", ["F0_curve": Self.single(f0), "style_timbre": timbre32])
            // The bundle follows the pass's frame count under `.automatic` on the CPU path (#1135).
            let precision = vocoderPrecision.resolved(vocoderUnits: vocoderUnits, acousticFrames: frames)
            let vocoder = try vocoderModel(precision, acousticFrames: frames, timings: &timings)
            let generated = try predict(
                "Vocoder",
                [
                    "asr": asr, "F0_curve": f16, "N_pred": n16, "style_timbre": timbre,
                    "x_source_0": Self.half(Self.array(source, "x_source_0")),
                    "x_source_1": Self.half(Self.array(source, "x_source_1")),
                ], model: vocoder)
            xPre = try Self.array(generated, "x_pre")
            passPrecision = precision
        }
        let audio: [Float]
        if let foldedAudio {
            // Normalised inverse STFT (`KokoroAneV3FoldedGenerator.tail`): already at the base chain's level.
            audio = foldedAudio
        } else if let generatedAudio {
            // The generator's own iSTFT lacks the COLA correction `KokoroTail_v2` applies, so its
            // output was 1.5x the base chain and the PyTorch reference, +3.5 dB (#1182).
            audio = Arrays.readFloats(generatedAudio).map { $0 * Self.generatorColaGain }
        } else if let xPre {
            let tail = try predict("Tail", ["x_pre": Self.single(xPre)])
            audio = try Arrays.readFloats(Self.array(tail, "audio"))
        } else {
            throw KokoroAneV3Error.missingOutput("audio/x_pre")
        }
        guard audio.count == frames * 600, audio.allSatisfy(\.isFinite) else {
            throw KokoroAneV3Error.invalidInput("Invalid audio output")
        }
        return Result(
            samples: audio, acousticFrames: frames, durationFrames: durations, stageMilliseconds: timings,
            usedFastVocoder: bucket != nil, vocoderPrecision: passPrecision)
    }

    private static func milliseconds() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }

    // MARK: - Vocoder precision per pass

    /// The on-demand fp32 Vocoder is loaded (a pass of ``KokoroAneVocoderPrecision/float32Frames`` frames
    /// or more ran the base chain under `.automatic` on the CPU path).
    var isVocoderFloat32Loaded: Bool { lock.withLock { vocoderFloat32 != nil } }

    /// The base Vocoder a pass runs with `precision`: the preloaded bundle, or, for `.float32` under
    /// `.automatic`, the fp32 `KokoroVocoder_v2` next to it, loaded from `baseDirectory` by the first such
    /// pass (the published compiled bundle, fetched with the chain by `KokoroAneV3Assets.ensure`) and
    /// kept. Called under `lock`, so the load, charged to the pass as `VocoderLoad`, is never repeated.
    private func vocoderModel(
        _ precision: KokoroAneVocoderPrecision, acousticFrames: Int, timings: inout [String: Double]
    ) throws -> MLModel {
        guard precision == .float32, vocoderPrecision.loadsFloat32OnDemand(vocoderUnits: vocoderUnits) else {
            guard let model = models["Vocoder"] else { throw KokoroAneV3Error.missingModel("Vocoder") }
            return model
        }
        if let vocoderFloat32 { return vocoderFloat32 }
        let start = Self.milliseconds()
        let name = Self.baseModelName(.vocoder, vocoderPrecision: .float32)
        let model = try Self.openModel(in: baseDirectory, name: name, units: vocoderUnits, lowPrecision: true)
        let elapsed = Self.milliseconds() - start
        timings["VocoderLoad", default: 0] += elapsed
        logger.info(
            "Loaded \(name) (fp32) in \(Int(elapsed)) ms for a \(acousticFrames)-frame pass: from "
                + "\(KokoroAneVocoderPrecision.float32Frames) acoustic frames the fp16 Vocoder corrupts the opening "
                + "on the Core ML CPU path (#1135)")
        vocoderFloat32 = model
        return model
    }

    /// GPU route: the fused SourceGenerator (generator + iSTFT) on the decoder features and the
    /// native source spectrum. Older exports return `x_pre` for the Tail stage instead of audio.
    private func runSourceGenerator(
        features: MLMultiArray, har: [Float], voice: [Float], timbre: MLMultiArray, frames: Int,
        predict: (String, [String: MLMultiArray]) throws -> MLFeatureProvider,
        xPre: inout MLMultiArray?, generatedAudio: inout MLMultiArray?
    ) throws {
        let spectrum = try Arrays.float32Array(shape: [1, 22, frames * 120 + 1], from: har)
        var feed = ["features": features, "har": spectrum, "style_timbre": timbre]
        if models["SourceGenerator"]?.modelDescription.inputDescriptionsByName["ref_s"] != nil {
            feed = [
                "x_pre": features, "har": spectrum,
                "ref_s": try Arrays.float32Array(shape: [1, 256], from: voice),
                "mask": try Arrays.float32Array(
                    shape: [1, 1, frames * 2], from: [Float](repeating: 1, count: frames * 2)),
                "mask_x10": try Arrays.float32Array(
                    shape: [1, 1, frames * 20], from: [Float](repeating: 1, count: frames * 20)),
                "mask_x60": try Arrays.float32Array(
                    shape: [1, 1, frames * 120 + 1], from: [Float](repeating: 1, count: frames * 120 + 1)),
            ]
        }
        if models["SourceGenerator"]?.modelDescription.inputDescriptionsByName["weights_x10"] != nil {
            let rowWeights =
                models["SourceGenerator"]?.modelDescription.inputDescriptionsByName["weights_x10"]?
                .multiArrayConstraint?.shape[1].intValue == 1
            feed["weights_x10"] = try Arrays.float16Array(
                shape: rowWeights ? [1, 1, frames * 20] : [1, frames * 20, 1],
                from: [Float](repeating: 1 / 1024, count: frames * 20))
            feed["weights_x60"] = try Arrays.float16Array(
                shape: rowWeights ? [1, 1, frames * 120 + 1] : [1, frames * 120 + 1, 1],
                from: [Float](repeating: 1 / 1024, count: frames * 120 + 1))
        }
        let generated = try predict("SourceGenerator", feed)
        if let waveform = generated.featureValue(for: "audio")?.multiArrayValue
            ?? generated.featureValue(for: "waveform")?.multiArrayValue
        {
            generatedAudio = waveform
        } else {
            xPre = try Self.array(generated, "x_pre")
        }
    }

    /// `KokoroTail_v2`'s COLA correction: a Hann window's squared overlap sums to 1.5 at
    /// n_fft 20 and hop 5.
    static let generatorColaGain: Float = 2 / 3

    private static func array(_ output: MLFeatureProvider, _ name: String) throws -> MLMultiArray {
        guard let value = output.featureValue(for: name)?.multiArrayValue else {
            throw KokoroAneV3Error.missingOutput(name)
        }
        return value
    }
    private static func half(_ a: MLMultiArray) throws -> MLMultiArray {
        try Arrays.float16Array(shape: a.shape.map(\.intValue), from: a)
    }
    private static func single(_ a: MLMultiArray) throws -> MLMultiArray {
        try Arrays.float32Array(shape: a.shape.map(\.intValue), from: a)
    }
    static func resizeTime(_ a: MLMultiArray, to target: Int) throws -> MLMultiArray {
        let shape = a.shape.map(\.intValue)
        let strides = a.strides.map(\.intValue)
        guard (2...3).contains(shape.count), shape[0] == 1, a.dataType == .float16, target > 0 else {
            throw KokoroAneV3Error.invalidInput("Invalid resize shape")
        }
        var newShape = shape
        newShape[newShape.count - 1] = target
        let result = try KokoroAneArrays.makeArray(shape: newShape, dataType: .float16)
        let rows = shape.count == 3 ? shape[1] : 1
        let source = a.dataPointer.assumingMemoryBound(to: UInt16.self)
        let dest = result.dataPointer.assumingMemoryBound(to: UInt16.self)
        let rowStride = shape.count == 3 ? strides[1] : 0
        for row in 0..<rows {
            for t in 0..<min(shape[shape.count - 1], target) {
                dest[row * target + t] = source[row * rowStride + t * strides[strides.count - 1]]
            }
        }
        return result
    }
}
#endif
