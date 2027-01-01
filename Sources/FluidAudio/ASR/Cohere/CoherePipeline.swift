import Accelerate
@preconcurrency import CoreML
#if canImport(CoreVideo)
import CoreVideo
#endif
import Foundation

// Self-contained Cohere Transcribe pipeline (cache-external decoder):
//   1. Mel spectrogram matches FilterbankFeatures (n_fft=512, preemph,
//      slaney mel, natural-log + 2^-24 guard, per-feature CMVN ddof=1).
//   2. Cross-attention mask: additive, -1e4 for padded encoder frames
//      (valid = ceil(feature_length * 438 / 3500)).
//   3. Decode: repetition penalty + no-repeat n-gram + SentencePiece
//      byte-fallback detokenization so CJK comes out as real characters.
//
// Supports mixed-precision: load the encoder and decoder from different
// directories (e.g. INT8 encoder for speed, FP16 decoder for quality).

private let pipelineLogger = AppLogger(category: "CoherePipeline")

// MARK: - Error type

public enum CohereAsrError: Error, LocalizedError {
    case modelNotFound(String)
    case encodingFailed(String)
    case decodingFailed(String)
    case invalidInput(String)
    case generationFailed(String)

    public var errorDescription: String? {
        switch self {
        case .modelNotFound(let msg): return "Model not found: \(msg)"
        case .encodingFailed(let msg): return "Encoding failed: \(msg)"
        case .decodingFailed(let msg): return "Decoding failed: \(msg)"
        case .invalidInput(let msg): return "Invalid input: \(msg)"
        case .generationFailed(let msg): return "Generation failed: \(msg)"
        }
    }
}

// MARK: - Mel spectrogram (FilterbankFeatures-compatible)

@available(macOS 14, iOS 17, *)
public final class CohereMelSpectrogram {

    public struct Config: Sendable, Hashable {
        public let sampleRate: Int
        public let winLength: Int
        public let hopLength: Int
        public let nMels: Int
        public let fMin: Float
        public let fMax: Float
        public let preemph: Float
        public let magPower: Float
        public let logZeroGuard: Float
        public let cmvnEpsilon: Float

        public init(
            sampleRate: Int = 16_000,
            winLength: Int = 400,
            hopLength: Int = 160,
            nMels: Int = 128,
            fMin: Float = 0.0,
            fMax: Float = 8_000.0,
            preemph: Float = 0.97,
            magPower: Float = 2.0,
            logZeroGuard: Float = 5.960_464_5e-08,  // 2^-24
            cmvnEpsilon: Float = 1.0e-5
        ) {
            self.sampleRate = sampleRate
            self.winLength = winLength
            self.hopLength = hopLength
            self.nMels = nMels
            self.fMin = fMin
            self.fMax = fMax
            self.preemph = preemph
            self.magPower = magPower
            self.logZeroGuard = logZeroGuard
            self.cmvnEpsilon = cmvnEpsilon
        }
    }

    public let config: Config
    public let nFFT: Int
    private let paddedWindow: [Float]
    /// Slaney filterbank, row-major `[nMels, nBins]`, the left operand of the mel matmul.
    private let melFilterFlat: [Float]
    private let fftSetup: vDSP.FFT<DSPSplitComplex>

    public init(config: Config = Config()) {
        self.config = config
        self.nFFT = Self.nextPowerOfTwo(atLeast: config.winLength)

        // Symmetric hann window (periodic=false): 0.5 * (1 - cos(2π n / (N-1))).
        var hann = [Float](repeating: 0, count: config.winLength)
        if config.winLength > 1 {
            let denom = Float(config.winLength - 1)
            for n in 0..<config.winLength {
                hann[n] = 0.5 * (1.0 - cos(2.0 * .pi * Float(n) / denom))
            }
        }

        // torch.stft zero-pads the window symmetrically to n_fft.
        var padded = [Float](repeating: 0, count: self.nFFT)
        if config.winLength < self.nFFT {
            let padLeft = (self.nFFT - config.winLength) / 2
            for n in 0..<config.winLength { padded[padLeft + n] = hann[n] }
        } else {
            padded = hann
        }
        self.paddedWindow = padded

        self.melFilterFlat = Self.slaneyMelFilter(
            sampleRate: config.sampleRate, nFFT: self.nFFT,
            nMels: config.nMels, fMin: config.fMin, fMax: config.fMax
        ).flatMap { $0 }

        let log2n = vDSP_Length(Int(log2(Double(self.nFFT))))
        guard let setup = vDSP.FFT(log2n: log2n, radix: .radix2, ofType: DSPSplitComplex.self) else {
            fatalError("vDSP.FFT setup failed for n=\(self.nFFT)")
        }
        self.fftSetup = setup
    }

    public func validFrameCount(forSamples n: Int) -> Int { max(0, n) / config.hopLength }

    public struct Output {
        public let mel: [[Float]]  // (nMels, nFrames)
        public let validFrames: Int
    }

    public func compute(audio: [Float]) -> Output {
        var samples = audio
        let validFrames = validFrameCount(forSamples: samples.count)

        // Preemphasis over valid samples only.
        if config.preemph != 0, samples.count > 1 {
            var filtered = [Float](repeating: 0, count: samples.count)
            filtered[0] = samples[0]
            for i in 1..<samples.count {
                filtered[i] = samples[i] - config.preemph * samples[i - 1]
            }
            samples = filtered
        }

        // center=True, constant padding.
        let padSize = nFFT / 2
        var padded = [Float](repeating: 0, count: samples.count + 2 * padSize)
        for i in 0..<samples.count { padded[padSize + i] = samples[i] }

        let nFrames = 1 + (padded.count - nFFT) / config.hopLength
        let nBins = nFFT / 2 + 1

        var power = [Float](repeating: 0, count: nBins * nFrames)

        let halfN = nFFT / 2
        var realp = [Float](repeating: 0, count: halfN)
        var imagp = [Float](repeating: 0, count: halfN)
        var windowed = [Float](repeating: 0, count: nFFT)

        padded.withUnsafeBufferPointer { paddedBuf in
            guard let paddedBase = paddedBuf.baseAddress else { return }
            for frame in 0..<nFrames {
                let start = frame * config.hopLength
                vDSP_vmul(
                    paddedBase.advanced(by: start), 1,
                    paddedWindow, 1,
                    &windowed, 1,
                    vDSP_Length(nFFT))

                // Pack to split-complex.
                windowed.withUnsafeBufferPointer { buf in
                    guard let base = buf.baseAddress else { return }
                    base.withMemoryRebound(to: DSPComplex.self, capacity: halfN) { cbuf in
                        realp.withUnsafeMutableBufferPointer { rBuf in
                            imagp.withUnsafeMutableBufferPointer { iBuf in
                                var split = DSPSplitComplex(
                                    realp: rBuf.baseAddress!, imagp: iBuf.baseAddress!)
                                vDSP_ctoz(cbuf, 2, &split, 1, vDSP_Length(halfN))
                            }
                        }
                    }
                }

                realp.withUnsafeMutableBufferPointer { rBuf in
                    imagp.withUnsafeMutableBufferPointer { iBuf in
                        var split = DSPSplitComplex(
                            realp: rBuf.baseAddress!, imagp: iBuf.baseAddress!)
                        fftSetup.forward(input: split, output: &split)
                    }
                }

                // vDSP packed: realp[0] = DC real, imagp[0] = Nyquist real.
                // Interior bins (1..<halfN): (realp[k], imagp[k]). Scale by 0.5 to
                // match numpy/torch rfft.
                // The squared magnitude is the power spectrum for the default
                // magPower 2; any other exponent is pow(|X|^2, magPower / 2).
                let scale: Float = 0.5
                let halfPower = config.magPower / 2
                @inline(__always) func powerOf(_ squared: Float) -> Float {
                    halfPower == 1 ? squared : pow(squared, halfPower)
                }
                let dc = realp[0] * scale
                power[0 * nFrames + frame] = powerOf(dc * dc)
                let ny = imagp[0] * scale
                power[(nBins - 1) * nFrames + frame] = powerOf(ny * ny)
                for k in 1..<halfN {
                    let r = realp[k] * scale
                    let im = imagp[k] * scale
                    power[k * nFrames + frame] = powerOf(r * r + im * im)
                }
            }
        }

        // Mel filterbank via Accelerate matrix multiply: [nMels, nBins] x [nBins, nFrames].
        var melFlat = [Float](repeating: 0, count: config.nMels * nFrames)
        vDSP_mmul(
            melFilterFlat, 1,
            power, 1,
            &melFlat, 1,
            vDSP_Length(config.nMels),
            vDSP_Length(nFrames),
            vDSP_Length(nBins))

        // Natural log with additive guard, in place (passing the array both by
        // value and inout would copy it on write).
        var logGuard = config.logZeroGuard
        var totalElements = Int32(melFlat.count)
        melFlat.withUnsafeMutableBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            vDSP_vsadd(base, 1, &logGuard, base, 1, vDSP_Length(buf.count))
            vvlogf(base, base, &totalElements)
        }

        var mel = [[Float]](repeating: [], count: config.nMels)
        for m in 0..<config.nMels {
            let base = m * nFrames
            mel[m] = Array(melFlat[base..<(base + nFrames)])
        }

        // Per-feature CMVN (ddof=1) over valid frames.
        if validFrames > 1 {
            for m in 0..<config.nMels {
                var mean: Float = 0
                for f in 0..<validFrames { mean += mel[m][f] }
                mean /= Float(validFrames)
                var ssq: Float = 0
                for f in 0..<validFrames {
                    let d = mel[m][f] - mean
                    ssq += d * d
                }
                let variance = ssq / Float(validFrames - 1)
                var std = sqrt(variance)
                if !std.isFinite { std = 0.0 }
                let denom = std + config.cmvnEpsilon
                for f in 0..<validFrames { mel[m][f] = (mel[m][f] - mean) / denom }
            }
        }

        // Zero invalid trailing frames.
        if validFrames < nFrames {
            for m in 0..<config.nMels {
                for f in validFrames..<nFrames { mel[m][f] = 0 }
            }
        }

        return Output(mel: mel, validFrames: validFrames)
    }

    /// Pad or truncate mel to fixed frames for the encoder's fixed input.
    public static func padOrTruncate(
        mel: [[Float]], validFrames: Int, fixedFrames: Int = 3_500
    ) -> (mel: [[Float]], featureLength: Int) {
        let nMels = mel.count
        guard nMels > 0 else { return (mel, 0) }
        let cur = mel[0].count
        if cur == fixedFrames { return (mel, min(validFrames, fixedFrames)) }
        if cur > fixedFrames {
            return (mel.map { Array($0.prefix(fixedFrames)) }, min(validFrames, fixedFrames))
        }
        let padLen = fixedFrames - cur
        let padded: [[Float]] = mel.map { $0 + [Float](repeating: 0, count: padLen) }
        return (padded, min(validFrames, fixedFrames))
    }

    private static func nextPowerOfTwo(atLeast n: Int) -> Int {
        var x = 1
        while x < n { x <<= 1 }
        return x
    }

    // MARK: Slaney mel filterbank

    private static func slaneyMelFilter(
        sampleRate: Int, nFFT: Int, nMels: Int, fMin: Float, fMax: Float
    ) -> [[Float]] {
        let nBins = nFFT / 2 + 1
        var fftFreqs = [Float](repeating: 0, count: nBins)
        for k in 0..<nBins { fftFreqs[k] = Float(sampleRate) * Float(k) / Float(nFFT) }

        let melMin = hzToMelSlaney(fMin)
        let melMax = hzToMelSlaney(fMax)
        var melPoints = [Float](repeating: 0, count: nMels + 2)
        let step = (melMax - melMin) / Float(nMels + 1)
        for i in 0..<(nMels + 2) { melPoints[i] = melMin + Float(i) * step }
        let hzPoints = melPoints.map { melToHzSlaney($0) }

        var fb = [[Float]](repeating: [Float](repeating: 0, count: nBins), count: nMels)
        for m in 0..<nMels {
            let lower = hzPoints[m]
            let center = hzPoints[m + 1]
            let upper = hzPoints[m + 2]
            let leftDen = max(center - lower, 1e-10)
            let rightDen = max(upper - center, 1e-10)
            for k in 0..<nBins {
                let f = fftFreqs[k]
                if f < lower || f > upper { continue }
                fb[m][k] = (f <= center) ? (f - lower) / leftDen : (upper - f) / rightDen
            }
            let enorm: Float = 2.0 / max(upper - lower, 1e-10)
            for k in 0..<nBins { fb[m][k] *= enorm }
        }
        return fb
    }

    private static let slaneyMinLogHz: Float = 1000.0
    private static let slaneyMinLogMel: Float = 15.0
    private static let slaneyLogStep: Float = 0.06875177742  // log(6.4) / 27

    private static func hzToMelSlaney(_ hz: Float) -> Float {
        let fSp: Float = 200.0 / 3.0
        if hz >= slaneyMinLogHz {
            return slaneyMinLogMel + log(hz / slaneyMinLogHz) / slaneyLogStep
        }
        return hz / fSp
    }

    private static func melToHzSlaney(_ mel: Float) -> Float {
        let fSp: Float = 200.0 / 3.0
        if mel >= slaneyMinLogMel {
            return slaneyMinLogHz * exp(slaneyLogStep * (mel - slaneyMinLogMel))
        }
        return fSp * mel
    }
}

// MARK: - Pipeline

@available(macOS 14, iOS 17, *)
public actor CoherePipeline {

    public struct LoadedModels: Sendable {
        public let encoder: MLModel
        public let decoder: MLModel
        public let vocabulary: [Int: String]
        /// Which cache-external decoder variant was loaded. Drives the
        /// `attention_mask` build at decode time without re-probing the
        /// model's input shape.
        public let decoderVariant: DecoderVariant
        /// KV-cache slots in the loaded decoder (`k_cache_0` shape `[1, H, slots, D]`).
        /// Shared by the language prompt and the generated tokens; see
        /// `resolveMaxNewTokens` for the resulting output budget.
        public let cacheLength: Int
        /// Element type the decoder was compiled with for its caches and masks.
        public let cacheDataType: MLMultiArrayDataType
        /// Compute units the encoder was loaded with.
        public let encoderComputeUnits: MLComputeUnits
        /// Compute units the decoder was loaded with.
        public let decoderComputeUnits: MLComputeUnits
        /// Which checkpoint the models were exported from; drives the prompt
        /// and the encoder frame count.
        public let model: CohereAsrConfig.Model
        /// Decoder layers, counted from the `k_cache_N` inputs (8 for
        /// 03-2026 and 2.0, 4 for 2.0 Nano).
        public let numDecoderLayers: Int
        /// KV heads per layer, from the `k_cache_0` shape `[1, heads, slots, dim]`
        /// (8 for 03-2026, 4 for the grouped-query 2.0 decoders).
        public let numKVHeads: Int
        /// Head dimension, from the last axis of the `k_cache_0` shape (128 in
        /// all three exports).
        public let headDim: Int
        /// The word timestamp heads and their tokenizer, when `loadModels`
        /// found `cohere_encoder_v2` and `cohere_alignment_head` (2.0 repos);
        /// `nil` means results carry no word timings.
        public let alignment: AlignmentModels?
        /// `cohere_cross_kv`, which computes each layer's cross-attention K/V
        /// once per window for the v5 decoder (#1237); `nil` for the other
        /// variants, which project them inside every decoder step.
        public let crossKV: MLModel?

        public init(
            encoder: MLModel, decoder: MLModel, vocabulary: [Int: String], decoderVariant: DecoderVariant,
            cacheLength: Int, cacheDataType: MLMultiArrayDataType, encoderComputeUnits: MLComputeUnits,
            decoderComputeUnits: MLComputeUnits, model: CohereAsrConfig.Model, numDecoderLayers: Int,
            numKVHeads: Int, headDim: Int, alignment: AlignmentModels? = nil, crossKV: MLModel? = nil
        ) {
            self.encoder = encoder
            self.decoder = decoder
            self.vocabulary = vocabulary
            self.decoderVariant = decoderVariant
            self.cacheLength = cacheLength
            self.cacheDataType = cacheDataType
            self.encoderComputeUnits = encoderComputeUnits
            self.decoderComputeUnits = decoderComputeUnits
            self.model = model
            self.numDecoderLayers = numDecoderLayers
            self.numKVHeads = numKVHeads
            self.headDim = headDim
            self.alignment = alignment
            self.crossKV = crossKV
        }
    }

    /// Cohere Transcribe 2.0's word timestamp heads (`cohere_alignment_head`,
    /// FP32): a CTC head over the 80 ms encoder frames of an early block and a
    /// word boundary head over the 10 ms mel frames, fed with the two block
    /// states `cohere_encoder_v2` returns next to `hidden_states`. The host
    /// aligns the transcript on them (`CohereWordAligner`), as upstream
    /// `CohereAsrV2Processor.align_word_timestamps` does.
    public struct AlignmentModels: Sendable {
        public let head: MLModel
        public let tokenizer: CohereAlignmentTokenizer
        /// Classes per CTC frame (14,965: the alignment vocabulary plus the
        /// blank), read from the head's `word_timestamp_logits` output.
        public let vocabSize: Int
        public let computeUnits: MLComputeUnits
    }

    private let melExtractor: CohereMelSpectrogram

    public init(mel: CohereMelSpectrogram = CohereMelSpectrogram()) {
        self.melExtractor = mel
    }

    /// Cache-external decoder variant selector.
    ///
    /// All variants share the same input/output contract except for the
    /// `attention_mask` shape, the KV-cache length and how position is
    /// sourced.
    public enum DecoderVariant: Sendable {
        /// `cohere_decoder_cache_external_v5.mlmodelc` — the v4 step with the
        /// cross-attention K/V as inputs, which `cohere_cross_kv` computes
        /// once per window instead of every step projecting all encoder
        /// frames (#1237). Same tokens as v4. Default for 2.0.
        case v5
        /// `cohere_decoder_cache_external_v5_int8.mlmodelc` — v5 with
        /// per-channel INT8 weights (half the size; same inputs and outputs).
        /// Default for 2.0 Nano, whose `q8` folder ships it (#1237).
        case v5Int8
        /// `cohere_decoder_cache_external_v4.mlmodelc` — the v3 graph of the
        /// 2.0 repos re-exported with `x * x` squares, which the fp16 `pow`
        /// of v3 got wrong on some Neural Engines (#1242).
        case v4
        /// `cohere_decoder_cache_external_v3.mlmodelc` — static shapes like
        /// v2 with a 256-slot KV cache. Default for 03-2026.
        case v3
        /// `cohere_decoder_cache_external_v2.mlmodelc` — fixed
        /// `attention_mask` shape `[1, 1, 1, 108]`, ANE-friendly.
        case v2
        /// `cohere_decoder_cache_external.mlmodelc` — dynamic
        /// `attention_mask` (`RangeDim(1, 108)`), CPU/GPU only.
        case v1

        public var compiledFileName: String {
            switch self {
            case .v5: return ModelNames.CohereTranscribe.decoderCacheExternalV5CompiledFile
            case .v5Int8: return ModelNames.CohereTranscribe.decoderCacheExternalV5Int8CompiledFile
            case .v4: return ModelNames.CohereTranscribe.decoderCacheExternalV4CompiledFile
            case .v3: return ModelNames.CohereTranscribe.decoderCacheExternalV3CompiledFile
            case .v2: return ModelNames.CohereTranscribe.decoderCacheExternalV2CompiledFile
            case .v1: return ModelNames.CohereTranscribe.decoderCacheExternalCompiledFile
            }
        }

        /// Whether the variant expects a full-length `[1, 1, 1, maxSeqLen]`
        /// additive causal `attention_mask`. The dynamic v1 decoder instead
        /// takes a `[1, 1, 1, step+1]` zero-filled mask.
        public var usesStaticSelfMask: Bool {
            switch self {
            case .v5Int8, .v5, .v4, .v3, .v2: return true
            case .v1: return false
            }
        }

        /// Whether the decoder takes the cross-attention K/V (`cross_k_N`,
        /// `cross_v_N`) from `cohere_cross_kv` instead of `encoder_hidden_states`.
        public var takesCrossKV: Bool { self == .v5 || self == .v5Int8 }
    }

    /// Compute units the encoder loads with unless the caller picks some.
    ///
    /// The INT8 encoder stays INT8 on the Neural Engine. Under `.all`,
    /// Core ML may route it to the GPU instead, where the 1.8 GB of INT8
    /// weights are materialised at full precision: the process keeps ~10 GB
    /// more memory resident after the first `transcribe` (12.4 GB footprint
    /// in #1045, M5 Pro, macOS 26.6) and that first call takes over a
    /// minute. On the ANE the footprint stays near 130 MB for the whole
    /// run, at the cost of a slower warm encoder (~1.2 s vs ~0.5 s per 35 s
    /// window on M5 Pro). Pass `encoderComputeUnits: .all` or `.cpuAndGPU`
    /// to opt into the GPU on machines that can afford the memory. See
    /// Documentation/ASR/Cohere.md, "Compute units and memory".
    public static let defaultEncoderComputeUnits: MLComputeUnits = .cpuAndNeuralEngine

    /// Compute units the decoder loads with unless the caller picks some.
    ///
    /// The FP16 cache-external decoder is 291 MB and ANE-resident with its
    /// static shapes. Moving it to `.all` changes its time by a few percent
    /// and adds ~100 MB, so it shares the encoder's default.
    public static let defaultDecoderComputeUnits: MLComputeUnits = .cpuAndNeuralEngine

    /// Load encoder, decoder and vocabulary from (potentially different) directories.
    ///
    /// This supports mixed-precision — e.g. INT8 encoder + FP16 decoder. Pass
    /// the same URL to both for a single-precision setup.
    ///
    /// `decoderVariant` selects which cache-external decoder file to load
    /// from `decoderDir`. The default is the checkpoint's
    /// (`CohereAsrConfig.Model.defaultDecoderVariant`): `.v5Int8` for 2.0
    /// Nano, `.v5` for 2.0, `.v3` for 03-2026, each falling back to the
    /// older files an earlier download has. `.v2` is the 108-slot static
    /// build and `.v1` the legacy FP16 dynamic-shape decoder. The runtime
    /// reads the cache length from the loaded model and adapts the
    /// `attention_mask` build to whichever variant is loaded.
    ///
    /// Compute units are resolved per model: `encoderComputeUnits` /
    /// `decoderComputeUnits` win, then the shared `computeUnits`, then
    /// `defaultEncoderComputeUnits` / `defaultDecoderComputeUnits` (both
    /// `.cpuAndNeuralEngine`). Keep the encoder off the GPU unless you can
    /// spare ~10 GB; see `defaultEncoderComputeUnits`.
    ///
    /// `wordTimestamps` (default on) loads Cohere Transcribe 2.0's word
    /// timestamp heads when `encoderDir` holds `cohere_encoder_v2.mlmodelc`
    /// and `cohere_alignment_head.mlmodelc` and `vocabDir` holds
    /// `alignment_tokenizer.json`; results then carry `wordTimings`. The v2
    /// encoder is the shipped encoder with two extra outputs, so it is used
    /// for decoding too. Without those files, or with `wordTimestamps: false`,
    /// the plain `cohere_encoder.mlmodelc` loads and results have no timings.
    /// The heads are FP32 and load with `alignmentComputeUnits` (default
    /// `.cpuAndGPU`; they take ~17 ms per 35 s window on an M5 Pro).
    public static func loadModels(
        encoderDir: URL,
        decoderDir: URL,
        vocabDir: URL,
        model: CohereAsrConfig.Model = .transcribeMarch2026,
        decoderVariant requestedDecoderVariant: DecoderVariant? = nil,
        computeUnits: MLComputeUnits? = nil,
        encoderComputeUnits: MLComputeUnits? = nil,
        decoderComputeUnits: MLComputeUnits? = nil,
        wordTimestamps: Bool = true,
        alignmentComputeUnits: MLComputeUnits = .cpuAndGPU
    ) async throws -> LoadedModels {
        let units = resolveComputeUnits(
            shared: computeUnits, encoder: encoderComputeUnits, decoder: decoderComputeUnits)
        let encoderConfig = MLModelConfiguration()
        encoderConfig.computeUnits = units.encoder
        let decoderConfig = MLModelConfiguration()
        decoderConfig.computeUnits = units.decoder

        let fm = FileManager.default
        let encoderV1URL = encoderDir.appendingPathComponent(ModelNames.CohereTranscribe.encoderCompiledFile)
        let encoderV2URL = encoderDir.appendingPathComponent(ModelNames.CohereTranscribe.encoderV2CompiledFile)
        let encoderV3URL = encoderDir.appendingPathComponent(ModelNames.CohereTranscribe.encoderV3CompiledFile)
        let headURL = encoderDir.appendingPathComponent(ModelNames.CohereTranscribe.alignmentHeadCompiledFile)
        let alignmentTokenizerURL = vocabDir.appendingPathComponent(ModelNames.CohereTranscribe.alignmentTokenizer)
        // Newest encoder export present: v3 (`x * x` squares, #1242) over v2 (alignment
        // states) over the original. Only v2 and v3 carry the alignment states.
        let alignmentEncoderURL = [encoderV3URL, encoderV2URL].first { fm.fileExists(atPath: $0.path) }
        let wantAlignment = wordTimestamps && model.supportsWordTimestamps
        let haveAlignment =
            wantAlignment && alignmentEncoderURL != nil && fm.fileExists(atPath: headURL.path)
            && fm.fileExists(atPath: alignmentTokenizerURL.path)
        if wantAlignment, !haveAlignment {
            pipelineLogger.info(
                "Word timestamps off: \(ModelNames.CohereTranscribe.encoderV3CompiledFile), "
                    + "\(ModelNames.CohereTranscribe.alignmentHeadCompiledFile) or "
                    + "\(ModelNames.CohereTranscribe.alignmentTokenizer) missing next to the encoder / vocab.")
        }
        // The v2 / v3 encoders decode identically to the original, so the newest file present wins.
        let encoderURL =
            [encoderV3URL, encoderV2URL, encoderV1URL].first { fm.fileExists(atPath: $0.path) } ?? encoderV1URL
        if model.supportsWordTimestamps,
            fm.fileExists(atPath: encoderV1URL.path) || fm.fileExists(atPath: encoderV2URL.path),
            !fm.fileExists(atPath: encoderV3URL.path)
        {
            pipelineLogger.warning(
                "\(encoderURL.lastPathComponent) squares with the fp16 `pow` op, which some Neural Engines get "
                    + "wrong (#1242); re-download the 2.0 model files for "
                    + "\(ModelNames.CohereTranscribe.encoderV3CompiledFile).")
        }

        // The decoder: the caller's variant, else the checkpoint's default. An older
        // download of a 2.0 repo lacks the newer files: the INT8 v5 falls back to the
        // FP16 v5, v5 (or its cross-attention K/V model) to v4, and v4 to v3 with a warning.
        var decoderVariant = requestedDecoderVariant ?? model.defaultDecoderVariant
        var decoderURL = decoderDir.appendingPathComponent(decoderVariant.compiledFileName)
        let crossKVURL = decoderDir.appendingPathComponent(ModelNames.CohereTranscribe.crossKVCompiledFile)
        if requestedDecoderVariant == nil, decoderVariant == .v5Int8, !fm.fileExists(atPath: decoderURL.path) {
            pipelineLogger.info(
                "\(DecoderVariant.v5Int8.compiledFileName) missing; using \(DecoderVariant.v5.compiledFileName) "
                    + "(FP16 weights, #1237).")
            decoderVariant = .v5
            decoderURL = decoderDir.appendingPathComponent(DecoderVariant.v5.compiledFileName)
        }
        if requestedDecoderVariant == nil, decoderVariant == .v5,
            !fm.fileExists(atPath: decoderURL.path) || !fm.fileExists(atPath: crossKVURL.path)
        {
            pipelineLogger.info(
                "\(DecoderVariant.v5.compiledFileName) or \(ModelNames.CohereTranscribe.crossKVCompiledFile) missing; "
                    + "using \(DecoderVariant.v4.compiledFileName), which projects the cross-attention K/V on "
                    + "every step (#1237). Re-download the 2.0 model files for the faster decoder.")
            decoderVariant = .v4
            decoderURL = decoderDir.appendingPathComponent(DecoderVariant.v4.compiledFileName)
        }
        if requestedDecoderVariant == nil, decoderVariant == .v4, !fm.fileExists(atPath: decoderURL.path) {
            let v3URL = decoderDir.appendingPathComponent(DecoderVariant.v3.compiledFileName)
            if fm.fileExists(atPath: v3URL.path) {
                pipelineLogger.warning(
                    "\(DecoderVariant.v4.compiledFileName) missing; using \(DecoderVariant.v3.compiledFileName), "
                        + "whose fp16 `pow` squares decode garbage on some Neural Engines (#1242). "
                        + "Re-download the 2.0 model files.")
                decoderVariant = .v3
                decoderURL = v3URL
            }
        }

        guard fm.fileExists(atPath: decoderURL.path) else {
            throw CohereAsrError.modelNotFound(
                "Decoder not found at \(decoderURL.path) (variant: \(decoderVariant)).")
        }
        if decoderVariant.takesCrossKV, !fm.fileExists(atPath: crossKVURL.path) {
            throw CohereAsrError.modelNotFound(
                "The v5 decoder needs \(ModelNames.CohereTranscribe.crossKVCompiledFile) next to it "
                    + "(\(crossKVURL.path)).")
        }

        pipelineLogger.info(
            "Loading encoder from \(encoderURL.path) (\(describe(units.encoder)))")
        let encoder = try await MLModel.load(contentsOf: encoderURL, configuration: encoderConfig)
        pipelineLogger.info(
            "Loading decoder from \(decoderURL.path) (\(describe(units.decoder)))")
        let decoder = try await MLModel.load(contentsOf: decoderURL, configuration: decoderConfig)

        let cacheLength = try Self.probeCacheLength(
            decoder: decoder, variant: decoderVariant, path: decoderURL.path)
        let cacheDataType =
            decoder.modelDescription.inputDescriptionsByName["k_cache_0"]?
            .multiArrayConstraint?.dataType ?? .float16
        let layout = try Self.probeDecoderLayout(decoder: decoder, path: decoderURL.path)
        let expected = model.decoderLayout
        guard layout.layers == expected.layers, layout.kvHeads == expected.kvHeads else {
            let found = CohereAsrConfig.Model.matching(decoderLayers: layout.layers, kvHeads: layout.kvHeads)
            let hint = found.map { "the Cohere Transcribe \($0.rawValue) export" } ?? "no known export"
            throw CohereAsrError.modelNotFound(
                "Decoder at \(decoderURL.path) has \(layout.layers) layers and \(layout.kvHeads) KV heads: "
                    + "\(hint), not \(model.rawValue) (\(expected.layers) layers, \(expected.kvHeads) KV heads). "
                    + "Pass `model:` for the checkpoint these files were exported from.")
        }
        pipelineLogger.info(
            "Decoder \(decoderVariant) (\(model.rawValue)): \(layout.layers) layers, "
                + "\(layout.kvHeads) KV heads x \(layout.headDim), \(cacheLength)-slot KV cache")

        var crossKV: MLModel?
        if decoderVariant.takesCrossKV {
            pipelineLogger.info(
                "Loading cross-attention K/V model from \(crossKVURL.path) (\(describe(units.decoder)))")
            let loaded = try await MLModel.load(contentsOf: crossKVURL, configuration: decoderConfig)
            let outputs = loaded.modelDescription.outputDescriptionsByName
            let inputs = decoder.modelDescription.inputDescriptionsByName
            for name in Self.crossKVNames(layers: layout.layers) where outputs[name] == nil || inputs[name] == nil {
                throw CohereAsrError.modelNotFound(
                    "\(crossKVURL.lastPathComponent) and \(decoderURL.lastPathComponent) don't both carry "
                        + "\(name) for a \(layout.layers)-layer decoder; re-download the 2.0 model files.")
            }
            crossKV = loaded
        }

        let vocab = try loadVocabulary(vocabDir: vocabDir)

        var alignment: AlignmentModels?
        if haveAlignment {
            guard encoder.modelDescription.outputDescriptionsByName["word_timestamp_states"] != nil,
                encoder.modelDescription.outputDescriptionsByName["word_boundary_states"] != nil
            else {
                throw CohereAsrError.modelNotFound(
                    "Encoder at \(encoderURL.path) lacks the word_timestamp_states / word_boundary_states "
                        + "outputs the word timestamp heads read; re-download the 2.0 model files.")
            }
            let headConfig = MLModelConfiguration()
            headConfig.computeUnits = alignmentComputeUnits
            pipelineLogger.info(
                "Loading word timestamp heads from \(headURL.path) (\(describe(alignmentComputeUnits)))")
            let head = try await MLModel.load(contentsOf: headURL, configuration: headConfig)
            guard
                let logitsShape = head.modelDescription.outputDescriptionsByName["word_timestamp_logits"]?
                    .multiArrayConstraint?.shape, logitsShape.count == 3
            else {
                throw CohereAsrError.modelNotFound(
                    "Alignment head at \(headURL.path) declares no [1, frames, classes] word_timestamp_logits output.")
            }
            let tokenizer = try CohereAlignmentTokenizer.load(from: alignmentTokenizerURL)
            let vocabSize = logitsShape[2].intValue
            guard tokenizer.blankId < vocabSize else {
                throw CohereAsrError.modelNotFound(
                    "Alignment tokenizer blank id \(tokenizer.blankId) is outside the head's \(vocabSize) classes.")
            }
            alignment = AlignmentModels(
                head: head, tokenizer: tokenizer, vocabSize: vocabSize, computeUnits: alignmentComputeUnits)
        }

        return LoadedModels(
            encoder: encoder,
            decoder: decoder,
            vocabulary: vocab,
            decoderVariant: decoderVariant,
            cacheLength: cacheLength,
            cacheDataType: cacheDataType,
            encoderComputeUnits: units.encoder,
            decoderComputeUnits: units.decoder,
            model: model,
            numDecoderLayers: layout.layers,
            numKVHeads: layout.kvHeads,
            headDim: layout.headDim,
            alignment: alignment,
            crossKV: crossKV)
    }

    /// The v5 decoder's per-layer cross-attention inputs, `cohere_cross_kv`'s outputs:
    /// `cross_k_0`, `cross_v_0`, `cross_k_1`, … (#1237).
    static func crossKVNames(layers: Int) -> [String] {
        (0..<layers).flatMap { ["cross_k_\($0)", "cross_v_\($0)"] }
    }

    /// Layer count, KV heads and head dimension of a cache-external decoder:
    /// one `k_cache_N` / `v_cache_N` input pair per layer, heads on dimension
    /// 1 and head dimension on dimension 3 of `k_cache_0`. Read from the model
    /// so the 8-layer 8-head 03-2026 decoder and the 4-layer 4-KV-head 2.0
    /// Nano decoder run through one loop.
    static func probeDecoderLayout(
        decoder: MLModel, path: String
    ) throws -> (layers: Int, kvHeads: Int, headDim: Int) {
        let inputs = decoder.modelDescription.inputDescriptionsByName
        let layers = Self.decoderLayerCount(inputNames: Array(inputs.keys))
        guard layers > 0 else {
            throw CohereAsrError.decodingFailed(
                "Decoder at \(path) declares no k_cache_N/v_cache_N input pairs.")
        }
        guard let kDesc = inputs["k_cache_0"], let kConstraint = kDesc.multiArrayConstraint,
            kConstraint.shape.count == 4
        else {
            throw CohereAsrError.decodingFailed(
                "Decoder at \(path) is not cache-external (missing rank-4 k_cache_0).")
        }
        let kvHeads = Self.maxExtent(of: kConstraint, dimension: 1)
        let headDim = Self.maxExtent(of: kConstraint, dimension: 3)
        guard kvHeads > 0, headDim > 0 else {
            throw CohereAsrError.decodingFailed(
                "Decoder at \(path) declares an empty KV head layout (k_cache_0 shape \(kConstraint.shape)).")
        }
        return (layers, kvHeads, headDim)
    }

    /// Number of consecutive layers `0..<n` that have both a `k_cache_N` and
    /// a `v_cache_N` input.
    static func decoderLayerCount(inputNames: [String]) -> Int {
        let names = Set(inputNames)
        var n = 0
        while names.contains("k_cache_\(n)"), names.contains("v_cache_\(n)") { n += 1 }
        return n
    }

    /// Per-model compute units for `loadModels`: the per-model value wins,
    /// then the shared value, then the model's default.
    static func resolveComputeUnits(
        shared: MLComputeUnits?, encoder: MLComputeUnits?, decoder: MLComputeUnits?
    ) -> (encoder: MLComputeUnits, decoder: MLComputeUnits) {
        return (
            encoder: encoder ?? shared ?? defaultEncoderComputeUnits,
            decoder: decoder ?? shared ?? defaultDecoderComputeUnits
        )
    }

    /// Log label for a compute-unit choice.
    public static func describe(_ units: MLComputeUnits) -> String {
        switch units {
        case .cpuOnly: return "cpu-only"
        case .cpuAndGPU: return "cpu-gpu"
        case .cpuAndNeuralEngine: return "cpu-ane"
        case .all: return "all"
        @unknown default: return "unknown"
        }
    }

    /// Read the KV-cache length from the decoder's `k_cache_0` input shape
    /// (`[1, heads, slots, headDim]`) instead of assuming a constant, so the
    /// 108-slot and 256-slot exports load through the same path. Static
    /// variants must declare a matching `[1, 1, 1, slots]` `attention_mask`.
    static func probeCacheLength(
        decoder: MLModel, variant: DecoderVariant, path: String
    ) throws -> Int {
        let inputs = decoder.modelDescription.inputDescriptionsByName
        guard let kDesc = inputs["k_cache_0"], kDesc.type == .multiArray,
            let kConstraint = kDesc.multiArrayConstraint, kConstraint.shape.count == 4
        else {
            throw CohereAsrError.decodingFailed(
                "Decoder at \(path) is not cache-external (missing rank-4 k_cache_0).")
        }
        let slots = Self.maxExtent(of: kConstraint, dimension: 2)
        guard slots > 0 else {
            throw CohereAsrError.decodingFailed(
                "Decoder at \(path) declares an empty KV cache (k_cache_0 shape \(kConstraint.shape)).")
        }
        if variant.usesStaticSelfMask {
            guard let mDesc = inputs["attention_mask"], mDesc.type == .multiArray,
                let mConstraint = mDesc.multiArrayConstraint, !mConstraint.shape.isEmpty,
                Self.maxExtent(of: mConstraint, dimension: mConstraint.shape.count - 1) == slots
            else {
                throw CohereAsrError.decodingFailed(
                    "Decoder at \(path): static attention_mask length does not match the "
                        + "\(slots)-slot KV cache (variant \(variant)).")
            }
        }
        return slots
    }

    /// Largest size an input can take along `dimension`: the declared size for
    /// a fixed shape, the upper bound of a range, or the widest enumerated
    /// shape. The shipped exports are fixed-shape; the fallback keeps a
    /// flexible export from reporting its (small) default shape as capacity.
    static func maxExtent(of constraint: MLMultiArrayConstraint, dimension: Int) -> Int {
        return maxExtent(
            shape: constraint.shape,
            shapeConstraint: constraint.shapeConstraint,
            dimension: dimension)
    }

    static func maxExtent(
        shape: [NSNumber], shapeConstraint: MLMultiArrayShapeConstraint?, dimension: Int
    ) -> Int {
        guard dimension >= 0, dimension < shape.count else { return 0 }
        guard let shapeConstraint else { return shape[dimension].intValue }
        switch shapeConstraint.type {
        case .range:
            let ranges = shapeConstraint.sizeRangeForDimension
            guard dimension < ranges.count else { return shape[dimension].intValue }
            let range = ranges[dimension].rangeValue
            return range.location + range.length - 1
        case .enumerated:
            let widest = shapeConstraint.enumeratedShapes.compactMap { shape -> Int? in
                dimension < shape.count ? shape[dimension].intValue : nil
            }.max()
            return widest ?? shape[dimension].intValue
        case .unspecified:
            return shape[dimension].intValue
        @unknown default:
            return shape[dimension].intValue
        }
    }

    private static func loadVocabulary(vocabDir: URL) throws -> [Int: String] {
        let vocabURL = vocabDir.appendingPathComponent("vocab.json")
        let data = try Data(contentsOf: vocabURL)
        let json = try JSONSerialization.jsonObject(with: data)
        guard let dict = json as? [String: String] else {
            throw CohereAsrError.modelNotFound("Invalid vocab.json format")
        }
        var vocab: [Int: String] = [:]
        vocab.reserveCapacity(dict.count)
        for (key, value) in dict {
            if let tokenId = Int(key) { vocab[tokenId] = value }
        }
        pipelineLogger.info("Loaded vocabulary with \(vocab.count) tokens")
        return vocab
    }

    // MARK: Transcribe

    public struct TranscriptionResult: Sendable {
        public let text: String
        public let tokenIds: [Int]
        /// Encoder time summed over the windows of this call. With
        /// `transcribeLong(maxConcurrency:)` above 1 the windows overlap in
        /// time, so this and `decoderSeconds` can exceed `totalSeconds`.
        public let encoderSeconds: Double
        public let decoderSeconds: Double
        public let totalSeconds: Double
        /// Number of 35 s windows whose decode loop exhausted the token
        /// budget without emitting EOS. Non-zero means the tail of those
        /// windows was dropped; the budget is `maxNewTokens` or, by default,
        /// the decoder's cache length minus the prompt.
        public let cappedWindows: Int
        /// Word times on the input audio's clock from Cohere Transcribe 2.0's
        /// word timestamp heads (`LoadedModels.alignment`): one entry per
        /// word of `text` that has CTC labels (punctuation-only words have
        /// none), in text order; one per decoder piece for Japanese and
        /// Chinese, as upstream. `nil` when the heads are not loaded. Over
        /// several `transcribeLong` windows the lists are cut where the text
        /// is, so they follow `text` word for word.
        public let wordTimings: [WordTiming]?
        /// The same timings as `TokenTiming`s for callers that consume
        /// Parakeet's: `token` is the word with a leading `▁` (so
        /// `buildWordTimings` returns `wordTimings`), `tokenId` is -1 (a word
        /// spans several decoder tokens) and `confidence` the mean CTC
        /// posterior of the word's labels along the alignment path.
        public let tokenTimings: [TokenTiming]?
        /// What the aligner could not do, when anything: words left untimed
        /// because a window held too few frames, or a word boundary placement
        /// that fell back to the 80 ms CTC times. `nil` when all went well.
        public let alignmentError: String?
        /// Time in the word timestamp heads and the host alignment, summed
        /// over the windows (0 without heads).
        public let alignmentSeconds: Double

        public init(
            text: String,
            tokenIds: [Int],
            encoderSeconds: Double,
            decoderSeconds: Double,
            totalSeconds: Double,
            cappedWindows: Int,
            wordTimings: [WordTiming]? = nil,
            tokenTimings: [TokenTiming]? = nil,
            alignmentError: String? = nil,
            alignmentSeconds: Double = 0
        ) {
            self.text = text
            self.tokenIds = tokenIds
            self.encoderSeconds = encoderSeconds
            self.decoderSeconds = decoderSeconds
            self.totalSeconds = totalSeconds
            self.cappedWindows = cappedWindows
            self.wordTimings = wordTimings
            self.tokenTimings = tokenTimings
            self.alignmentError = alignmentError
            self.alignmentSeconds = alignmentSeconds
        }
    }

    /// Output-token budget for one window: the caller's `maxNewTokens` if
    /// given, otherwise everything the KV cache can hold. The decode loop
    /// runs at most `cacheLength` steps (one cache slot each); the last
    /// prompt step already yields the first output, so the prompt costs
    /// `promptCount - 1` steps and the capacity is `cacheLength - promptCount + 1`:
    /// with the 10-token 03-2026 prompt 99 on a 108-slot cache and 247 on 256,
    /// with the 6-token 2.0 prompt 103 and 251. Either way the budget never
    /// exceeds the cache.
    static func resolveMaxNewTokens(
        requested: Int?, cacheLength: Int, promptCount: Int
    ) -> Int {
        let capacity = max(0, cacheLength - promptCount + 1)
        guard let requested = requested else { return capacity }
        return max(0, min(requested, capacity))
    }

    /// Decode steps needed to emit `maxNewTokens` outputs after a
    /// `promptCount`-token prompt, bounded by the cache. Outputs start at step
    /// `promptCount - 1`, so `steps - (promptCount - 1)` tokens come out.
    static func decodeStepCount(maxNewTokens: Int, promptCount: Int, cacheLength: Int) -> Int {
        return max(0, min(maxNewTokens + promptCount - 1, cacheLength))
    }

    /// Everything a window decode needs besides its audio, resolved once per call
    /// so serial and concurrent windows run with identical settings.
    struct WindowSettings: Sendable, Hashable {
        let prompt: [Int]
        let budget: Int
        let repetitionPenalty: Float
        let noRepeatNgram: Int
        /// The named language, or `nil` for detection; the aligner times
        /// Japanese and Chinese per decoder piece, and guesses from the text
        /// when the language was detected.
        let language: CohereAsrConfig.Language?

        init(
            models: LoadedModels,
            language: CohereAsrConfig.Language?,
            transcriptMode: CohereAsrConfig.TranscriptMode,
            maxNewTokens: Int?,
            repetitionPenalty: Float?,
            noRepeatNgram: Int?
        ) throws {
            self.language = language
            prompt = try models.model.promptSequence(language: language, mode: transcriptMode)
            budget = CoherePipeline.resolveMaxNewTokens(
                requested: maxNewTokens, cacheLength: models.cacheLength, promptCount: prompt.count)
            self.repetitionPenalty = repetitionPenalty ?? models.model.defaultRepetitionPenalty
            self.noRepeatNgram = noRepeatNgram ?? models.model.defaultNoRepeatNgram
            guard self.repetitionPenalty > 0 else {
                throw CohereAsrError.invalidInput(
                    "repetitionPenalty must be positive (1.0 disables it), got \(self.repetitionPenalty)")
            }
        }
    }

    /// Transcribe up to 35 s of 16 kHz mono audio in one window.
    ///
    /// Omitting `language` means English on every model. Pass `nil` to let
    /// Cohere Transcribe 2.0 detect the language (`<|unklang|>`, the upstream
    /// default); 03-2026 does not support detection and throws on `nil`.
    /// `transcriptMode` picks verbatim or clean output on 2.0 and is ignored
    /// by 03-2026. `repetitionPenalty` / `noRepeatNgram` default to the
    /// model's values (`CohereAsrConfig.Model.defaultRepetitionPenalty`,
    /// `defaultNoRepeatNgram`): the 03-2026 anti-loop filters, none for 2.0.
    public func transcribe(
        audio: [Float],
        models: LoadedModels,
        language: CohereAsrConfig.Language? = .english,
        transcriptMode: CohereAsrConfig.TranscriptMode = .verbatim,
        maxNewTokens: Int? = nil,
        repetitionPenalty: Float? = nil,
        noRepeatNgram: Int? = nil
    ) async throws -> TranscriptionResult {
        let settings = try WindowSettings(
            models: models, language: language, transcriptMode: transcriptMode,
            maxNewTokens: maxNewTokens, repetitionPenalty: repetitionPenalty, noRepeatNgram: noRepeatNgram)
        return try await Self.transcribeWindow(
            audio: audio, models: models, settings: settings, melConfig: melExtractor.config, label: nil
        ).result
    }

    /// One window's result plus, for `transcribeLong`'s stitching, which
    /// decoder tokens each timed word covers (see `stitchWindows`).
    struct WindowOutput: Sendable {
        let result: TranscriptionResult
        /// Token index ranges (into `result.tokenIds`) of the words that
        /// have timings, in order; empty without heads.
        let timedWordTokenRanges: [Range<Int>]

        /// This window answered from a `CohereWindowReuseContext`: the same
        /// text, tokens, word times and `cappedWindows`, with no model time.
        func reused(totalSeconds: Double) -> WindowOutput {
            WindowOutput(
                result: TranscriptionResult(
                    text: result.text,
                    tokenIds: result.tokenIds,
                    encoderSeconds: 0,
                    decoderSeconds: 0,
                    totalSeconds: totalSeconds,
                    cappedWindows: result.cappedWindows,
                    wordTimings: result.wordTimings,
                    tokenTimings: result.tokenTimings,
                    alignmentError: result.alignmentError,
                    alignmentSeconds: 0),
                timedWordTokenRanges: timedWordTokenRanges)
        }
    }

    /// Mel → encoder → cache-external decode → detokenize for one window of at
    /// most 35 s. `transcribe` and every `transcribeLong` window, serial or
    /// concurrent, go through here so they throw and log the same way. The
    /// mel extractor is built per call from `melConfig` (the actor's own
    /// instance cannot leave the actor; building one costs well under a
    /// millisecond), so windows can run concurrently.
    private static func transcribeWindow(
        audio: [Float],
        models: LoadedModels,
        settings: WindowSettings,
        melConfig: CohereMelSpectrogram.Config,
        label: String?,
        timeOffset: Double = 0
    ) async throws -> WindowOutput {
        let total0 = CFAbsoluteTimeGetCurrent()

        // 1) Mel spectrogram + pad to 3500
        let melOut = CohereMelSpectrogram(config: melConfig).compute(audio: audio)
        let (paddedMel, featureLength) = CohereMelSpectrogram.padOrTruncate(
            mel: melOut.mel, validFrames: melOut.validFrames, fixedFrames: 3_500)
        guard featureLength > 0 else {
            throw CohereAsrError.invalidInput("Audio too short to extract mel features")
        }

        // 2) Encoder
        let enc0 = CFAbsoluteTimeGetCurrent()
        let encoded = try await runEncoder(
            paddedMel: paddedMel, featureLength: featureLength, encoder: models.encoder,
            model: models.model, keepAlignmentInputs: models.alignment != nil)
        let encoderHidden = encoded.hidden
        let encoderValid = encoded.encoderValidFrames
        let encoderSecs = CFAbsoluteTimeGetCurrent() - enc0

        // 3) Cache-external decode
        let dec0 = CFAbsoluteTimeGetCurrent()
        let decoded = try await decodeCacheExternal(
            encoderHidden: encoderHidden,
            encoderValidFrames: encoderValid,
            prompt: settings.prompt,
            maxNewTokens: settings.budget,
            repetitionPenalty: settings.repetitionPenalty,
            noRepeatNgram: settings.noRepeatNgram,
            decoder: models.decoder,
            numLayers: models.numDecoderLayers,
            kvHeads: models.numKVHeads,
            headDim: models.headDim,
            cacheLength: models.cacheLength,
            cacheDType: models.cacheDataType,
            useStaticSelfMask: models.decoderVariant.usesStaticSelfMask,
            crossKV: models.crossKV)
        let decoderSecs = CFAbsoluteTimeGetCurrent() - dec0
        let prefix = label.map { "\($0): " } ?? ""
        if decoded.hitCap {
            pipelineLogger.warning(
                "\(prefix)Window hit the \(settings.budget)-token decode cap without EOS "
                    + "(\(models.cacheLength)-slot cache); trailing speech in this window was dropped.")
        }
        if let label {
            pipelineLogger.debug(
                "\(label): \(decoded.tokens.count) tokens, "
                    + "encoder \(String(format: "%.2f", encoderSecs))s, "
                    + "decoder \(String(format: "%.2f", decoderSecs))s"
                    + (decoded.hitCap ? ", hit cap" : ""))
        }

        // 4) Detokenize
        let text = convertTokensToText(decoded.tokens, vocabulary: models.vocabulary)

        // 5) Word timestamps
        var wordTimings: [WordTiming]?
        var tokenTimings: [TokenTiming]?
        var alignmentError: String?
        var alignmentSecs: Double = 0
        var timedRanges: [Range<Int>] = []
        if let alignment = models.alignment, let inputs = encoded.alignmentInputs {
            let align0 = CFAbsoluteTimeGetCurrent()
            let aligned = try autoreleasepool {
                try alignWords(
                    tokenIds: decoded.tokens, text: text, alignment: alignment, inputs: inputs,
                    featureLength: featureLength, vocabulary: models.vocabulary, language: settings.language,
                    timeOffset: timeOffset, audio: audio, hopLength: melConfig.hopLength)
            }
            alignmentSecs = CFAbsoluteTimeGetCurrent() - align0
            wordTimings = aligned.result.wordTimings
            tokenTimings = aligned.result.tokenTimings
            alignmentError = aligned.result.alignmentError
            timedRanges = aligned.timedWordTokenRanges
            if let alignmentError {
                pipelineLogger.warning("\(prefix)Word timestamps: \(alignmentError)")
            }
        }

        let result = TranscriptionResult(
            text: text,
            tokenIds: decoded.tokens,
            encoderSeconds: encoderSecs,
            decoderSeconds: decoderSecs,
            totalSeconds: CFAbsoluteTimeGetCurrent() - total0,
            cappedWindows: decoded.hitCap ? 1 : 0,
            wordTimings: wordTimings,
            tokenTimings: tokenTimings,
            alignmentError: alignmentError,
            alignmentSeconds: alignmentSecs)
        return WindowOutput(result: result, timedWordTokenRanges: timedRanges)
    }

    /// `transcribeWindow` for the window of `audio` that starts `start`
    /// samples into the recording, through the caller's reuse cache: a window
    /// decoded earlier with the same audio, start, models and settings comes
    /// back without inference (`WindowOutput.reused`).
    private static func reusableWindow(
        audio: [Float],
        start: Int,
        models: LoadedModels,
        settings: WindowSettings,
        melConfig: CohereMelSpectrogram.Config,
        label: String?,
        timeOffset: Double,
        reuse: CohereWindowReuseCache?
    ) async throws -> WindowOutput {
        guard let reuse else {
            return try await transcribeWindow(
                audio: audio, models: models, settings: settings, melConfig: melConfig, label: label,
                timeOffset: timeOffset)
        }
        let lookup0 = CFAbsoluteTimeGetCurrent()
        let key = CohereWindowReuseCache.Key(
            models: models, samples: audio, start: start, settings: settings, mel: melConfig)
        if let output = await reuse.output(for: key) {
            try Task.checkCancellation()
            return output.reused(totalSeconds: CFAbsoluteTimeGetCurrent() - lookup0)
        }
        let output = try await transcribeWindow(
            audio: audio, models: models, settings: settings, melConfig: melConfig, label: label,
            timeOffset: timeOffset)
        await reuse.store(output, for: key)
        return output
    }

    // MARK: Long-form (sliding-window over the 35 s single-chunk encoder)

    /// How `transcribeLong` cuts audio longer than one 35 s encoder window.
    /// Audio that fits one window is decoded as one window whatever the mode.
    public enum ChunkingMode: Sendable, Equatable {
        /// `.pauseAligned()` for a named language written without spaces
        /// (Japanese, Chinese), `.sliding` for everything else, including a
        /// detected language. The default.
        case automatic
        /// 35 s windows every 30 s, stitched at the longest common token run
        /// inside the 5 s overlap (upstream `overlap_chunk_second: 5`).
        case sliding
        /// Non-overlapping chunks of at most `maxSeconds` (clamped to 5...35),
        /// each ending at the quietest 100 ms of the `searchSeconds` before
        /// that limit (clamped to 1...maxSeconds/2). The defaults are the
        /// values the Japanese/Chinese path was measured with in #1140. Long
        /// multi-speaker recordings whose seams the sliding merge gets wrong
        /// are the other use.
        case pauseAligned(
            maxSeconds: Float = CohereAsrConfig.pauseChunkSeconds,
            searchSeconds: Float = CohereAsrConfig.pauseSearchSeconds)
    }

    /// Whether every sample stays below `peakThreshold` (default `1e-3`,
    /// -60 dBFS). A peak gate rather than window RMS, so a brief quiet
    /// utterance inside an otherwise silent window keeps the window.
    public static func isEffectivelySilent(
        _ samples: ArraySlice<Float>, peakThreshold: Float = 1e-3
    ) -> Bool {
        guard !samples.isEmpty else { return true }
        var peak: Float = 0
        samples.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            vDSP_maxmgv(base, 1, &peak, vDSP_Length(buf.count))
        }
        return peak < peakThreshold
    }

    /// Pause-chunk geometry for `mode` and `language`, in samples after the
    /// clamps; `nil` means sliding windows.
    static func pauseGeometry(
        for mode: ChunkingMode, language: CohereAsrConfig.Language?,
        sampleRate: Int = CohereAsrConfig.sampleRate
    ) -> (maxSamples: Int, searchSamples: Int)? {
        switch mode {
        case .automatic:
            guard let language, language.writesWithoutSpaces else { return nil }
            return pauseGeometry(for: .pauseAligned(), language: language, sampleRate: sampleRate)
        case .sliding:
            return nil
        case .pauseAligned(let maxSeconds, let searchSeconds):
            let maxS = min(max(5.0, maxSeconds), CohereAsrConfig.maxAudioSeconds)
            let searchS = min(max(1.0, searchSeconds), maxS * 0.5)
            return (Int(maxS * Float(sampleRate)), Int(searchS * Float(sampleRate)))
        }
    }

    /// `windowSamples`-long windows every `hopSamples` over `count` samples.
    /// A final window that would hold nothing but the previous window's
    /// overlap is dropped.
    static func slidingWindowRanges(count: Int, windowSamples: Int, hopSamples: Int) -> [Range<Int>] {
        var ranges: [Range<Int>] = []
        var start = 0
        while start < count {
            let end = min(start + windowSamples, count)
            if !ranges.isEmpty, end - start <= windowSamples - hopSamples { break }
            ranges.append(start..<end)
            if end >= count { break }
            start += hopSamples
        }
        return ranges
    }

    /// Join per-window token streams in order. Windows that share audio are
    /// merged at the longest common token run in the overlap
    /// (`mergeTokenStreams`); windows that do not (pause chunks, or sliding
    /// windows separated by a skipped silent window) are concatenated, since
    /// the merge heuristic would otherwise cut speech at a chance repeat.
    static func stitchTokens(_ windows: [(range: Range<Int>, tokens: [Int])]) -> [Int] {
        var out: [Int] = []
        var previousEnd: Int?
        for window in windows {
            if let previousEnd, previousEnd > window.range.lowerBound {
                out = mergeTokenStreams(prefix: out, suffix: window.tokens)
            } else {
                out += window.tokens
            }
            previousEnd = window.range.upperBound
        }
        return out
    }

    struct StitchedWindows {
        let tokens: [Int]
        let wordTimings: [WordTiming]
        let tokenTimings: [TokenTiming]
    }

    /// `stitchTokens` for whole windows: the token streams are joined as
    /// there, and the windows' word timings are cut at the same places, so
    /// the stitched timings follow the stitched text word for word. At a
    /// merged seam the prefix keeps the words that end before its cut and the
    /// suffix drops the words that start before its cut, the same tokens the
    /// text drops. A word the cut splits keeps the prefix's timing and takes
    /// its text from the merged tokens (the prefix's head pieces and the
    /// suffix's tail pieces), as the stitched text spells it.
    static func stitchWindows(
        _ windows: [(range: Range<Int>, output: WindowOutput)], vocabulary: [Int: String]
    ) -> StitchedWindows {
        var tokens: [Int] = []
        var wordTimings: [WordTiming] = []
        var tokenTimings: [TokenTiming] = []
        // Token range, in `tokens`, of each kept timing's word: the prefix cut
        // needs to know which timings fall in the dropped tail.
        var timingRanges: [Range<Int>] = []
        var previousEnd: Int?
        for window in windows {
            let result = window.output.result
            let ranges = window.output.timedWordTokenRanges
            let words = result.wordTimings ?? []
            let wordTokens = result.tokenTimings ?? []
            let count = min(ranges.count, words.count, wordTokens.count)
            var firstKept = 0
            var base = tokens.count
            if let previousEnd, previousEnd > window.range.lowerBound {
                let merge = mergeTokenStreamsWithCut(prefix: tokens, suffix: result.tokenIds)
                // Drop the timings whose word lies entirely in the dropped prefix tail.
                let keepBelow = merge.prefixKept
                while let last = timingRanges.last, last.lowerBound >= keepBelow {
                    timingRanges.removeLast()
                    wordTimings.removeLast()
                    tokenTimings.removeLast()
                }
                // Skip the suffix words that start before its cut.
                while firstKept < count, ranges[firstKept].lowerBound < merge.suffixSkipped { firstKept += 1 }
                tokens = merge.tokens
                base = merge.prefixKept - merge.suffixSkipped
                // A word split by the cut: respell it from the merged tokens.
                if let last = timingRanges.last, last.upperBound > keepBelow {
                    var end = keepBelow
                    if firstKept > 0, ranges[firstKept - 1].upperBound > merge.suffixSkipped {
                        end += ranges[firstKept - 1].upperBound - merge.suffixSkipped
                    }
                    let spelled = convertTokensToText(Array(tokens[last.lowerBound..<end]), vocabulary: vocabulary)
                    let old = wordTimings[wordTimings.count - 1]
                    let oldToken = tokenTimings[tokenTimings.count - 1]
                    wordTimings[wordTimings.count - 1] = WordTiming(
                        word: spelled, startTime: old.startTime, endTime: old.endTime)
                    tokenTimings[tokenTimings.count - 1] = TokenTiming(
                        token: CohereAlignmentTokenizer.defaultWordStartToken + spelled, tokenId: oldToken.tokenId,
                        startTime: oldToken.startTime, endTime: oldToken.endTime, confidence: oldToken.confidence)
                    timingRanges[timingRanges.count - 1] = last.lowerBound..<end
                }
            } else {
                tokens += result.tokenIds
            }
            for i in firstKept..<count {
                wordTimings.append(words[i])
                tokenTimings.append(wordTokens[i])
                timingRanges.append((base + ranges[i].lowerBound)..<(base + ranges[i].upperBound))
            }
            previousEnd = window.range.upperBound
        }
        return StitchedWindows(tokens: tokens, wordTimings: wordTimings, tokenTimings: tokenTimings)
    }

    /// Whether `text` reads as a script written without spaces: it has
    /// Han, Hiragana or Katakana characters and no internal whitespace.
    static func looksSpaceless(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.rangeOfCharacter(from: .whitespacesAndNewlines) == nil else { return false }
        return trimmed.unicodeScalars.contains { scalar in
            switch scalar.value {
            case 0x3040...0x30FF, 0x3400...0x4DBF, 0x4E00...0x9FFF, 0xF900...0xFAFF, 0xFF66...0xFF9F:
                return true
            default:
                return false
            }
        }
    }

    /// Transcribe arbitrary-length audio.
    ///
    /// Audio that fits one 35 s encoder window is decoded as one window and
    /// is byte-identical to `transcribe()`, whatever `chunking` says. Longer
    /// audio is cut per `chunking`: by default 35 s windows every 30 s whose
    /// 5 s overlap is stitched at the longest common token run (upstream
    /// `overlap_chunk_second: 5`), or, for a named Japanese or Chinese,
    /// non-overlapping chunks of at most 20 s that end at pauses, because the
    /// sliding window loses whole sentences there (#1140). Each window gets
    /// its own encoder pass (fixed `[1, 128, 3500]` mel) and a fresh decoder
    /// cache.
    ///
    /// `skipSilentWindows` drops windows whose peak stays below -60 dBFS
    /// (`isEffectivelySilent`) before they reach the encoder; neighbours of a
    /// skipped window are concatenated, not merged. `maxConcurrency` runs that
    /// many windows at once through the shared encoder and decoder; with
    /// values above 1 the `encoderSeconds` / `decoderSeconds` sums cover
    /// overlapping time and can exceed `totalSeconds`.
    ///
    /// Text: pause chunks of a language written without spaces (named, or
    /// detected when every chunk reads as Han or kana) are joined directly;
    /// otherwise the stitched tokens are detokenized.
    ///
    /// `reuse` is for repeated calls on one growing recording: windows decoded
    /// earlier through the same context, with byte-identical audio at the same
    /// start and the same models and settings, are not decoded again (see
    /// ``CohereWindowReuseContext``). `nil`, the default, decodes every window.
    public func transcribeLong(
        audio: [Float],
        models: LoadedModels,
        language: CohereAsrConfig.Language? = .english,
        transcriptMode: CohereAsrConfig.TranscriptMode = .verbatim,
        maxNewTokens: Int? = nil,
        repetitionPenalty: Float? = nil,
        noRepeatNgram: Int? = nil,
        chunking: ChunkingMode = .automatic,
        skipSilentWindows: Bool = false,
        maxConcurrency: Int = 1,
        reuse: CohereWindowReuseContext? = nil
    ) async throws -> TranscriptionResult {
        let total0 = CFAbsoluteTimeGetCurrent()
        let settings = try WindowSettings(
            models: models, language: language, transcriptMode: transcriptMode,
            maxNewTokens: maxNewTokens, repetitionPenalty: repetitionPenalty, noRepeatNgram: noRepeatNgram)

        let sr = CohereAsrConfig.sampleRate
        let windowSamples = Int(CohereAsrConfig.maxAudioSeconds) * sr
        let hopSamples = Int(CohereAsrConfig.chunkHopSeconds) * sr

        // One window is one window, whatever the mode. Through `reuse` it is
        // also the first window of the recording's later, longer calls.
        if audio.count <= windowSamples {
            if skipSilentWindows, Self.isEffectivelySilent(audio[...]) {
                return Self.emptyResult(since: total0)
            }
            return try await Self.reusableWindow(
                audio: audio, start: 0, models: models, settings: settings, melConfig: melExtractor.config,
                label: nil, timeOffset: 0, reuse: reuse?.cache
            ).result
        }

        // Language detection (`nil`) cannot tell a spaceless script apart, so
        // detected Japanese/Chinese takes the sliding window under
        // `.automatic`; name the language, or pass `.pauseAligned()`.
        if language == nil, chunking == .automatic {
            pipelineLogger.info(
                "Long audio with language detection uses the 35 s sliding window; "
                    + "pass .japanese or .chinese, or chunking: .pauseAligned(), for pause-aligned chunks (#1140).")
        }

        let pause = Self.pauseGeometry(for: chunking, language: language)
        var ranges: [Range<Int>]
        if let pause {
            ranges = Self.pauseAlignedChunks(
                audio,
                maxChunkSamples: pause.maxSamples,
                searchSamples: pause.searchSamples,
                windowSamples: CohereAsrConfig.pauseEnergyWindowSamples)
        } else {
            ranges = Self.slidingWindowRanges(count: audio.count, windowSamples: windowSamples, hopSamples: hopSamples)
        }
        if skipSilentWindows {
            let kept = ranges.filter { !Self.isEffectivelySilent(audio[$0]) }
            if kept.count < ranges.count {
                pipelineLogger.info("Skipped \(ranges.count - kept.count) silent window(s) of \(ranges.count).")
            }
            ranges = kept
            if ranges.isEmpty { return Self.emptyResult(since: total0) }
        }

        let windows = try await Self.decodeWindows(
            ranges, of: audio, models: models, settings: settings,
            melConfig: melExtractor.config, maxConcurrency: maxConcurrency, reuse: reuse?.cache)

        var encoderSecs: Double = 0
        var decoderSecs: Double = 0
        var alignmentSecs: Double = 0
        var cappedWindows = 0
        var alignmentErrors: [String] = []
        for (index, window) in windows.enumerated() {
            encoderSecs += window.output.result.encoderSeconds
            decoderSecs += window.output.result.decoderSeconds
            alignmentSecs += window.output.result.alignmentSeconds
            cappedWindows += window.output.result.cappedWindows
            if let error = window.output.result.alignmentError {
                alignmentErrors.append("window \(index): \(error)")
            }
        }
        let stitched = Self.stitchWindows(windows.map { ($0.range, $0.output) }, vocabulary: models.vocabulary)
        let tokens = stitched.tokens

        let text: String
        let texts = windows.map { $0.output.result.text.trimmingCharacters(in: .whitespacesAndNewlines) }
        let spaceless = language?.writesWithoutSpaces ?? texts.filter { !$0.isEmpty }.allSatisfy(Self.looksSpaceless)
        if pause != nil, spaceless {
            // The SentencePiece `▁` that opens each chunk would otherwise turn
            // into a space inside a script that has none.
            text = texts.filter { !$0.isEmpty }.joined()
        } else {
            text = Self.convertTokensToText(tokens, vocabulary: models.vocabulary)
        }

        return TranscriptionResult(
            text: text,
            tokenIds: tokens,
            encoderSeconds: encoderSecs,
            decoderSeconds: decoderSecs,
            totalSeconds: CFAbsoluteTimeGetCurrent() - total0,
            cappedWindows: cappedWindows,
            wordTimings: models.alignment == nil ? nil : stitched.wordTimings,
            tokenTimings: models.alignment == nil ? nil : stitched.tokenTimings,
            alignmentError: alignmentErrors.isEmpty ? nil : alignmentErrors.joined(separator: " "),
            alignmentSeconds: alignmentSecs)
    }

    private static func emptyResult(since start: CFAbsoluteTime) -> TranscriptionResult {
        TranscriptionResult(
            text: "", tokenIds: [], encoderSeconds: 0, decoderSeconds: 0,
            totalSeconds: CFAbsoluteTimeGetCurrent() - start, cappedWindows: 0)
    }

    /// Decode `ranges` of `audio` through `transcribeWindow`, at most
    /// `maxConcurrency` at a time, returning the results in range order. Mel
    /// runs inside each task alongside the other windows' encoder and decoder
    /// work. An error in one window cancels the rest; so does cancelling the
    /// calling task. Windows found in `reuse` are not decoded again.
    private static func decodeWindows(
        _ ranges: [Range<Int>],
        of audio: [Float],
        models: LoadedModels,
        settings: WindowSettings,
        melConfig: CohereMelSpectrogram.Config,
        maxConcurrency: Int,
        reuse: CohereWindowReuseCache?
    ) async throws -> [(range: Range<Int>, output: WindowOutput)] {
        let width = max(1, min(maxConcurrency, ranges.count))
        let sr = Double(CohereAsrConfig.sampleRate)
        var results = [WindowOutput?](repeating: nil, count: ranges.count)

        try await withThrowingTaskGroup(of: (Int, WindowOutput).self) { group in
            var next = 0
            func addNext() {
                guard next < ranges.count else { return }
                let index = next
                next += 1
                let range = ranges[index]
                let chunk = Array(audio[range])
                let label = String(
                    format: "Window %d [%.2fs, %.2fs)", index, Double(range.lowerBound) / sr,
                    Double(range.upperBound) / sr)
                // Word times are reported on the mel grid of the window, so the
                // offset is the window start rounded to a whole 10 ms frame.
                let offsetFrames =
                    (range.lowerBound + CohereAsrConfig.MelSpec.hopLength / 2)
                    / CohereAsrConfig.MelSpec.hopLength
                let timeOffset = Double(offsetFrames) * Double(CohereAsrConfig.MelSpec.hopLength) / sr
                _ = group.addTaskUnlessCancelled {
                    try Task.checkCancellation()
                    let result = try await reusableWindow(
                        audio: chunk, start: range.lowerBound, models: models, settings: settings,
                        melConfig: melConfig, label: label, timeOffset: timeOffset, reuse: reuse)
                    return (index, result)
                }
            }
            for _ in 0..<width { addNext() }
            while let (index, result) = try await group.next() {
                results[index] = result
                addNext()
            }
        }

        var out: [(range: Range<Int>, output: WindowOutput)] = []
        out.reserveCapacity(ranges.count)
        for (range, result) in zip(ranges, results) {
            guard let result else {
                throw CohereAsrError.decodingFailed("Window \(range) was not decoded (cancelled).")
            }
            out.append((range, result))
        }
        return out
    }

    /// Cut `audio` into contiguous, non-overlapping chunks of at most
    /// `maxChunkSamples`, each ending at a pause.
    ///
    /// Port of upstream `split_audio_chunks_energy` with configurable lengths:
    /// from each chunk start, the cut goes at the start of the
    /// `windowSamples`-long window with the least energy among those stepped
    /// through the `searchSamples` before the chunk limit. Audio that fits in
    /// one chunk is returned whole.
    static func pauseAlignedChunks(
        _ audio: [Float],
        maxChunkSamples: Int,
        searchSamples: Int,
        windowSamples: Int
    ) -> [Range<Int>] {
        guard audio.count > maxChunkSamples, maxChunkSamples > 0 else {
            return audio.isEmpty ? [] : [0..<audio.count]
        }

        var chunks: [Range<Int>] = []
        var start = 0
        while start < audio.count {
            let limit = start + maxChunkSamples
            if limit >= audio.count {
                chunks.append(start..<audio.count)
                break
            }
            let cut = quietestWindowStart(
                audio, from: max(start, limit - searchSamples), to: limit, windowSamples: windowSamples)
            // A cut at the chunk start would never advance.
            let end = max(start + 1, cut)
            chunks.append(start..<end)
            start = end
        }
        return chunks
    }

    /// Start of the lowest-energy `windowSamples` window stepped through
    /// `[from, to)`; the midpoint when the range is shorter than one window.
    static func quietestWindowStart(
        _ audio: [Float], from: Int, to: Int, windowSamples: Int
    ) -> Int {
        guard to - from > windowSamples, windowSamples > 0 else { return (from + to) / 2 }
        var quietest = from
        var lowest = Float.infinity
        audio.withUnsafeBufferPointer { samples in
            var offset = from
            while offset + windowSamples < to {
                var energy: Float = 0
                vDSP_svesq(samples.baseAddress! + offset, 1, &energy, vDSP_Length(windowSamples))
                if energy < lowest {
                    lowest = energy
                    quietest = offset
                }
                offset += windowSamples
            }
        }
        return quietest
    }

    /// Merge two adjacent chunk token streams using longest-common-substring.
    ///
    /// Both chunks transcribe ~5 s of identical audio at their seam, so their
    /// token IDs share a common run near the prefix's tail / the suffix's
    /// head. We search a bounded window (`windowTokens` tokens at the
    /// boundary) for the longest common substring of length ≥ `minMatch`. On
    /// a hit the seam is cut at the end of the matched run: the prefix is
    /// kept up to and including the run, the suffix from just after it. Both
    /// sides' copies of the overlap audio beyond the run are therefore
    /// dropped exactly once — keeping the whole prefix would emit the audio
    /// after the run twice (once per window). On a miss we concatenate
    /// plainly — better to duplicate a few tokens than to lose content.
    ///
    /// Ties between equally long runs go to the one closest to the prefix's
    /// end, so a phrase repeated inside the prefix window does not cut the
    /// seam early and drop the text between its two occurrences.
    ///
    /// For a genuine seam the prefix tokens after the run plus the suffix
    /// tokens up to the run's end together cover the overlap audio once, so
    /// their sum is about the overlap's token count (~30 for dense speech). A
    /// match whose cut would drop more than `windowTokens` tokens in total is
    /// a chance repeat of a common phrase, not the seam, and is ignored.
    static func mergeTokenStreams(
        prefix: [Int],
        suffix: [Int],
        windowTokens: Int = 48,
        minMatch: Int = 4
    ) -> [Int] {
        mergeTokenStreamsWithCut(prefix: prefix, suffix: suffix, windowTokens: windowTokens, minMatch: minMatch).tokens
    }

    struct TokenMerge {
        let tokens: [Int]
        /// Tokens of `prefix` kept (the rest of its tail was dropped).
        let prefixKept: Int
        /// Tokens of `suffix` dropped from its head; the merged stream is
        /// `prefix[..<prefixKept] + suffix[suffixSkipped...]`.
        let suffixSkipped: Int
    }

    /// `mergeTokenStreams` with the cut it made, for `stitchWindows`.
    static func mergeTokenStreamsWithCut(
        prefix: [Int],
        suffix: [Int],
        windowTokens: Int = 48,
        minMatch: Int = 4
    ) -> TokenMerge {
        if prefix.isEmpty { return TokenMerge(tokens: suffix, prefixKept: 0, suffixSkipped: 0) }
        if suffix.isEmpty { return TokenMerge(tokens: prefix, prefixKept: prefix.count, suffixSkipped: 0) }

        let pTail = Array(prefix.suffix(windowTokens))
        let sHead = Array(suffix.prefix(windowTokens))
        let m = pTail.count
        let n = sHead.count
        if m == 0 || n == 0 { return TokenMerge(tokens: prefix + suffix, prefixKept: prefix.count, suffixSkipped: 0) }

        // Classic LCS-substring DP (O(m·n), m,n ≤ windowTokens).
        var dp = [Int](repeating: 0, count: n + 1)
        var bestLen = 0
        var bestPEnd = 0  // index in pTail (exclusive) where the match ends
        var bestSEnd = 0  // index in sHead (exclusive) where the match ends
        for i in 1...m {
            var prev = 0
            for j in 1...n {
                let temp = dp[j]
                if pTail[i - 1] == sHead[j - 1] {
                    dp[j] = prev + 1
                    // Ties go to the later prefix position (larger i); for the
                    // same prefix position the earliest suffix position wins.
                    if dp[j] > bestLen || (dp[j] == bestLen && i > bestPEnd) {
                        bestLen = dp[j]
                        bestPEnd = i
                        bestSEnd = j
                    }
                } else {
                    dp[j] = 0
                }
                prev = temp
            }
        }

        guard bestLen >= minMatch else {
            return TokenMerge(tokens: prefix + suffix, prefixKept: prefix.count, suffixSkipped: 0)
        }
        let prefixDrop = m - bestPEnd
        guard prefixDrop + bestSEnd <= windowTokens else {
            return TokenMerge(tokens: prefix + suffix, prefixKept: prefix.count, suffixSkipped: 0)
        }

        // Cut both streams at the end of the matched run.
        let kept = prefix.count - prefixDrop
        return TokenMerge(
            tokens: Array(prefix.prefix(kept)) + Array(suffix.dropFirst(bestSEnd)),
            prefixKept: kept, suffixSkipped: bestSEnd)
    }

    // MARK: Encoder

    /// What the word timestamp heads read: the two encoder block states and
    /// the mel the encoder saw.
    struct AlignmentInputs {
        let wordTimestampStates: MLMultiArray
        let wordBoundaryStates: MLMultiArray
        let mel: MLMultiArray
    }

    struct EncoderOutput {
        let hidden: MLMultiArray
        let encoderValidFrames: Int
        /// Present when the loaded encoder is `cohere_encoder_v2` and the
        /// caller asked for them.
        let alignmentInputs: AlignmentInputs?
    }

    private static func runEncoder(
        paddedMel: [[Float]], featureLength: Int, encoder: MLModel, model: CohereAsrConfig.Model,
        keepAlignmentInputs: Bool = false
    ) async throws -> EncoderOutput {
        // One pool per window around the input wrappers as well (#1245).
        try autoreleasepool {
            try encodeWindow(
                paddedMel: paddedMel, featureLength: featureLength, encoder: encoder, model: model,
                keepAlignmentInputs: keepAlignmentInputs)
        }
    }

    private static func encodeWindow(
        paddedMel: [[Float]], featureLength: Int, encoder: MLModel, model: CohereAsrConfig.Model,
        keepAlignmentInputs: Bool
    ) throws -> EncoderOutput {
        let nMels = CohereAsrConfig.numMelBins
        let nFrames = 3_500

        let mel = try MLMultiArray(
            shape: [1, NSNumber(value: nMels), NSNumber(value: nFrames)], dataType: .float32)
        let melPtr = mel.dataPointer.bindMemory(to: Float.self, capacity: nMels * nFrames)
        for m in 0..<nMels {
            let row = paddedMel[m]
            for f in 0..<nFrames { melPtr[m * nFrames + f] = row[f] }
        }

        let featLen = try MLMultiArray(shape: [1], dataType: .int32)
        featLen[0] = NSNumber(value: featureLength)

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "input_features": MLFeatureValue(multiArray: mel),
            "feature_length": MLFeatureValue(multiArray: featLen),
        ])
        // The outputs are read inside the pool that ran the prediction, see
        // `decodeCacheExternal` (#1245).
        let (hidden, alignmentInputs) = try autoreleasepool { () throws -> (MLMultiArray, AlignmentInputs?) in
            let out = try encoder.prediction(from: provider)
            guard let hidden = out.featureValue(for: "hidden_states")?.multiArrayValue else {
                throw CohereAsrError.encodingFailed("Encoder output missing 'hidden_states'")
            }
            var alignmentInputs: AlignmentInputs?
            if keepAlignmentInputs,
                let ts = out.featureValue(for: "word_timestamp_states")?.multiArrayValue,
                let wb = out.featureValue(for: "word_boundary_states")?.multiArrayValue
            {
                alignmentInputs = AlignmentInputs(wordTimestampStates: ts, wordBoundaryStates: wb, mel: mel)
            }
            return (hidden, alignmentInputs)
        }
        let encoderSeqLen = hidden.shape[1].intValue
        let encoderValid = model.encoderValidFrames(
            featureLength: featureLength, encoderSeqLen: encoderSeqLen)
        return EncoderOutput(hidden: hidden, encoderValidFrames: encoderValid, alignmentInputs: alignmentInputs)
    }

    // MARK: Word timestamps

    /// One unit the aligner times, and the decoder tokens it covers.
    struct AlignmentUnit: Equatable {
        let text: String
        let tokens: Range<Int>
    }

    /// The words of a window as `CohereAsrV2Processor._split_words` sees
    /// them, from the decoder pieces rather than the text: for Japanese and
    /// Chinese every piece is a unit (upstream times the main tokenizer's
    /// pieces), otherwise the pieces between two `▁` word starts make a
    /// word. A byte-fallback piece on its own reads as U+FFFD, which gets no
    /// CTC labels, as upstream. Special tokens are skipped but keep their
    /// index, so `tokens` indexes `tokenIds`.
    static func alignmentUnits(tokenIds: [Int], vocabulary: [Int: String], noSpace: Bool) -> [AlignmentUnit] {
        var units: [AlignmentUnit] = []
        var groupStart: Int?
        func isSpecial(_ id: Int) -> Bool {
            if id <= 4 || id == CohereAsrConfig.SpecialTokens.eosToken { return true }
            guard let piece = vocabulary[id] else { return true }
            return piece.isEmpty || piece.hasPrefix("<|")
        }
        func flush(_ end: Int) {
            guard let start = groupStart, start < end else { return }
            let text = convertTokensToText(Array(tokenIds[start..<end]), vocabulary: vocabulary)
            units.append(AlignmentUnit(text: text, tokens: start..<end))
            groupStart = nil
        }
        for (index, id) in tokenIds.enumerated() {
            if isSpecial(id) {
                flush(index)
                continue
            }
            let piece = vocabulary[id] ?? ""
            if noSpace {
                let text: String
                if parseByteFallback(piece) != nil {
                    text = "\u{FFFD}"
                } else {
                    text = piece.replacingOccurrences(of: "\u{2581}", with: " ").trimmingCharacters(in: .whitespaces)
                }
                units.append(AlignmentUnit(text: text, tokens: index..<(index + 1)))
            } else {
                if piece.hasPrefix("\u{2581}") { flush(index) }
                if groupStart == nil { groupStart = index }
            }
        }
        flush(tokenIds.count)
        return units
    }

    /// Run the word timestamp heads on one window and align its words.
    private static func alignWords(
        tokenIds: [Int],
        text: String,
        alignment: AlignmentModels,
        inputs: AlignmentInputs,
        featureLength: Int,
        vocabulary: [Int: String],
        language: CohereAsrConfig.Language?,
        timeOffset: Double,
        audio: [Float],
        hopLength: Int
    ) throws -> (result: CohereWordAligner.AlignmentResult, timedWordTokenRanges: [Range<Int>]) {
        let featLen = try MLMultiArray(shape: [1], dataType: .int32)
        featLen[0] = NSNumber(value: featureLength)
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "word_timestamp_states": MLFeatureValue(multiArray: inputs.wordTimestampStates),
            "word_boundary_states": MLFeatureValue(multiArray: inputs.wordBoundaryStates),
            "input_features": MLFeatureValue(multiArray: inputs.mel),
            "feature_length": MLFeatureValue(multiArray: featLen),
        ])
        let config = CohereWordAligner.Config()
        let numFrames = (featureLength + config.subsamplingFactor - 1) / config.subsamplingFactor
        // The head's outputs are copied out inside the pool that ran the
        // prediction, see `decodeCacheExternal` (#1245).
        let (ctcLogits, boundaryLogits, melFrames) = try autoreleasepool { () throws -> ([Float], [Float], Int) in
            let out = try alignment.head.prediction(from: provider)
            guard let ctc = out.featureValue(for: "word_timestamp_logits")?.multiArrayValue,
                let boundary = out.featureValue(for: "word_boundary_logits")?.multiArrayValue
            else {
                throw CohereAsrError.encodingFailed(
                    "Alignment head output missing 'word_timestamp_logits' or 'word_boundary_logits'")
            }
            guard ctc.shape.count == 3, ctc.shape[2].intValue == alignment.vocabSize,
                boundary.shape.count == 3, boundary.shape[2].intValue == 2
            else {
                throw CohereAsrError.encodingFailed(
                    "Alignment head outputs have shapes \(ctc.shape) / \(boundary.shape); expected "
                        + "[1, frames, \(alignment.vocabSize)] and [1, melFrames, 2]")
            }
            let melFrames = min(featureLength, boundary.shape[1].intValue)
            guard numFrames <= ctc.shape[1].intValue else {
                throw CohereAsrError.encodingFailed(
                    "Alignment head returned \(ctc.shape[1]) CTC frames for \(featureLength) mel frames "
                        + "(\(numFrames) needed)")
            }
            return (
                copyLeadingRows(ctc, rows: numFrames, columns: alignment.vocabSize),
                copyLeadingRows(boundary, rows: melFrames, columns: 2),
                melFrames
            )
        }

        let noSpace = language?.writesWithoutSpaces ?? CohereWordAligner.isNoSpaceText(text, language: nil)
        let units = alignmentUnits(tokenIds: tokenIds, vocabulary: vocabulary, noSpace: noSpace)
        let result = CohereWordAligner.alignOwnedWindow(
            text: text,
            units: units.map(\.text),
            wordTimestampLogits: consume ctcLogits,
            vocabSize: alignment.vocabSize,
            validMelFrames: melFrames,
            wordBoundaryLogits: boundaryLogits,
            tokenizer: alignment.tokenizer,
            language: language,
            timeOffsetSeconds: timeOffset,
            silentFrames: silentFrames(audio, count: numFrames, hopLength: hopLength, config: config),
            config: config)
        let ranges = result.timedUnitIndices.map { units[$0].tokens }
        return (result, ranges)
    }

    /// Which of the first `count` CTC frames stay below -80 dBFS (three steps of
    /// 16-bit audio). At the -60 dBFS of `skipSilentWindows` a frame can still
    /// hold quiet speech, which the normalized mel makes audible to the models.
    /// A frame past the end of the audio is not silent. `hopLength` is the mel's own.
    static func silentFrames(
        _ audio: [Float], count: Int, hopLength: Int, config: CohereWordAligner.Config = .init()
    ) -> [Bool] {
        let frameSamples = config.subsamplingFactor * hopLength
        return (0..<count).map { frame in
            let start = frame * frameSamples
            guard start < audio.count else { return false }
            return isEffectivelySilent(audio[start..<min(start + frameSamples, audio.count)], peakThreshold: 1e-4)
        }
    }

    /// The first `rows` rows of a `[1, rows', columns]` array as a flat
    /// row-major `[Float]`, from Float32 or Float16 storage.
    ///
    /// Reads through `strides`: GPU-backed outputs can pad each row
    /// (`strides[1] > columns`). The `MLMultiArray` subscript is used only for
    /// other data types or ranks, as it costs over 1 s per window of CTC logits.
    static func copyLeadingRows(_ array: MLMultiArray, rows: Int, columns: Int) -> [Float] {
        let count = rows * columns
        var out = [Float](repeating: 0, count: count)
        guard count > 0 else { return out }
        let strides = array.strides.map(\.intValue)
        guard strides.count == 3, array.dataType == .float32 || array.dataType == .float16 else {
            for r in 0..<rows {
                for c in 0..<columns {
                    out[r * columns + c] = array[[0, r, c] as [NSNumber]].floatValue
                }
            }
            return out
        }
        let rowStride = strides[1]
        let columnStride = strides[2]
        out.withUnsafeMutableBufferPointer { buf in
            guard let dst = buf.baseAddress else { return }
            switch (array.dataType, columnStride) {
            case (.float32, 1):
                let src = array.dataPointer.assumingMemoryBound(to: Float.self)
                vDSP_mmov(
                    src, dst, vDSP_Length(columns), vDSP_Length(rows), vDSP_Length(rowStride), vDSP_Length(columns))
            case (.float16, 1):
                let src = array.dataPointer.assumingMemoryBound(to: UInt16.self)
                Float16Conversion.toFloat32(src: src, dst: dst, rows: rows, columns: columns, srcRowStride: rowStride)
            case (.float32, _):
                let src = array.dataPointer.assumingMemoryBound(to: Float.self)
                for r in 0..<rows {
                    for c in 0..<columns { dst[r * columns + c] = src[r * rowStride + c * columnStride] }
                }
            case (.float16, _):
                // Gather into a packed half buffer, then widen in one call.
                let src = array.dataPointer.assumingMemoryBound(to: UInt16.self)
                var packed = [UInt16](repeating: 0, count: count)
                for r in 0..<rows {
                    for c in 0..<columns { packed[r * columns + c] = src[r * rowStride + c * columnStride] }
                }
                Float16Conversion.toFloat32(src: packed, dst: dst, count: count)
            default:
                break  // Unreachable: the guard above admits only .float32 and .float16.
            }
        }
        return out
    }

    /// ceil(feature_length * 438 / 3500), clamped to [1, encoderSeqLen]: the
    /// 03-2026 estimate. 2.0 uses the exact subsampling arithmetic in
    /// `CohereAsrConfig.Model.encoderValidFrames`.
    public static func encoderValidFrames(
        featureLength: Int, encoderSeqLen: Int,
        melFrames: Int = 3_500, encoderFrames: Int = 438
    ) -> Int {
        let raw = Int((Double(featureLength * encoderFrames) / Double(melFrames)).rounded(.up))
        return max(1, min(raw, encoderSeqLen))
    }

    // MARK: Decoder (cache-external with corrected mask + penalties)

    private struct DecodeOutput {
        let tokens: [Int]
        /// The loop ran out of budget before the model emitted EOS.
        let hitCap: Bool
    }

    private static func decodeCacheExternal(
        encoderHidden: MLMultiArray,
        encoderValidFrames: Int,
        prompt: [Int],
        maxNewTokens: Int,
        repetitionPenalty: Float,
        noRepeatNgram: Int,
        decoder: MLModel,
        numLayers: Int,
        kvHeads: Int,
        headDim: Int,
        cacheLength: Int,
        cacheDType: MLMultiArrayDataType,
        useStaticSelfMask: Bool,
        crossKV: MLModel? = nil
    ) async throws -> DecodeOutput {
        // One pool per window around the caches, masks and feature wrappers
        // the loop sets up once; each step drains its own pool inside (#1245).
        try autoreleasepool {
            try decodeWindow(
                encoderHidden: encoderHidden,
                encoderValidFrames: encoderValidFrames,
                prompt: prompt,
                maxNewTokens: maxNewTokens,
                repetitionPenalty: repetitionPenalty,
                noRepeatNgram: noRepeatNgram,
                decoder: decoder,
                numLayers: numLayers,
                kvHeads: kvHeads,
                headDim: headDim,
                cacheLength: cacheLength,
                cacheDType: cacheDType,
                useStaticSelfMask: useStaticSelfMask,
                crossKV: crossKV)
        }
    }

    /// The decoder inputs fixed for a window: `encoder_hidden_states`, or for a v5
    /// decoder each layer's cross-attention K/V, computed here once instead of in every
    /// step (#1237). Called inside the window's autorelease pool, so the K/V arrays live
    /// for the window and no longer (#1245).
    static func windowInputs(
        encoderHidden: MLMultiArray, crossKV: MLModel?, numLayers: Int
    ) throws -> [String: MLFeatureValue] {
        let hidden = MLFeatureValue(multiArray: encoderHidden)
        guard let crossKV else { return ["encoder_hidden_states": hidden] }
        let out = try crossKV.prediction(
            from: MLDictionaryFeatureProvider(dictionary: ["encoder_hidden_states": hidden]))
        var inputs: [String: MLFeatureValue] = [:]
        for name in crossKVNames(layers: numLayers) {
            guard let array = out.featureValue(for: name)?.multiArrayValue else {
                throw CohereAsrError.decodingFailed("Cross-attention K/V model returned no \(name)")
            }
            inputs[name] = MLFeatureValue(multiArray: array)
        }
        return inputs
    }

    private static func decodeWindow(
        encoderHidden: MLMultiArray,
        encoderValidFrames: Int,
        prompt: [Int],
        maxNewTokens: Int,
        repetitionPenalty: Float,
        noRepeatNgram: Int,
        decoder: MLModel,
        numLayers: Int,
        kvHeads: Int,
        headDim: Int,
        cacheLength: Int,
        cacheDType: MLMultiArrayDataType,
        useStaticSelfMask: Bool,
        crossKV: MLModel?
    ) throws -> DecodeOutput {
        let cacheShape: [NSNumber] = [
            1,
            NSNumber(value: kvHeads),
            NSNumber(value: cacheLength),
            NSNumber(value: headDim),
        ]

        let encoderSeqLen = encoderHidden.shape[1].intValue
        let crossMask = try Self.buildCrossAttentionMask(
            encoderSeqLen: encoderSeqLen,
            encoderValid: encoderValidFrames,
            dtype: cacheDType)

        var allTokens: [Int] = []
        var outputTokens: [Int] = []
        allTokens.reserveCapacity(cacheLength)
        outputTokens.reserveCapacity(cacheLength)
        var currentToken = prompt[0]
        var sawEos = false
        let effectiveMax = Self.decodeStepCount(
            maxNewTokens: maxNewTokens, promptCount: prompt.count, cacheLength: cacheLength)

        // Reuse fixed-shape scalar inputs and feature wrappers across steps.
        let inputId = try MLMultiArray(shape: [1, 1], dataType: .int32)
        let positionId = try MLMultiArray(shape: [1, 1], dataType: .int32)
        let inputIdPtr = inputId.dataPointer.bindMemory(to: Int32.self, capacity: 1)
        let posIdPtr = positionId.dataPointer.bindMemory(to: Int32.self, capacity: 1)
        let inputIdVal = MLFeatureValue(multiArray: inputId)
        let positionIdVal = MLFeatureValue(multiArray: positionId)
        let windowInputs = try Self.windowInputs(
            encoderHidden: encoderHidden, crossKV: crossKV, numLayers: numLayers)
        let crossMaskVal = MLFeatureValue(multiArray: crossMask)
        let kInNames = (0..<numLayers).map { "k_cache_\($0)" }
        let vInNames = (0..<numLayers).map { "v_cache_\($0)" }
        let kOutNames = (0..<numLayers).map { "k_cache_\($0)_out" }
        let vOutNames = (0..<numLayers).map { "v_cache_\($0)_out" }

        // For static v2/v3 decoders, pre-fill the additive causal mask once with -1e4
        // and unmask a single slot (`selfMask[step] = 0`) on each decode step.
        let staticSelfMask: MLMultiArray?
        let staticSelfMaskVal: MLFeatureValue?
        if useStaticSelfMask {
            let mask = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: cacheLength)], dataType: cacheDType)
            Self.fill(mask, range: 0..<cacheLength, with: Self.maskedValue)
            staticSelfMask = mask
            staticSelfMaskVal = MLFeatureValue(multiArray: mask)
        } else {
            staticSelfMask = nil
            staticSelfMaskVal = nil
        }

        // For static FP16 decoders, allocate two ping-pong banks of IOSurface-backed KV caches
        // and bind them via `MLPredictionOptions.outputBackings` so ANE writes directly in place
        // with zero per-step IOSurface or feature-provider allocations.
        struct PingPongState {
            let providers: [MLDictionaryFeatureProvider]
            let options: [MLPredictionOptions]
            /// Per parity, the k then v arrays `options[parity].outputBackings` ask
            /// Core ML to write: the bank the other parity reads.
            let writeBanks: [[MLMultiArray]]
        }
        var pingPong: PingPongState?
        var kCaches: [MLMultiArray] = []
        var vCaches: [MLMultiArray] = []
        if useStaticSelfMask, cacheDType == .float16, let staticSelfMaskVal,
            let bank0K = Self.makeIOSurfaceCaches(
                count: numLayers, kvHeads: kvHeads, cacheLength: cacheLength, headDim: headDim, zero: true),
            let bank0V = Self.makeIOSurfaceCaches(
                count: numLayers, kvHeads: kvHeads, cacheLength: cacheLength, headDim: headDim, zero: true),
            let bank1K = Self.makeIOSurfaceCaches(
                count: numLayers, kvHeads: kvHeads, cacheLength: cacheLength, headDim: headDim, zero: false),
            let bank1V = Self.makeIOSurfaceCaches(
                count: numLayers, kvHeads: kvHeads, cacheLength: cacheLength, headDim: headDim, zero: false)
        {
            var in0: [String: MLFeatureValue] = [
                "input_id": inputIdVal,
                "position_id": positionIdVal,
                "cross_attention_mask": crossMaskVal,
                "attention_mask": staticSelfMaskVal,
            ]
            in0.merge(windowInputs) { _, window in window }
            var in1 = in0
            var back0: [String: Any] = [:]
            var back1: [String: Any] = [:]
            for i in 0..<numLayers {
                in0[kInNames[i]] = MLFeatureValue(multiArray: bank0K[i])
                in0[vInNames[i]] = MLFeatureValue(multiArray: bank0V[i])
                back0[kOutNames[i]] = bank1K[i]
                back0[vOutNames[i]] = bank1V[i]

                in1[kInNames[i]] = MLFeatureValue(multiArray: bank1K[i])
                in1[vInNames[i]] = MLFeatureValue(multiArray: bank1V[i])
                back1[kOutNames[i]] = bank0K[i]
                back1[vOutNames[i]] = bank0V[i]
            }
            let opts0 = MLPredictionOptions()
            opts0.outputBackings = back0
            let opts1 = MLPredictionOptions()
            opts1.outputBackings = back1
            pingPong = PingPongState(
                providers: [
                    try MLDictionaryFeatureProvider(dictionary: in0),
                    try MLDictionaryFeatureProvider(dictionary: in1),
                ],
                options: [opts0, opts1],
                writeBanks: [bank1K + bank1V, bank0K + bank0V])
        } else {
            pingPong = nil
            kCaches.reserveCapacity(numLayers)
            vCaches.reserveCapacity(numLayers)
            for _ in 0..<numLayers {
                let k = try MLMultiArray(shape: cacheShape, dataType: cacheDType)
                let v = try MLMultiArray(shape: cacheShape, dataType: cacheDType)
                Self.zeroFill(k)
                Self.zeroFill(v)
                kCaches.append(k)
                vCaches.append(v)
            }
        }

        // Mirrors the guards inside applyRepetitionPenalty / applyNoRepeatNgram,
        // so the fast path is taken exactly when both helpers would be no-ops.
        let needsPenalties = repetitionPenalty != 1.0 || noRepeatNgram > 0
        var logitBuf: [Float] = []

        for step in 0..<effectiveMax {
            // A cancelled transcription stops between steps instead of
            // finishing the window (#1237).
            try Task.checkCancellation()
            if step < prompt.count { currentToken = prompt[step] }

            inputIdPtr[0] = Int32(currentToken)
            posIdPtr[0] = Int32(step)

            // Every Core ML object this step hands back is read inside one
            // autorelease pool. The output provider builds its MLMultiArray
            // wrappers lazily and autoreleases them when first read; read
            // outside this block they lived until the enclosing pool drained,
            // which single-window `transcribeLong` calls never saw between
            // calls, so every decode step pinned ~0.5 MB of ANE/GPU output
            // and each call grew the footprint by tens of MB (#1245). Only
            // Swift-retained references leave the block.
            let nextToken: Int = try autoreleasepool { () throws -> Int in
                let out: MLFeatureProvider
                if let state = pingPong, let mask = staticSelfMask {
                    Self.fill(mask, range: step..<(step + 1), with: 0)
                    let parity = step & 1
                    out = try decoder.prediction(from: state.providers[parity], options: state.options[parity])
                    // `outputBackings` is a request: when Core ML cannot write an output
                    // into the given array it allocates its own, and the next step would
                    // read a bank that was never written. Check every cache output landed
                    // in its bank; otherwise carry the returned caches and finish the
                    // window on the per-step path.
                    let outputs = kOutNames + vOutNames
                    var honoured = true
                    var returned: [MLMultiArray] = []
                    returned.reserveCapacity(outputs.count)
                    for (name, bank) in zip(outputs, state.writeBanks[parity]) {
                        guard let array = out.featureValue(for: name)?.multiArrayValue else {
                            throw CohereAsrError.decodingFailed("Missing updated cache \(name)")
                        }
                        returned.append(array)
                        if array !== bank, array.pixelBuffer !== bank.pixelBuffer { honoured = false }
                    }
                    if !honoured {
                        pipelineLogger.info(
                            "Core ML did not write the KV caches into their IOSurface backings at step \(step); "
                                + "finishing the window with per-step cache outputs.")
                        kCaches = Array(returned[0..<numLayers])
                        vCaches = Array(returned[numLayers...])
                        pingPong = nil
                    }
                } else {
                    let selfMaskVal: MLFeatureValue
                    if let mask = staticSelfMask, let val = staticSelfMaskVal {
                        Self.fill(mask, range: step..<(step + 1), with: 0)
                        selfMaskVal = val
                    } else {
                        let dynMask = try Self.buildSelfAttentionMask(
                            step: step, length: cacheLength, useStatic: false, dtype: cacheDType)
                        selfMaskVal = MLFeatureValue(multiArray: dynMask)
                    }

                    var inputs: [String: MLFeatureValue] = [
                        "input_id": inputIdVal,
                        "position_id": positionIdVal,
                        "cross_attention_mask": crossMaskVal,
                        "attention_mask": selfMaskVal,
                    ]
                    inputs.merge(windowInputs) { _, window in window }
                    for i in 0..<numLayers {
                        inputs[kInNames[i]] = MLFeatureValue(multiArray: kCaches[i])
                        inputs[vInNames[i]] = MLFeatureValue(multiArray: vCaches[i])
                    }

                    let provider = try MLDictionaryFeatureProvider(dictionary: inputs)
                    // Each step autoreleases IOSurface-backed outputs (the logits and
                    // 2·L cache tensors); without draining them per step a long run
                    // exhausts IOSurface allocation after a few thousand steps (#1237).
                    out = try decoder.prediction(from: provider)
                    for i in 0..<numLayers {
                        guard
                            let kOut = out.featureValue(for: kOutNames[i])?.multiArrayValue,
                            let vOut = out.featureValue(for: vOutNames[i])?.multiArrayValue
                        else {
                            throw CohereAsrError.decodingFailed(
                                "Missing updated cache for layer \(i)")
                        }
                        kCaches[i] = kOut
                        vCaches[i] = vOut
                    }
                }
                if step < prompt.count - 1 {
                    // Prompt-feeding step: output logits are discarded and the next input is forced.
                    return prompt[step + 1]
                }
                guard let logits = out.featureValue(for: "logits")?.multiArrayValue else {
                    throw CohereAsrError.decodingFailed("Decoder output missing 'logits'")
                }
                if !needsPenalties && logits.dataType == .float32 {
                    // Plain greedy: argmax straight off the output buffer, same
                    // vDSP call (and tie / NaN behaviour) as the penalty path.
                    let count = logits.count
                    let ptr = logits.dataPointer.bindMemory(to: Float.self, capacity: count)
                    return Self.argmax(ptr, count: count)
                }
                Self.copyLogitsFloat32(logits, into: &logitBuf)
                Self.applyRepetitionPenalty(&logitBuf, history: allTokens, penalty: repetitionPenalty)
                Self.applyNoRepeatNgram(&logitBuf, history: allTokens, n: noRepeatNgram)
                return Self.argmax(logitBuf)
            }
            // Record the token that was actually consumed at this step:
            // a prompt token during prompt-feeding (model prediction discarded,
            // input is forced) and the previously-generated token afterwards.
            // Recording the phantom prompt-phase prediction would cause
            // `applyNoRepeatNgram` to suppress valid output tokens.
            // Note: at the prompt/output boundary (step == prompt.count - 1),
            // `currentToken` is still the last prompt token and `nextToken` is
            // the first real output. The first output is recorded on the next
            // iteration once it has rotated into `currentToken`.
            allTokens.append(currentToken)

            if step >= prompt.count - 1, nextToken == CohereAsrConfig.SpecialTokens.eosToken {
                sawEos = true
                break
            }
            if step >= prompt.count - 1 {
                outputTokens.append(nextToken)
            }

            currentToken = nextToken
        }

        return DecodeOutput(tokens: outputTokens, hitCap: !sawEos)
    }

    /// Allocates `count` IOSurface-backed FP16 KV-cache `MLMultiArray`s with shape
    /// `[1, kvHeads, cacheLength, headDim]` so ANE can read/write them directly via `outputBackings`.
    /// Optional zero-initialization happens on the `CVPixelBuffer` *before* wrapping it in
    /// `MLMultiArray`, because accessing `MLMultiArray.dataPointer` locks the backing pixel buffer
    /// for the rest of its lifetime and disqualifies it as an `outputBackings` target.
    static func makeIOSurfaceCaches(
        count: Int, kvHeads: Int, cacheLength: Int, headDim: Int, zero: Bool
    ) -> [MLMultiArray]? {
        #if canImport(CoreVideo)
        let shape: [NSNumber] = [1, NSNumber(value: kvHeads), NSNumber(value: cacheLength), NSNumber(value: headDim)]
        let width = headDim
        let height = kvHeads * cacheLength
        let attrs = [kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any]] as CFDictionary
        var result: [MLMultiArray] = []
        result.reserveCapacity(count)
        for _ in 0..<count {
            var pb: CVPixelBuffer?
            let status = CVPixelBufferCreate(
                kCFAllocatorDefault, width, height, kCVPixelFormatType_OneComponent16Half, attrs, &pb)
            guard status == kCVReturnSuccess, let pb else { return nil }
            if zero {
                // A bank that could not be zeroed must not be reported as zeroed: the
                // caller then takes the per-step path instead of decoding from garbage.
                guard CVPixelBufferLockBaseAddress(pb, []) == kCVReturnSuccess,
                    let base = CVPixelBufferGetBaseAddress(pb)
                else { return nil }
                memset(base, 0, CVPixelBufferGetBytesPerRow(pb) * height)
                CVPixelBufferUnlockBaseAddress(pb, [])
            }
            result.append(MLMultiArray(pixelBuffer: pb, shape: shape))
        }
        return result
        #else
        return nil
        #endif
    }

    // MARK: Helpers

    /// Build the self-attention additive mask for one decoding step.
    ///
    /// Dynamic path (RangeDim decoder): shape `[1, 1, 1, step+1]`, all zeros.
    /// The model's attended K/V slice is exactly `step+1` long.
    ///
    /// Static path (fixed-shape decoder): shape `[1, 1, 1, length]` where
    /// `length` is the decoder's cache length. The decoder attends over the
    /// full cache; positions `[0..=step]` get `0` (attend) and
    /// `[step+1..length-1]` get `-1e4` (masked — the cache slots aren't
    /// written yet).
    static func buildSelfAttentionMask(
        step: Int, length: Int, useStatic: Bool, dtype: MLMultiArrayDataType
    ) throws -> MLMultiArray {
        if !useStatic {
            let mask = try MLMultiArray(
                shape: [1, 1, 1, NSNumber(value: step + 1)], dataType: dtype)
            zeroFill(mask)
            return mask
        }

        let mask = try MLMultiArray(
            shape: [1, 1, 1, NSNumber(value: length)], dataType: dtype)
        zeroFill(mask)
        let firstBlocked = step + 1
        guard firstBlocked < length else { return mask }
        fill(mask, range: firstBlocked..<length, with: maskedValue)
        return mask
    }

    /// Additive-mask value for positions the decoder must not attend to:
    /// large enough to zero the softmax weight, small enough for fp16.
    static let maskedValue: Float = -1.0e4

    /// Write `value` to `mask[0, 0, 0, i]` for every `i` in `range`, for a
    /// rank-4 `[1, 1, 1, n]` fp16 or fp32 mask (the mask builders, the
    /// static-mask pre-fill and the per-step unmask all go through here).
    static func fill(_ mask: MLMultiArray, range: Range<Int>, with value: Float) {
        guard !range.isEmpty else { return }
        switch mask.dataType {
        case .float32:
            let ptr = mask.dataPointer.bindMemory(to: Float.self, capacity: range.upperBound)
            for i in range { ptr[i] = value }
        case .float16:
            let ptr = mask.dataPointer.bindMemory(to: UInt16.self, capacity: range.upperBound)
            let bits = float16Bits(value)
            for i in range { ptr[i] = bits }
        default:
            for i in range {
                mask[[0, 0, 0, NSNumber(value: i)] as [NSNumber]] = NSNumber(value: value)
            }
        }
    }

    static func buildCrossAttentionMask(
        encoderSeqLen: Int, encoderValid: Int, dtype: MLMultiArrayDataType
    ) throws -> MLMultiArray {
        let mask = try MLMultiArray(
            shape: [1, 1, 1, NSNumber(value: encoderSeqLen)], dataType: dtype)
        zeroFill(mask)
        let valid = max(0, min(encoderValid, encoderSeqLen))
        guard valid < encoderSeqLen else { return mask }
        fill(mask, range: valid..<encoderSeqLen, with: maskedValue)
        return mask
    }

    /// IEEE 754 binary16 bit pattern of `value`.
    static func float16Bits(_ value: Float) -> UInt16 {
        var v = value
        var dst: UInt16 = 0
        Float16Conversion.fromFloat32(src: &v, dst: &dst, count: 1)
        return dst
    }

    static func copyLogitsFloat32(_ logits: MLMultiArray, into out: inout [Float]) {
        let count = logits.count
        if out.count != count { out = [Float](repeating: 0, count: count) }
        switch logits.dataType {
        case .float32:
            let src = logits.dataPointer.bindMemory(to: Float.self, capacity: count)
            out.withUnsafeMutableBufferPointer { buf in
                _ = memcpy(buf.baseAddress, src, count * MemoryLayout<Float>.size)
            }
        case .float16:
            let src = logits.dataPointer.bindMemory(to: UInt16.self, capacity: count)
            out.withUnsafeMutableBufferPointer { buf in
                guard let dst = buf.baseAddress else { return }
                Float16Conversion.toFloat32(src: src, dst: dst, count: count)
            }
        default:
            for i in 0..<count { out[i] = logits[i].floatValue }
        }
    }

    static func applyRepetitionPenalty(
        _ logits: inout [Float], history: [Int], penalty: Float
    ) {
        guard penalty != 1.0, !history.isEmpty else { return }
        var seen = Set<Int>()
        seen.reserveCapacity(history.count)
        for t in history where t >= 0 && t < logits.count { seen.insert(t) }
        for t in seen {
            let v = logits[t]
            logits[t] = (v >= 0) ? v / penalty : v * penalty
        }
    }

    static func applyNoRepeatNgram(_ logits: inout [Float], history: [Int], n: Int) {
        guard n > 0, history.count >= n - 1 else { return }
        if n == 1 {
            for t in history where t >= 0 && t < logits.count { logits[t] = -1e9 }
            return
        }
        let prefix = Array(history.suffix(n - 1))
        var forbidden = Set<Int>()
        let upper = history.count - (n - 1)
        if upper <= 0 { return }
        for i in 0..<upper {
            var match = true
            for j in 0..<(n - 1) where history[i + j] != prefix[j] {
                match = false
                break
            }
            if match {
                let idx = i + (n - 1)
                if idx < history.count { forbidden.insert(history[idx]) }
            }
        }
        for t in forbidden where t >= 0 && t < logits.count { logits[t] = -1e9 }
    }

    static func argmax(_ logits: [Float]) -> Int {
        logits.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return 0 }
            return argmax(base, count: buf.count)
        }
    }

    /// Index of the first maximum (`vDSP_maxvi`); 0 for an empty buffer.
    static func argmax(_ logits: UnsafePointer<Float>, count: Int) -> Int {
        guard count > 0 else { return 0 }
        var maxIdx: vDSP_Length = 0
        var maxVal: Float = 0
        vDSP_maxvi(logits, 1, &maxVal, &maxIdx, vDSP_Length(count))
        return Int(maxIdx)
    }

    static func zeroFill(_ array: MLMultiArray) {
        let count = array.count
        switch array.dataType {
        case .float32:
            let ptr = array.dataPointer.bindMemory(to: Float.self, capacity: count)
            memset(ptr, 0, count * MemoryLayout<Float>.size)
        case .float16:
            let ptr = array.dataPointer.bindMemory(to: UInt16.self, capacity: count)
            memset(ptr, 0, count * MemoryLayout<UInt16>.size)
        case .int32:
            let ptr = array.dataPointer.bindMemory(to: Int32.self, capacity: count)
            memset(ptr, 0, count * MemoryLayout<Int32>.size)
        default:
            for i in 0..<count {
                array[i] = NSNumber(value: 0)
            }
        }
    }

    // MARK: Detokenize with SentencePiece byte-fallback

    static func convertTokensToText(_ tokenIds: [Int], vocabulary: [Int: String]) -> String {
        guard !tokenIds.isEmpty else { return "" }
        var out = ""
        var byteBuf: [UInt8] = []

        @inline(__always) func flushBytes() {
            if !byteBuf.isEmpty {
                out.append(String(decoding: byteBuf, as: UTF8.self))
                byteBuf.removeAll(keepingCapacity: true)
            }
        }

        for tokenId in tokenIds {
            if tokenId <= 4 || tokenId == CohereAsrConfig.SpecialTokens.eosToken { continue }
            guard let piece = vocabulary[tokenId], !piece.isEmpty else { continue }
            if piece.hasPrefix("<|") { continue }
            if let b = parseByteFallback(piece) {
                byteBuf.append(b)
                continue
            }
            flushBytes()
            out.append(piece)
        }
        flushBytes()
        return out.replacingOccurrences(of: "\u{2581}", with: " ")
            .trimmingCharacters(in: .whitespaces)
    }

    static func parseByteFallback(_ piece: String) -> UInt8? {
        guard piece.count == 6, piece.hasPrefix("<0x"), piece.hasSuffix(">") else { return nil }
        let start = piece.index(piece.startIndex, offsetBy: 3)
        let end = piece.index(piece.endIndex, offsetBy: -1)
        return UInt8(piece[start..<end], radix: 16)
    }
}
