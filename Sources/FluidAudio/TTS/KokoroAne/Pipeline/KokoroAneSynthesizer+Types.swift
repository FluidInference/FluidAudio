#if TTS
import Foundation

/// Per-stage wall-clock timings (milliseconds) for one synthesis call.
public struct KokoroAneStageTimings: Sendable, Equatable {
    public var albert: Double = 0
    public var postAlbert: Double = 0
    public var alignment: Double = 0
    public var prosody: Double = 0
    public var noise: Double = 0
    public var vocoder: Double = 0
    public var tail: Double = 0

    /// ANE-v3 native source/STFT time; zero for legacy calls.
    public var nativeSource: Double = 0
    /// ANE-v3 masked decoder time; zero on the original vocoder path.
    public var decoder: Double = 0
    /// ANE-v3 generator time: the fused GPU SourceGenerator, or the folded ANE generator with its
    /// input folding and host iSTFT tail; zero on the original vocoder path.
    public var generator: Double = 0

    /// Sum of all stages, in milliseconds. On v3 the native source runs beside the decoder and, in a
    /// chunked text request, one chunk's front stages beside the previous chunk's decode; each stage
    /// counts its own time, so the sum can exceed the wall time.
    public var totalMs: Double {
        albert + postAlbert + alignment + prosody + noise + vocoder + tail + nativeSource + decoder + generator
    }

    public init() {}

    /// Accumulate another call's per-stage timings into this one — used when
    /// a long prompt is synthesized in several chunks (issue #712).
    mutating func add(_ other: KokoroAneStageTimings) {
        albert += other.albert
        postAlbert += other.postAlbert
        alignment += other.alignment
        prosody += other.prosody
        noise += other.noise
        vocoder += other.vocoder
        tail += other.tail
        nativeSource += other.nativeSource
        decoder += other.decoder
        generator += other.generator
    }
}

/// Detailed result of a `KokoroAneManager.synthesizeDetailed` call.
public struct KokoroAneSynthesisResult: Sendable {
    /// 24 kHz mono fp32 PCM samples (raw, not WAV-wrapped).
    public let samples: [Float]
    /// Sample rate (24,000 Hz for the laishere chain).
    public let sampleRate: Int
    /// `T_enc` — phoneme tokens including BOS/EOS.
    public let encoderTokens: Int
    /// `T_a` — acoustic frames produced by PostAlbert / Alignment.
    public let acousticFrames: Int
    /// Token ids passed to the Kokoro chain, including BOS/EOS.
    ///
    /// Indices align one-to-one with ``predictedDurations``. When the text API
    /// chunks long input, this is the per-chunk ids concatenated in order, so
    /// each chunk contributes its own BOS/EOS pair.
    public let inputIds: [Int32]
    /// PostAlbert `pred_dur`: acoustic-frame counts for each input token,
    /// after any ``KokoroAneManager/setPunctuationPauses(_:)`` override.
    ///
    /// Kokoro uses these exact durations to build the alignment consumed by
    /// the downstream prosody/vocoder stages. Exposing them lets callers
    /// derive token/word timestamps without re-aligning the synthesized audio.
    public let predictedDurations: [Int32]
    /// Text after written-form normalization, as handed to the G2P frontend
    /// (`"$45"` → `"forty five dollars"`). Lets callers align display words to
    /// the spoken words behind ``inputIds`` / ``predictedDurations`` without
    /// re-running normalization (issue #943).
    ///
    /// `nil` whenever the input was treated as phonemes rather than text:
    /// `synthesizeFromPhonemesDetailed`, Japanese pre-computed IPA, or a
    /// Mandarin string with no Hanzi (bopomofo passthrough). The Mandarin and
    /// Japanese G2P pipelines apply further internal folding (digit readings,
    /// punctuation width, NFKC) before tokenizing this string.
    public internal(set) var normalizedText: String?
    /// Phoneme string handed to the vocab encoder. ``inputIds`` is this string
    /// with characters missing from `vocab.json` dropped and BOS/EOS added, so
    /// the two lengths differ when the string carries out-of-vocab scalars.
    /// For chunked text input this is the full resolved string; the chunks
    /// drop the whitespace at each split and add one BOS/EOS pair per chunk.
    public internal(set) var phonemes: String
    /// Per-stage timings.
    public let timings: KokoroAneStageTimings

    /// True when every synthesized chunk used the ANE-v3 fast vocoder: the masked decoder with the
    /// GPU SourceGenerator, or, on a Metal-free routing, with the folded ANE generator.
    public let usedFastVocoder: Bool

    /// Convenience: audio duration in seconds.
    public var durationSeconds: Double {
        Double(samples.count) / Double(sampleRate)
    }

    public init(
        samples: [Float],
        sampleRate: Int,
        encoderTokens: Int,
        acousticFrames: Int,
        timings: KokoroAneStageTimings,
        inputIds: [Int32] = [],
        predictedDurations: [Int32] = [],
        normalizedText: String? = nil,
        phonemes: String = "",
        usedFastVocoder: Bool = false
    ) {
        self.samples = samples
        self.sampleRate = sampleRate
        self.encoderTokens = encoderTokens
        self.acousticFrames = acousticFrames
        self.inputIds = inputIds
        self.predictedDurations = predictedDurations
        self.normalizedText = normalizedText
        self.phonemes = phonemes
        self.timings = timings
        self.usedFastVocoder = usedFastVocoder
    }

    /// This result less its leading silent acoustic frames (frame RMS below
    /// `threshold`, -60 dBFS by default), at most the BOS token's frames.
    ///
    /// Every pass starts with Kokoro's utterance-initial silence: 12–13 of the
    /// 13–16 BOS frames (about 300 ms) hold nothing above -60 dBFS, and the first
    /// word starts inside the last one to three. A single pass has no such gap
    /// between sentences, so when v3 renders a text one sentence per pass the
    /// joins carried 790 ms of pause against the single pass's 360–485 ms. Dropping
    /// the silence brings them to 455–495 ms. The frames come off the BOS duration, so
    /// `samples`, `acousticFrames` and `predictedDurations` stay consistent. The
    /// CPU-route iSTFT sometimes writes a faint burst (-48 dBFS) into its first
    /// hop, so a first frame below `burstCeiling` (-40 dBFS) is dropped whenever
    /// the second is silent; a first frame at or above it is speech and is kept,
    /// whatever follows.
    func droppingLeadingSilence(threshold: Float = 1e-3, burstCeiling: Float = 1e-2) -> KokoroAneSynthesisResult {
        guard acousticFrames > 0, samples.count % acousticFrames == 0, let bos = predictedDurations.first else {
            return self
        }
        let samplesPerFrame = samples.count / acousticFrames
        let cap = min(Int(bos), acousticFrames)
        func level(_ frame: Int) -> Float {
            let start = frame * samplesPerFrame
            let energy = samples[start..<(start + samplesPerFrame)].reduce(Float(0)) { $0 + $1 * $1 }
            return (energy / Float(samplesPerFrame)).squareRoot()
        }
        func silent(_ frame: Int) -> Bool { level(frame) < threshold }
        var dropped = 0
        while dropped < cap,
            dropped == 0 && cap > 1 ? silent(0) || (level(0) < burstCeiling && silent(1)) : silent(dropped)
        {
            dropped += 1
        }
        guard dropped > 0 else { return self }
        var durations = predictedDurations
        durations[0] -= Int32(dropped)
        return KokoroAneSynthesisResult(
            samples: Array(samples[(dropped * samplesPerFrame)...]), sampleRate: sampleRate,
            encoderTokens: encoderTokens, acousticFrames: acousticFrames - dropped, timings: timings,
            inputIds: inputIds, predictedDurations: durations, normalizedText: normalizedText, phonemes: phonemes,
            usedFastVocoder: usedFastVocoder)
    }

    /// Join per-chunk results in order: samples, ids and durations are
    /// concatenated; token/frame counts and stage timings are summed. Level is
    /// left untouched (no per-chunk normalization). Text fields are left empty
    /// for the caller to set.
    static func concatenating(_ parts: [KokoroAneSynthesisResult]) -> KokoroAneSynthesisResult {
        var timings = KokoroAneStageTimings()
        for part in parts { timings.add(part.timings) }
        return KokoroAneSynthesisResult(
            samples: parts.flatMap(\.samples),
            sampleRate: parts.first?.sampleRate ?? KokoroAneConstants.sampleRate,
            encoderTokens: parts.reduce(0) { $0 + $1.encoderTokens },
            acousticFrames: parts.reduce(0) { $0 + $1.acousticFrames },
            timings: timings,
            inputIds: parts.flatMap(\.inputIds),
            predictedDurations: parts.flatMap(\.predictedDurations),
            usedFastVocoder: !parts.isEmpty && parts.allSatisfy(\.usedFastVocoder)
        )
    }
}

/// One of the 7 stages in the laishere chain.
public enum KokoroAneStage: String, CaseIterable, Sendable {
    case albert
    case postAlbert
    case alignment
    case prosody
    case noise
    case vocoder
    case tail

    /// `.mlmodelc` filename on disk and on HuggingFace.
    public var bundleName: String {
        switch self {
        case .albert: return "KokoroAlbert.mlmodelc"
        case .postAlbert: return "KokoroPostAlbert.mlmodelc"
        case .alignment: return "KokoroAlignment.mlmodelc"
        case .prosody: return "KokoroProsody_v2.mlmodelc"  // v2: fp32 compute (long-utterance onset fix, #947)
        case .noise: return "KokoroNoise_v2.mlmodelc"  // v2: atan2 phase-correction (HF-noise fix)
        case .vocoder: return "KokoroVocoder.mlmodelc"
        case .tail: return "KokoroTail_v2.mlmodelc"  // v2: COLA-normalized iSTFT (level fix, #852)
        }
    }
}
#endif
