#if LuxTTS
import Foundation

/// Compile-time constants for the LuxTTS (ZipVoice-Distill) backend.
///
/// Values mirror the upstream LuxTTS inference defaults and the fixed-shape
/// buckets baked into the CoreML graphs at
/// `FluidInference/luxtts-coreml` (see the repo README for the bucket table).
public enum LuxTtsConstants {

    /// Sample rate of the mel frontend / prompt conditioning (Hz).
    public static let melSampleRate = 24000
    /// Sample rate of the generated waveform (Hz) — the vocoder upsamples
    /// 24 kHz mel frames to 48 kHz audio in-graph.
    public static let outputSampleRate = 48000

    // Mel frontend (upstream VocosFbank: torchaudio MelSpectrogram, power=1).
    public static let nFFT = 1024
    public static let hopLength = 256
    public static let nMels = 100
    /// Log floor: `mel.clamp(min: 1e-7).log()`.
    public static let logMelFloor: Float = 1e-7
    /// Features are scaled by 0.1 before conditioning (`feat_scale`).
    public static let featScale: Float = 0.1

    // Fixed CoreML shape buckets (gpu/ + ane/ graphs).
    public static let maxTokens = 256
    public static let maxFrames = 1024
    public static let featDim = 100

    // Flow-matching solver.
    public static let numSteps = 4
    public static let tShift = 0.5
    public static let guidanceScale: Float = 3.0

    /// Default speech-rate divisor. Upstream `generate()` silently multiplies
    /// speed by 1.3, which squeezes the ratio-based duration estimate and
    /// clips sentence onsets; 1.0 synthesizes complete sentences.
    public static let defaultSpeed: Float = 1.0

    /// Prompt RMS normalization target (upstream `rms_norm`). Prompts quieter
    /// than this are boosted before mel extraction and the generated waveform
    /// is scaled back down by the same factor.
    public static let targetRms: Float = 0.1

    /// Prompt duration cap in seconds. Frames beyond this would eat too much
    /// of the 1024-frame bucket (~10.9 s total at 93.75 frames/s).
    public static let maxPromptSeconds: Double = 5.0
    /// `maxPromptSeconds` in 24 kHz samples.
    public static let maxPromptSamples = Int(maxPromptSeconds * Double(melSampleRate))

    /// Published fixed-shape vocoder buckets (generated frames).
    public static let vocoderBuckets = [282, 555]
    /// Vocoder hop at 48 kHz (256 at 24 kHz × 2). The vocoder emits
    /// `(bucket - 1) * hop48k` samples.
    public static let hop48k = 512

    /// Default synthesis noise seed (matches the Python reference scripts).
    public static let defaultSeed: UInt64 = 42

    /// Largest target-token span sent through one flow-matching pass; longer
    /// text is continuation-prompted in balanced spans of at most this size.
    /// Measured on the issue #937 text (106 tokens, six seeds): as one pass
    /// it paused on 6 of 8 raw draws and the re-draw ladder still failed one
    /// seed; as two ~53-token spans every seed was clean with two re-draws
    /// in total. Shorter passes draw pauses far less often.
    public static let continuationSpanTokens = 102
    /// Smallest span worth rendering. A prompt whose frames-per-token ratio
    /// forces spans below this (silence-heavy clip, transcript that does not
    /// match) is rejected instead of turning into dozens of passes.
    public static let minimumSpanTokens = 8
    /// Highest plausible prompt frames-per-token ratio for continuation
    /// synthesis. Natural speech sits around 4–6 (93.75 frames/s); a ratio
    /// beyond this means the transcript covers only part of the clip (or
    /// the clip is mostly silence), and every span would inherit the error.
    public static let maxPromptFramesPerToken = 12.0

    /// Re-seed attempts for a pass whose mid-speech silences outnumber the
    /// span's pause punctuation. The model drops such pauses stochastically
    /// (position depends on the exact length/noise draw; the PyTorch
    /// reference does the same), so a fresh seed is the fix. One full pass
    /// each.
    public static let spuriousPauseRetries = 3
    /// Silence floor (dB relative to the pass's peak) below which audio
    /// counts as padding or pause, and the minimum gap between sustained
    /// speech that counts as a pause. Natural stop closures stay ≤ 60 ms at
    /// this floor; the reported pauses measure 100–160 ms.
    public static let pauseFloorDb: Float = -45
    /// Minimum gap between sustained-speech runs that counts as a pause.
    public static let pauseMinimumSeconds = 0.08
    /// Seed stride between continuation spans; leaves room for re-seeds.
    public static let continuationSeedStride: UInt64 = 64

    /// Generated-frame budget per continuation span. A span must fit inside
    /// `maxPromptSeconds` so its untruncated audio can prompt the next span
    /// with a transcript that still matches it.
    public static let continuationSpanFrameBudget =
        Int(maxPromptSeconds * Double(melSampleRate)) / hopLength

    /// Overlap used when joining continuation-prompted spans.
    public static let continuationCrossfadeSeconds = 0.03
}
#endif
