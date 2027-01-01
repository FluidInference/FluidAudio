import Foundation

/// Constants of the TinyASR hi-mr-ur CoreML export.
///
/// The model is a causal Zipformer2 encoder with a token-and-duration transducer (TDT):
/// fbank → encoder (fixed window, masked) → decoder (stateless conv + LSTM) + joint.
public enum TinyAsrConfig {
    public static let sampleRate = 16_000

    /// Kaldi fbank bins.
    static let melBins = 80
    /// Samples between fbank frames (10 ms).
    static let hopLength = 160
    /// Fbank frames in the encoder's fixed window.
    static let windowFrames = 1511
    /// Frames the encoder's convolutional front end consumes before its first output.
    static let frontEndFrames = 7
    /// Fbank frames per eight internal encoder frames. Every stack downsamples evenly on a multiple of this.
    static let frameMultiple = 16
    /// Samples per encoder output frame (40 ms).
    static let samplesPerOutputFrame = 640

    static let encoderDim = 512
    static let decoderStateDim = 512
    static let blankId = 0
    static let durationCount = 5
    /// Zero-duration tokens allowed on one frame before the search is forced on.
    static let maxSymbolsPerFrame = 5
    /// Rows the decoder and joint accept at once, and so the widest beam.
    public static let maxBeamWidth = 4

    /// Silence placed after every window, as the reference runtime does: the last word is written only once the model
    /// has heard a pause after it.
    static let trailingSilence = 20 * samplesPerOutputFrame
    /// Audio samples that fit in one window next to that silence.
    static let maxWindowSamples =
        ((windowFrames - frontEndFrames) / frameMultiple * frameMultiple + frontEndFrames) * hopLength
        - trailingSilence

    /// Audio heard again before a cut at a sentence end, and before a cut at a pause.
    static let sentenceContextSamples = sampleRate
    static let pauseContextSamples = 4 * sampleRate
}

/// Output languages of the hi-mr-ur model.
public enum TinyAsrLanguage: String, CaseIterable, Sendable {
    /// Hindi with English words in Latin letters ("return flow"). Sentences end with `.`
    case hindi = "hi"
    /// Hindi entirely in Devanagari ("रिटर्न फ्लो"). Sentences end with a danda (`।`).
    case hindiDevanagari = "hi-Deva"
    /// Marathi with English words in Latin letters. Sentences end with `.`
    case marathi = "mr"
    /// Marathi entirely in Devanagari. Sentences end with a danda (`।`).
    case marathiDevanagari = "mr-Deva"
    case urdu = "ur"

    /// The language's row in the model's embedding tables.
    var index: Int32 {
        switch self {
        case .hindi: return 0
        case .hindiDevanagari: return 1
        case .marathi: return 2
        case .marathiDevanagari: return 3
        case .urdu: return 4
        }
    }
}
