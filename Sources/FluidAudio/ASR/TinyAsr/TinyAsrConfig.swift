import Foundation

/// Constants shared by every TinyASR pack. What differs between packs is in `TinyAsrPackSettings`.
///
/// fbank → encoder (fixed window, masked) → decoder + joint (transducer, with token durations in most packs)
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
    static let blankId = 0
    /// Marks the end of an utterance in packs trained with it. Never text.
    static let endOfUtteranceId = 12
    /// Zero-duration tokens allowed on one frame before the search is forced on.
    static let maxSymbolsPerFrame = 5
    /// The same for greedy search in packs without token durations.
    static let maxSymbolsPerFrameWithoutDurations = 3
    /// Encoder frames the end-of-turn model hears.
    static let endOfTurnFrames = 50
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
