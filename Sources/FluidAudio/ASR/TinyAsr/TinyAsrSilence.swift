import Foundation

/// Shortens long silences before the encoder hears them, as the reference runtime does. Left in, they make the model
/// write words nobody said or lose words that follow.
enum TinyAsrSilence {
    /// Audio with its long silences shortened.
    struct Shortened {
        let samples: [Float]
        /// Kept ranges of the original audio, in order.
        let kept: [Range<Int>]

        /// The original time of a time in `samples`.
        func originalTime(_ time: TimeInterval) -> TimeInterval {
            var remaining = Int((time * TinyAsrSilence.rate).rounded())
            for range in kept {
                if remaining < range.count { return Double(range.lowerBound + remaining) / TinyAsrSilence.rate }
                remaining -= range.count
            }
            return Double(kept.last?.upperBound ?? 0) / TinyAsrSilence.rate
        }
    }

    static let rate = Double(TinyAsrConfig.sampleRate)
    /// Speech starts above the first probability and lasts until one at or below the second.
    private static let speechStart: Float = 0.5
    private static let speechEnd: Float = 0.35
    /// Silence kept before the first speech.
    private static let leadingSamples = TinyAsrConfig.sampleRate
    /// Silence kept on each side of a shortened pause, and after the last speech (0.8 s).
    private static let pauseSideSamples = TinyAsrConfig.trailingSilence

    static func isSpeech(_ probability: Float, after wasSpeech: Bool) -> Bool {
        probability > speechStart || (wasSpeech && probability > speechEnd)
    }

    /// Speech ranges from VAD probabilities, one per `chunkSize` samples.
    static func speech(probabilities: [Float], chunkSize: Int, sampleCount: Int) -> [Range<Int>] {
        var ranges: [Range<Int>] = []
        var isSpeech = false
        for (index, probability) in probabilities.enumerated() {
            let wasSpeech = isSpeech
            isSpeech = Self.isSpeech(probability, after: isSpeech)
            let start = index * chunkSize
            guard isSpeech, start < sampleCount else { continue }
            let end = min(start + chunkSize, sampleCount)
            if wasSpeech, let last = ranges.popLast() {
                ranges.append(last.lowerBound..<end)
            } else {
                ranges.append(start..<end)
            }
        }
        return ranges
    }

    /// Cuts silence before the first speech to 1 s, pauses over 1.6 s to 1.6 s, and silence after the last speech to
    /// 0.8 s. Without speech nothing is kept.
    static func shorten(_ audio: [Float], speech: [Range<Int>]) -> Shortened {
        var kept: [Range<Int>] = []
        for range in speech {
            guard let last = kept.popLast() else {
                kept.append(max(0, range.lowerBound - leadingSamples)..<range.upperBound)
                continue
            }
            if range.lowerBound - last.upperBound <= 2 * pauseSideSamples {
                kept.append(last.lowerBound..<range.upperBound)
            } else {
                kept.append(last.lowerBound..<last.upperBound + pauseSideSamples)
                kept.append(range.lowerBound - pauseSideSamples..<range.upperBound)
            }
        }
        if let last = kept.popLast() {
            kept.append(last.lowerBound..<min(audio.count, last.upperBound + pauseSideSamples))
        }
        return Shortened(samples: kept.flatMap { audio[$0] }, kept: kept)
    }
}
