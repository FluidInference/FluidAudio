import Foundation

/// Word times from token times, by the reference runtime's rules.
///
/// The model writes a word as its sound ends, not as it begins. So a word ends at its last written letter, moved back by
/// the model's delay, and begins where the previous word ended, without the silence at either end.
enum TinyAsrWordTimes {
    /// How late the model writes a word after its sound, as measured by TinyASR's authors.
    private static let delay: TimeInterval = 0.32
    /// Words at most this many frames apart are made to touch.
    private static let maxClosedGap = 3
    private static let frameSamples = TinyAsrConfig.samplesPerOutputFrame
    private static let frameDuration = Double(frameSamples) / Double(TinyAsrConfig.sampleRate)

    /// - Parameters:
    ///   - speech: Speech ranges in samples, in order, or `nil` if unknown.
    ///   - start: End of the word before these.
    static func wordTimings(
        from tokens: [TokenTiming], speech: [Range<Int>]?, startingAt start: TimeInterval = 0
    ) -> [WordTiming] {
        let words = TinyAsrSegmenter.words(from: tokens)
        var spans: [Range<Int>] = []
        var previousEnd = frame(start)
        for word in words {
            let first = word.first?.startTime ?? 0
            let lastLetter = word.last { $0.token.contains { $0.isLetter || $0.isNumber } }?.startTime ?? first
            var start = max(frame(first - delay), previousEnd)
            var end = max(frame(lastLetter + frameDuration - delay), start + 1)
            if let speech {
                while end - start > 1, !isSpeech(start, in: speech) { start += 1 }
                while end - start > 1, !isSpeech(end - 1, in: speech) { end -= 1 }
            }
            spans.append(start..<end)
            previousEnd = end
        }
        for index in spans.indices.dropFirst()
        where spans[index].lowerBound - spans[index - 1].upperBound <= maxClosedGap {
            spans[index - 1] = spans[index - 1].lowerBound..<spans[index].lowerBound
        }
        return zip(words, spans).map { word, span in
            WordTiming(
                word: TinyAsrSegmenter.text(of: word), startTime: Double(span.lowerBound) * frameDuration,
                endTime: Double(span.upperBound) * frameDuration)
        }
    }

    private static func frame(_ time: TimeInterval) -> Int {
        Int((time / frameDuration).rounded())
    }

    private static func isSpeech(_ frame: Int, in speech: [Range<Int>]) -> Bool {
        let sample = frame * frameSamples
        var low = 0
        var high = speech.count
        while low < high {
            let middle = (low + high) / 2
            if speech[middle].upperBound <= sample { low = middle + 1 } else { high = middle }
        }
        return low < speech.count && speech[low].contains(sample)
    }
}
