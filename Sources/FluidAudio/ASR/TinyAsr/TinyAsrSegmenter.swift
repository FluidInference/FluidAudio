import Foundation

/// Decides where a full window of a long recording is cut.
enum TinyAsrSegmenter {
    /// A word as its tokens.
    typealias Word = [TokenTiming]

    struct Cut: Equatable {
        /// Words kept from this window.
        let wordCount: Int
        /// Sample the next window continues from.
        let sample: Int
        /// Audio before `sample` the next window hears again.
        let contextSamples: Int
    }

    private static let sentenceEnds: Set<Character> = [".", "?", "!", "…", "।", "؟", "۔"]
    private static let closingQuotes: Set<Character> = ["\"", "»"]

    /// Tokens grouped into words; `▁` starts a word.
    static func words(from tokens: [TokenTiming]) -> [Word] {
        var words: [Word] = []
        for token in tokens {
            if words.isEmpty || token.token.hasPrefix("▁") {
                words.append([token])
            } else {
                words[words.count - 1].append(token)
            }
        }
        return words.filter { !text(of: $0).isEmpty }
    }

    /// The words that start at `time` or later, give or take half a frame.
    static func words(_ words: [Word], startingAt time: TimeInterval) -> [Word] {
        words.filter { ($0.first?.startTime ?? 0) >= time - 0.02 }
    }

    /// Where to cut: after the last sentence end, else at the longest pause. The last word is never kept, since the
    /// window may have ended inside it.
    static func cut(_ words: [Word], position: Int, windowEnd: Int) -> Cut {
        guard words.count >= 2 else {
            return cutNearSilence(words.first, position: position, windowEnd: windowEnd)
        }
        let candidates = words.indices.dropLast()
        if let index = candidates.last(where: { endsSentence(words[$0]) }) {
            return cut(words, after: index, contextSamples: TinyAsrConfig.sentenceContextSamples)
        }
        let longest = candidates.max { pause(words, after: $0) < pause(words, after: $1) }
        let hasPause = longest.map { pause(words, after: $0) > 0.001 } ?? false
        let index = hasPause ? longest ?? words.count - 2 : words.count - 2
        return cut(words, after: index, contextSamples: TinyAsrConfig.pauseContextSamples)
    }

    /// The cut for a window with at most one word. Speech may have started just before the window ended, so its last
    /// second is heard again, along with a word that reaches into it. A word right at `position` is kept, as the next
    /// window has to start after it.
    private static func cutNearSilence(_ word: Word?, position: Int, windowEnd: Int) -> Cut {
        let context = TinyAsrConfig.sentenceContextSamples
        let tail = windowEnd - context
        let rate = Double(TinyAsrConfig.sampleRate)
        guard let word, let first = word.first, let last = word.last else {
            return Cut(wordCount: 0, sample: tail, contextSamples: context)
        }
        let beforeWord = Int(first.startTime * rate) - context / 2
        guard Int(last.startTime * rate) >= tail, beforeWord > position else {
            return Cut(wordCount: 1, sample: tail, contextSamples: context)
        }
        return Cut(wordCount: 0, sample: min(beforeWord, tail), contextSamples: context)
    }

    private static func cut(_ words: [Word], after index: Int, contextSamples: Int) -> Cut {
        let end = words[index].last?.startTime ?? 0
        let start = words[index + 1].first?.startTime ?? end
        let frame = ((end + start) / 2 * Double(TinyAsrConfig.sampleRate) / Double(samplesPerFrame)).rounded()
        return Cut(wordCount: index + 1, sample: Int(frame) * samplesPerFrame, contextSamples: contextSamples)
    }

    private static let samplesPerFrame = TinyAsrConfig.samplesPerOutputFrame

    private static func pause(_ words: [Word], after index: Int) -> TimeInterval {
        (words[index + 1].first?.startTime ?? 0) - (words[index].last?.startTime ?? 0)
    }

    private static func endsSentence(_ word: Word) -> Bool {
        var text = text(of: word)
        if let last = text.last, closingQuotes.contains(last) { text.removeLast() }
        return text.last.map(sentenceEnds.contains) ?? false
    }

    static func text(of word: Word) -> String {
        word.map(\.token).joined().replacingOccurrences(of: "▁", with: "")
    }
}
