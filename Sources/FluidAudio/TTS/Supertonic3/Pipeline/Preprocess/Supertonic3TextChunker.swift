#if TTS
import Foundation

/// Long-text chunker that mirrors `chunkText()` from the upstream Supertonic
/// reference `Helper.swift`.
///
/// The chunker splits by paragraphs first, then by sentences (abbreviation-
/// aware), then by commas, and finally falls back to whitespace and word
/// boundaries so individual chunks never exceed the configured `maxLen`.
/// Japanese has no spaces, so its full-width `。！？` and `、` end a sentence
/// or clause on their own. The default
/// cap is 110 characters for Latin-script input and 90 characters for CJK
/// (Korean / Japanese), matching `Supertonic3Constants.maxChunkLengthLatin`
/// / `maxChunkLengthCJK` (sized to fit the fixed `textTFixed = 128` window
/// after NFKD expansion and `<lang>…</lang>` wrapping).
enum Supertonic3TextChunker {

    private static let abbreviations: [String] = [
        "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "Sr.", "Jr.",
        "St.", "Ave.", "Rd.", "Blvd.", "Dept.", "Inc.", "Ltd.",
        "Co.", "Corp.", "etc.", "vs.", "i.e.", "e.g.", "Ph.D.",
    ]

    /// ASCII comma, and the Japanese (`、`) and full-width (`，`) ones.
    private static let commas: Set<Character> = [",", "\u{3001}", "\u{FF0C}"]

    static func chunk(text rawText: String, maxLen: Int) -> [String] {
        let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            return []
        }

        let paragraphs = splitParagraphs(trimmed)
        var chunks: [String] = []

        for paragraph in paragraphs {
            let para = paragraph.trimmingCharacters(in: .whitespacesAndNewlines)
            if para.isEmpty { continue }

            if para.count <= maxLen {
                chunks.append(para)
                continue
            }

            packSentences(para, maxLen: maxLen, into: &chunks)
        }

        return chunks
    }

    // MARK: - Paragraph split (blank line boundary)

    private static func splitParagraphs(_ text: String) -> [String] {
        guard let regex = try? NSRegularExpression(pattern: "\\n\\s*\\n") else {
            return [text]
        }
        let nsrange = NSRange(text.startIndex..., in: text)
        var lastEnd = text.startIndex
        var paragraphs: [String] = []

        regex.enumerateMatches(in: text, range: nsrange) { match, _, _ in
            if let match = match, let r = Range(match.range, in: text) {
                paragraphs.append(String(text[lastEnd..<r.lowerBound]))
                lastEnd = r.upperBound
            }
        }
        if lastEnd < text.endIndex {
            paragraphs.append(String(text[lastEnd...]))
        }
        return paragraphs.isEmpty ? [text] : paragraphs
    }

    // MARK: - Sentence packing (with comma + word fallbacks)

    private static func packSentences(
        _ paragraph: String, maxLen: Int, into chunks: inout [String]
    ) {
        let sentences = splitSentences(paragraph)
        var current = ""
        var separator = ""

        for sentence in sentences {
            let trimmed = sentence.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }

            if trimmed.count > maxLen {
                flush(&current, into: &chunks)
                packCommas(trimmed, maxLen: maxLen, into: &chunks)
                continue
            }

            if current.count + trimmed.count + separator.count > maxLen, !current.isEmpty {
                chunks.append(current)
                current = ""
            }
            current = current.isEmpty ? trimmed : current + separator + trimmed
            separator = sentence.last?.isWhitespace == true ? " " : ""
        }
        flush(&current, into: &chunks)
    }

    private static func packCommas(
        _ sentence: String, maxLen: Int, into chunks: inout [String]
    ) {
        var current = ""
        var separator = ""
        for (rawPart, comma) in splitAtCommas(sentence) {
            let part = rawPart.trimmingCharacters(in: .whitespacesAndNewlines)
            if part.isEmpty { continue }

            if part.count > maxLen {
                flush(&current, into: &chunks)
                packWords(part, maxLen: maxLen, into: &chunks)
                continue
            }

            if current.count + part.count + separator.count > maxLen, !current.isEmpty {
                chunks.append(current)
                current = ""
            }
            current = current.isEmpty ? part : current + separator + part
            separator = comma == "," ? ", " : String(comma)
        }
        flush(&current, into: &chunks)
    }

    /// Split at commas, except one between two digits: it belongs to a number
    /// (`3,500`, or `12,50` in languages with a decimal comma). Each part comes
    /// with the comma that follows it.
    private static func splitAtCommas(_ sentence: String) -> [(part: String, comma: Character)] {
        let chars = Array(sentence)
        var parts: [(part: String, comma: Character)] = []
        var current = ""

        for (i, char) in chars.enumerated() {
            let isInsideNumber =
                i > 0 && chars[i - 1].isNumber && i + 1 < chars.count && chars[i + 1].isNumber
            guard commas.contains(char), !isInsideNumber else {
                current.append(char)
                continue
            }
            parts.append((current, char))
            current = ""
        }
        parts.append((current, ","))
        return parts
    }

    private static func packWords(
        _ phrase: String, maxLen: Int, into chunks: inout [String]
    ) {
        var current = ""
        for word in phrase.split(whereSeparator: { $0.isWhitespace }) {
            var w = String(word)
            if w.count > maxLen {
                flush(&current, into: &chunks)
                w = packUnspacedRun(w, maxLen: maxLen, into: &chunks)
            }
            if current.count + w.count + 1 > maxLen, !current.isEmpty {
                chunks.append(current)
                current = ""
            }
            current = current.isEmpty ? w : "\(current) \(w)"
        }
        flush(&current, into: &chunks)
    }

    /// Cut a run without spaces that is longer than `maxLen` (Japanese, a URL)
    /// before the last word that starts within the cap, or at the cap if there
    /// is none. Returns the rest, which fits.
    private static func packUnspacedRun(
        _ run: String, maxLen: Int, into chunks: inout [String]
    ) -> String {
        var wordStarts: [Int] = []
        run.enumerateSubstrings(in: run.startIndex..., options: [.byWords, .substringNotRequired]) {
            _, range, _, _ in
            wordStarts.append(run.distance(from: run.startIndex, to: range.lowerBound))
        }

        let chars = Array(run)
        var start = 0
        while chars.count - start > maxLen {
            let end = wordStarts.last { $0 > start && $0 <= start + maxLen } ?? start + maxLen
            chunks.append(String(chars[start..<end]))
            start = end
        }
        return String(chars[start...])
    }

    @inline(__always)
    private static func flush(_ buffer: inout String, into chunks: inout [String]) {
        let trimmed = buffer.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            chunks.append(trimmed)
        }
        buffer = ""
    }

    // MARK: - Sentence boundary detection (abbreviation aware)

    /// `.!?` end a sentence when whitespace follows. The full-width `。！？` need
    /// none, but a closing bracket after them continues it (`「…か？」と言われた`).
    private static func splitSentences(_ text: String) -> [String] {
        guard let regex = try? NSRegularExpression(pattern: "[.!?]\\s+|[。！？]+(?![。！？」』）])\\s*") else {
            return [text]
        }
        let nsrange = NSRange(text.startIndex..., in: text)
        let matches = regex.matches(in: text, range: nsrange)
        if matches.isEmpty { return [text] }

        var sentences: [String] = []
        var lastEnd = text.startIndex

        for match in matches {
            guard let matchRange = Range(match.range, in: text) else { continue }
            let beforePunc = String(text[lastEnd..<matchRange.lowerBound])
            guard let puncRange = Range(NSRange(location: match.range.location, length: 1), in: text)
            else { continue }
            let punc = String(text[puncRange])
            let combined = beforePunc.trimmingCharacters(in: .whitespaces) + punc

            let isAbbreviation = abbreviations.contains { combined.hasSuffix($0) }
            if !isAbbreviation {
                sentences.append(String(text[lastEnd..<matchRange.upperBound]))
                lastEnd = matchRange.upperBound
            }
        }
        if lastEnd < text.endIndex {
            sentences.append(String(text[lastEnd...]))
        }
        return sentences.isEmpty ? [text] : sentences
    }
}
#endif
