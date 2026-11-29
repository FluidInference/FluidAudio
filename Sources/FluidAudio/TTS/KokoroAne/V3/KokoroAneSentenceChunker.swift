#if TTS
import Foundation

/// Sentence-sized chunking for the ANE-v3 runtime (``KokoroAneVersion/v3``).
///
/// The static Albert buckets take 32 and 64 tokens including BOS/EOS, so a chunk of at
/// most ``v3MaxPhonemes`` phonemes always runs Albert on the ANE buckets and never
/// through the flexible base graph. The base Vocoder/Noise/Tail chain also scales worse
/// than linearly with length, and on the GPU route only passes of 200 frames or fewer use
/// the fast vocoder, so one pass per sentence or two is faster than one pass per paragraph
/// and holds a fraction of the peak memory.
///
/// Boundaries are taken, in order of preference, at sentence punctuation, then clause
/// punctuation, then ``PhonemeChunker``'s whitespace / boundary rules (which hard-split a
/// run with no boundary at the cap). Consecutive sentences are merged while they fit;
/// a sentence past the cap is split at clauses, and its first and last pieces may still
/// merge with the neighbouring sentences. Every chunk is trimmed of surrounding
/// whitespace and ends with the punctuation it was cut after, so Kokoro predicts the
/// pause for that mark inside the chunk.
///
/// Operates on the resolved phoneme string, as ``PhonemeChunker`` does: the Mandarin and
/// Japanese frontends map fullwidth marks to the ASCII marks below, and English number
/// forms are already spelled out, so a `.` is never a decimal point here.
enum KokoroAneSentenceChunker {

    /// The largest static Albert bucket, 64 tokens, less BOS and EOS.
    static let v3MaxPhonemes = 62

    /// Marks that end a sentence.
    static let sentencePunctuation: Set<Character> = [".", "!", "?"]

    /// Marks that end a clause.
    static let clausePunctuation: Set<Character> = [",", ";", ":", "…", "—"]

    /// Chunk `scalars` (one `Character` per Unicode scalar, as the vocab counts) into
    /// ranges of at most `maxLength` scalars each, trimmed of surrounding whitespace.
    /// Returns `[]` for blank input and a single range when the input already fits.
    static func chunkRanges(_ scalars: [Character], maxLength: Int = v3MaxPhonemes) -> [Range<Int>] {
        precondition(maxLength > 0, "maxLength must be positive")
        guard let whole = trimmed(0..<scalars.count, in: scalars) else { return [] }
        if whole.count <= maxLength { return [whole] }
        return pack(split(whole, after: sentencePunctuation, in: scalars), maxLength: maxLength, in: scalars) {
            sentence in
            pack(split(sentence, after: clausePunctuation, in: scalars), maxLength: maxLength, in: scalars) { clause in
                PhonemeChunker.chunkRanges(Array(scalars[clause]), maxLength: maxLength).map {
                    ($0.lowerBound + clause.lowerBound)..<($0.upperBound + clause.lowerBound)
                }
            }
        }
    }

    /// `range` cut into consecutive units, each ending right after a mark in `marks` and
    /// any closing marks attached to it (`?!`, `.”`), so the whole of `range` is covered.
    static func split(_ range: Range<Int>, after marks: Set<Character>, in scalars: [Character]) -> [Range<Int>] {
        var units: [Range<Int>] = []
        var start = range.lowerBound
        var index = range.lowerBound
        while index < range.upperBound {
            guard marks.contains(scalars[index]) else {
                index += 1
                continue
            }
            var end = index + 1
            while end < range.upperBound, isMark(scalars[end]) { end += 1 }
            units.append(start..<end)
            start = end
            index = end
        }
        if start < range.upperBound { units.append(start..<range.upperBound) }
        return units
    }

    /// Greedy packing of consecutive `units`: a unit joins the open chunk while the
    /// trimmed span fits `maxLength`; a unit past the cap is replaced by
    /// `splitOversized(unit)` (trimmed pieces that each fit), whose first and last pieces
    /// may merge with the neighbouring units.
    private static func pack(
        _ units: [Range<Int>], maxLength: Int, in scalars: [Character],
        splitOversized: (Range<Int>) -> [Range<Int>]
    ) -> [Range<Int>] {
        var chunks: [Range<Int>] = []
        var open: Range<Int>?
        for unit in units {
            guard let unit = trimmed(unit, in: scalars) else { continue }
            let pieces = unit.count <= maxLength ? [unit] : splitOversized(unit)
            for piece in pieces {
                if let current = open, let merged = trimmed(current.lowerBound..<piece.upperBound, in: scalars),
                    merged.count <= maxLength
                {
                    open = merged
                } else {
                    if let current = open { chunks.append(current) }
                    open = piece
                }
            }
        }
        if let current = open { chunks.append(current) }
        return chunks
    }

    /// `range` without its leading and trailing whitespace; `nil` when nothing is left.
    static func trimmed(_ range: Range<Int>, in scalars: [Character]) -> Range<Int>? {
        var lower = range.lowerBound
        var upper = range.upperBound
        while lower < upper, scalars[lower].isWhitespace { lower += 1 }
        while upper > lower, scalars[upper - 1].isWhitespace { upper -= 1 }
        return lower < upper ? lower..<upper : nil
    }

    /// Punctuation that attaches to the mark before it: anything that is not a letter,
    /// digit (Mandarin tone) or whitespace.
    private static func isMark(_ character: Character) -> Bool {
        !character.isLetter && !character.isNumber && !character.isWhitespace
    }
}
#endif
