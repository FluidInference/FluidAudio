#if TTS
import Foundation

/// Sentence-sized chunking for the ANE-v3 runtime (``KokoroAneVersion/v3``).
///
/// The pinned static Albert buckets take 32 and 64 tokens including BOS/EOS, so a chunk of at
/// most ``v3MaxPhonemes`` phonemes runs Albert on the ANE buckets and never through the
/// flexible base graph (a `KokoroAlbert_128` bundle, where present, keeps a single sentence of
/// up to 126 phonemes there too). The base Vocoder/Noise/Tail chain also scales worse than
/// linearly with length, and the decoder buckets only serve passes of 200 frames or
/// fewer, so one pass per sentence or two is faster than one pass per paragraph and
/// holds a fraction of the peak memory.
///
/// Boundaries are taken at sentence punctuation only. Consecutive sentences are packed
/// while they fit the cap; a sentence longer than the cap is emitted whole, so its
/// prosody is never cut at a clause or a word: it runs one pass through the flexible
/// base Albert (loaded on demand) and, past 200 frames, the base chain. Only a sentence
/// past the chain's own input cap (`hardLimit`, 510 phonemes) is cut, by
/// ``PhonemeChunker``'s whitespace / boundary rules. Every chunk is trimmed of
/// surrounding whitespace and, when it was cut after a mark, ends with that mark, so
/// Kokoro predicts the pause for it inside the chunk; the last chunk keeps whatever the
/// text ends with.
///
/// Operates on the resolved phoneme string, as ``PhonemeChunker`` does: the Mandarin and
/// Japanese frontends map fullwidth marks to the ASCII marks below, and English number
/// forms are already spelled out, so a `.` is never a decimal point here.
enum KokoroAneSentenceChunker {

    /// The 64-token static Albert bucket less BOS and EOS. Not raised to 126 where a
    /// `KokoroAlbert_128` bucket is present: the chunk also has to fit the 200-frame decoder
    /// bucket, and a chunk above 62 phonemes usually does not. Two sentences packed to 94
    /// phonemes made 251 frames and fell to the base chain (178 ms) where two folded passes took
    /// 109 ms; three short sentences at 95 phonemes, 171 ms against 119 ms. Packing only won
    /// while the pair stayed under 200 frames (68 phonemes: 69 ms against 93 ms). The 128
    /// bucket serves the single sentence longer than this cap, which runs whole either way
    /// (M5 Pro, `.aneTailCpu`, folded generator, medians of 5).
    static let v3MaxPhonemes = 62

    /// Marks that end a sentence.
    static let sentencePunctuation: Set<Character> = [".", "!", "?"]

    /// Chunk `scalars` (one `Character` per Unicode scalar, as the vocab counts) into
    /// ranges of whole sentences packed to `maxLength` scalars, trimmed of surrounding
    /// whitespace. A sentence longer than `maxLength` is its own range, whole, up to
    /// `hardLimit` scalars; beyond that it is cut by ``PhonemeChunker``.
    /// Returns `[]` for blank input and a single range when the input already fits.
    static func chunkRanges(
        _ scalars: [Character], maxLength: Int = v3MaxPhonemes, hardLimit: Int = KokoroAneConstants.maxPhonemeLength
    ) -> [Range<Int>] {
        precondition(maxLength > 0, "maxLength must be positive")
        precondition(hardLimit >= maxLength, "hardLimit must not be below maxLength")
        guard let whole = trimmed(0..<scalars.count, in: scalars) else { return [] }
        if whole.count <= maxLength { return [whole] }
        var chunks: [Range<Int>] = []
        var open: Range<Int>?
        for unit in split(whole, after: sentencePunctuation, in: scalars) {
            guard let sentence = trimmed(unit, in: scalars) else { continue }
            if sentence.count > maxLength {
                // Never packed with a neighbour and never cut for the bucket; only the
                // chain's input cap cuts it, at PhonemeChunker's boundaries.
                if let current = open { chunks.append(current) }
                open = nil
                if sentence.count <= hardLimit {
                    chunks.append(sentence)
                } else {
                    chunks += PhonemeChunker.chunkRanges(Array(scalars[sentence]), maxLength: hardLimit).map {
                        ($0.lowerBound + sentence.lowerBound)..<($0.upperBound + sentence.lowerBound)
                    }
                }
                continue
            }
            if let current = open, let merged = trimmed(current.lowerBound..<sentence.upperBound, in: scalars),
                merged.count <= maxLength
            {
                open = merged
            } else {
                if let current = open { chunks.append(current) }
                open = sentence
            }
        }
        if let current = open { chunks.append(current) }
        return chunks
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

    /// `range` without its leading and trailing whitespace, by ``PhonemeChunker``'s
    /// rule, so the two chunkers trim alike; `nil` when nothing is left.
    static func trimmed(_ range: Range<Int>, in scalars: [Character]) -> Range<Int>? {
        PhonemeChunker.trimmed(range, in: scalars)
    }

    /// Punctuation that attaches to the mark before it: anything that is not a letter,
    /// digit (Mandarin tone) or whitespace.
    private static func isMark(_ character: Character) -> Bool {
        !character.isLetter && !character.isNumber && !character.isWhitespace
    }
}
#endif
