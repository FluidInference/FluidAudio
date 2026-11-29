#if TTS
import Foundation

/// How the ANE-v3 text API groups whole sentences into passes (``KokoroAneSentenceChunker``).
/// Sentences are never cut; a policy only decides which consecutive sentences share a pass.
public enum KokoroAneChunkPolicy: Sendable, Equatable {
    /// One sentence per pass. The first audio arrives after the first sentence alone; every pass pays
    /// its own fixed cost (Albert, PostAlbert, Prosody, the decoder bucket's padding).
    case sentencePerChunk
    /// Consecutive sentences share a pass while their predicted frames fit the largest decoder bucket
    /// on this device (``KokoroAneSentenceChunker/packCap(frames:speed:)``). Fewest passes, lowest total
    /// latency; the first audio waits for the whole first pass.
    case packed
    /// The first pass is the first sentence alone, so the first audio arrives as early as
    /// ``sentencePerChunk`` delivers it; the rest is ``packed``. The default.
    case firstSentenceThenPacked
}

/// Sentence-sized chunking for the ANE-v3 runtime (``KokoroAneVersion/v3``).
///
/// A pass whose acoustic frames fit a decoder bucket runs the masked decoder and the fast generator
/// (GPU route) or the folded all-ANE generator (Metal-free route): ~0.26 ms per bucket frame against the
/// base Noise/Vocoder/Tail chain's ~0.9 ms per frame, which also scales worse than linearly with length.
/// The frames are only known after PostAlbert, so the text API packs sentences by predicted frames
/// (``estimatedFrames(phonemes:speed:)``) up to the largest bucket on disk: 240 frames (6 s) with the
/// pinned 100-240 pairs (``KokoroAneV3Assets/bucketPairs``), 200 with the 120/160/200 of `7b391e2d`. A chunk
/// whose real frames overshoot the bucket set takes the base chain, correct and slower; one under its
/// estimate takes the smallest bucket that holds it. ``v3MaxPhonemes`` is the cap where no frame estimate
/// applies: the Japanese and Mandarin frontends (not calibrated) and a route without decoder buckets.
///
/// Boundaries are taken at sentence punctuation only. Consecutive sentences are packed
/// while they fit the cap (``KokoroAneChunkPolicy``); a sentence longer than the cap is emitted whole,
/// so its prosody is never cut at a clause or a word: it runs one pass through the static
/// `KokoroAlbert_128` bucket or the flexible base Albert (loaded on demand) and, past the largest
/// decoder bucket, the base chain. Only a sentence past the chain's own input cap (`hardLimit`, 510
/// phonemes) is cut, by ``PhonemeChunker``'s whitespace / boundary rules. Every chunk is trimmed of
/// surrounding whitespace and, when it was cut after a mark, ends with that mark, so
/// Kokoro predicts the pause for it inside the chunk; the last chunk keeps whatever the
/// text ends with.
///
/// Operates on the resolved phoneme string, as ``PhonemeChunker`` does: the Mandarin and
/// Japanese frontends map fullwidth marks to the ASCII marks below, and English number
/// forms are already spelled out, so a `.` is never a decimal point here.
enum KokoroAneSentenceChunker {

    /// The 64-token static Albert bucket less BOS and EOS: the packing cap where no frame estimate
    /// applies (``packCap(frames:speed:)``). With the pinned 200-frame bucket alone, two sentences
    /// packed to 94 phonemes made 251 frames and fell to the base chain (178 ms) where two folded passes
    /// took 109 ms; packing only won while the pair stayed under 200 frames (M5 Pro, `.aneTailCpu`,
    /// folded generator, medians of 5), which is what the frame estimate now checks.
    static let v3MaxPhonemes = 62

    /// Marks that end a sentence.
    static let sentencePunctuation: Set<Character> = [".", "!", "?"]

    // MARK: - Predicted frames

    /// Acoustic frames a pass spends per phoneme at speed 1, English `af_heart`, as a bound: the fit over
    /// 71 sentences (7-175 phonemes, Harvard list, Austen, conversational) through PostAlbert on an M5 Pro
    /// is 20.5 + 2.31 per phoneme (residual std 7 frames, max +19); 25 + 2.5 per phoneme covers 70 of
    /// them, the exception a one-word sentence (7 phonemes, 56 frames), with 13 frames of margin at
    /// 240 frames.
    static let framesPerPhoneme = 2.5
    /// Frames of a pass that do not scale with its phonemes: Kokoro's utterance-initial silence (13-19
    /// frames on BOS), EOS and the final mark's pause. Not scaled by speed either: at speed 1.25 passes
    /// shrink to 0.85 of their length, not 0.8, because of them.
    static let fixedFrames = 25.0

    /// Predicted acoustic frames of a pass of `phonemes` phonemes at `speed` (the duration predictor's
    /// output is divided by speed): `fixedFrames + framesPerPhoneme * phonemes / speed`, rounded up.
    static func estimatedFrames(phonemes: Int, speed: Float) -> Int {
        guard phonemes > 0, speed.isFinite, speed > 0 else { return 0 }
        return Int((fixedFrames + framesPerPhoneme * Double(phonemes) / Double(speed)).rounded(.up))
    }

    /// Most phonemes a pass may hold for ``estimatedFrames(phonemes:speed:)`` to stay within `frames`
    /// at `speed`: 86 for 240 frames at speed 1, 70 for 200, 60 for 240 at speed 0.7. At least 1.
    static func packCap(frames: Int, speed: Float) -> Int {
        guard frames > 0, speed.isFinite, speed > 0 else { return 1 }
        let cap = Int(((Double(frames) - fixedFrames) * Double(speed) / framesPerPhoneme).rounded(.down))
        return max(1, cap)
    }

    // MARK: - Chunking

    /// Chunk `scalars` (one `Character` per Unicode scalar, as the vocab counts) into
    /// ranges of whole sentences packed to `maxLength` scalars, trimmed of surrounding
    /// whitespace. A sentence longer than `maxLength` is its own range, whole, up to
    /// `hardLimit` scalars; beyond that it is cut by ``PhonemeChunker``.
    /// Returns `[]` for blank input and a single range when the input already fits.
    static func chunkRanges(
        _ scalars: [Character], maxLength: Int = v3MaxPhonemes, hardLimit: Int = KokoroAneConstants.maxPhonemeLength
    ) -> [Range<Int>] {
        chunkRanges(scalars, policy: .packed, maxLength: maxLength, hardLimit: hardLimit)
    }

    /// ``chunkRanges(_:maxLength:hardLimit:)`` under `policy`: `.packed` packs every chunk to
    /// `maxLength`; `.sentencePerChunk` never packs (a trailing fragment without a mark is its own
    /// chunk too); `.firstSentenceThenPacked` leaves the first sentence alone and packs the rest.
    static func chunkRanges(
        _ scalars: [Character], policy: KokoroAneChunkPolicy, maxLength: Int = v3MaxPhonemes,
        hardLimit: Int = KokoroAneConstants.maxPhonemeLength
    ) -> [Range<Int>] {
        precondition(maxLength > 0, "maxLength must be positive")
        precondition(hardLimit >= maxLength, "hardLimit must not be below maxLength")
        guard let whole = trimmed(0..<scalars.count, in: scalars) else { return [] }
        // The cap of the chunk being built: 0 never packs.
        func cap(chunk index: Int) -> Int {
            switch policy {
            case .packed: return maxLength
            case .sentencePerChunk: return 0
            case .firstSentenceThenPacked: return index == 0 ? 0 : maxLength
            }
        }
        if whole.count <= cap(chunk: 0) { return [whole] }
        var chunks: [Range<Int>] = []
        var open: Range<Int>?
        for unit in split(whole, after: sentencePunctuation, in: scalars) {
            guard let sentence = trimmed(unit, in: scalars) else { continue }
            let limit = cap(chunk: chunks.count)
            if sentence.count > limit {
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
                merged.count <= limit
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
