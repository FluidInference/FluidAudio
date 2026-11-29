#if TTS
import Foundation
import XCTest

@testable import FluidAudio

final class KokoroAneSentenceChunkerTests: XCTestCase {

    /// The eight Harvard sentences as the English frontend phonemizes them (320 scalars).
    static let paragraph =
        "ði bˈɜɹʧ kənˈu slˈɪd ˌɔn ði smˈuð plˈæŋks. ɡlˈu ði ʃˈit tu ði dˈɑɹk blˈu bˈækɡɹˌWnd. "
        + "ɪts ˈizi tu tˈɛl ði dˈɛpθ ʌv A wˈɛl. ðiz dˈAz A ʧˈɪkən lˈɛɡ ɪz A ɹˈɛɹ dˈɪʃ. "
        + "ɹˈIs ɪz ˈɔfᵊn sˈɜɹvd ɪn ɹˈWnd bˈOlz. ði ʤˈus ʌv lˈɛmənz mˈAks fˈIn pˈʌnʧ. "
        + "ði bˈɑks wʌz θɹˈOn bəsˈId ði pˈɑɹkt tɹˈʌk. ði hˈɔɡz wɜɹ fˈɛd ʧˈɑpt kˈɔɹn ænd ɡˈɑɹbɪʤ."

    private func scalars(_ phonemes: String) -> [Character] {
        phonemes.unicodeScalars.map(Character.init)
    }

    private func chunks(_ phonemes: String, maxLength: Int = KokoroAneSentenceChunker.v3MaxPhonemes) -> [String] {
        let characters = scalars(phonemes)
        return KokoroAneSentenceChunker.chunkRanges(characters, maxLength: maxLength).map { String(characters[$0]) }
    }

    /// A sentence of `length` scalars ending in `mark`: words of four letters.
    private func sentence(_ length: Int, mark: Character = ".", letter: Character = "a") -> String {
        var text = ""
        while text.unicodeScalars.count < length - 1 {
            if !text.isEmpty { text += " " }
            text += String(repeating: letter, count: min(4, length - 1 - text.unicodeScalars.count))
        }
        return text + String(mark)
    }

    // MARK: - Fits

    func testInputWithinTheCapIsOneTrimmedChunk() {
        XCTAssertEqual(chunks("  həlˈoʊ wˈɜːld.  "), ["həlˈoʊ wˈɜːld."])
        XCTAssertEqual(chunks(sentence(62)).count, 1)
        XCTAssertEqual(chunks("   "), [])
        XCTAssertEqual(chunks(""), [])
    }

    func testCapCountsUnicodeScalars() {
        // `ɑ̃` is two scalars: 31 of them are 62 scalars and fit, 32 do not.
        XCTAssertEqual(chunks(String(repeating: "ɑ̃", count: 31)).count, 1)
        XCTAssertEqual(chunks(String(repeating: "ɑ̃", count: 32)).count, 2)
    }

    // MARK: - Sentences

    func testShortSentencesMergeWhileTheyFit() {
        let a = sentence(20)
        let b = sentence(30, mark: "!")
        let c = sentence(25, mark: "?")
        let d = sentence(40)
        // a + b is 51 scalars; c would make it 77, so c starts a chunk; c + d is 66.
        XCTAssertEqual(chunks([a, b, c, d].joined(separator: " ")), [a + " " + b, c, d])
    }

    func testSentencePunctuationStaysWithItsSentence() {
        let a = sentence(40)
        let b = sentence(40, mark: "?")
        let result = chunks(a + " " + b + "!")
        XCTAssertEqual(result, [a, b + "!"])
        // Closing marks attach to the sentence: `.”` ends the first chunk.
        let quoted = "“" + sentence(38) + "”" + " " + sentence(40)
        XCTAssertEqual(chunks(quoted).first, "“" + sentence(38) + "”")
    }

    func testHarvardParagraphIsOneSentencePerChunk() {
        let result = chunks(Self.paragraph)
        XCTAssertEqual(result.count, 8)
        for chunk in result {
            XCTAssertLessThanOrEqual(chunk.unicodeScalars.count, 62)
            XCTAssertTrue(chunk.hasSuffix("."))
            XCTAssertFalse(chunk.hasPrefix(" "))
        }
        XCTAssertEqual(result.joined(separator: " "), Self.paragraph)
        XCTAssertEqual(result[2], "ɪts ˈizi tu tˈɛl ði dˈɛpθ ʌv A wˈɛl.")
        // A larger cap packs pairs of sentences.
        let pairs = chunks(Self.paragraph, maxLength: 100)
        XCTAssertEqual(pairs.count, 4)
        XCTAssertEqual(pairs.joined(separator: " "), Self.paragraph)
    }

    // MARK: - Clauses and words

    func testLongSentenceSplitsAtClausesThenWords() {
        let clauses = [sentence(30, mark: ","), sentence(28, mark: ";"), sentence(40, mark: ",")]
        let long = clauses.joined(separator: " ") + " " + sentence(20)
        // 30 + 1 + 28 = 59 fits; the 40-scalar clause and the 20-scalar tail make 61.
        XCTAssertEqual(
            chunks(long), [clauses[0] + " " + clauses[1], clauses[2] + " " + sentence(20)])

        // A clause with no clause punctuation falls back to whitespace boundaries.
        let words = Array(repeating: "abcd", count: 20).joined(separator: " ") + "."
        let result = chunks(words)
        XCTAssertEqual(result.count, 2)
        XCTAssertEqual(result.joined(separator: " "), words)
        XCTAssertTrue(result.allSatisfy { $0.unicodeScalars.count <= 62 && !$0.hasPrefix(" ") && !$0.hasSuffix(" ") })

        // No boundary at all: hard split at the cap.
        let run = String(repeating: "a", count: 130)
        XCTAssertEqual(chunks(run).map(\.count), [62, 62, 6])
    }

    func testClausePiecesMergeWithNeighbouringSentences() {
        let short = sentence(20)
        let clauses = [sentence(30, mark: ","), sentence(50, mark: ",")]
        let long = clauses.joined(separator: " ") + " " + sentence(10)
        // The long sentence is packed on its own first ([30], [50 + 10]); the leading
        // short sentence then merges with its first piece (20 + 1 + 30 = 51).
        XCTAssertEqual(chunks(short + " " + long), [short + " " + clauses[0], clauses[1] + " " + sentence(10)])
    }

    // MARK: - Manager chunks

    func testManagerChunksKeepPauseOffsetsAndMandarinSources() throws {
        // Mandarin: `、` and `。` reach the vocab as `, ` and `. ` with their sources.
        let clause = "ㄋㄧ2ㄏㄠ3, "
        let sentenceText = clause + clause + "ㄕ十4ㄐㄝ4. "
        let phonemes = String(repeating: sentenceText, count: 8)
        var sources: [Int: Character] = [:]
        for (offset, scalar) in phonemes.unicodeScalars.enumerated() {
            if scalar == "," { sources[offset] = "、" }
            if scalar == "." { sources[offset] = "。" }
        }
        let vocab = KokoroAneVocab(map: [
            "ㄋ": 100, "ㄧ": 101, "ㄏ": 102, "ㄠ": 103, "ㄕ": 104, "十": 105, "ㄐ": 106, "ㄝ": 107,
            "2": 20, "3": 30, "4": 40, ",": 3, ".": 4, " ": 16,
        ])
        let pauses: [Character: Int32] = ["、": 12, "。": 20]
        let whole = KokoroAnePauses.spans(phonemes: phonemes, vocab: vocab, sources: sources, pauses: pauses)
        XCTAssertEqual(whole.count, 24)

        let chunks = KokoroAneManager.chunks(of: phonemes, sources: sources, version: .v3)
        let ranges = KokoroAneSentenceChunker.chunkRanges(scalars(phonemes))
        XCTAssertEqual(chunks.count, 4, "two 23-scalar sentences fit a 62-scalar chunk")
        XCTAssertEqual(ranges.count, chunks.count)
        var seen = 0
        for (range, chunk) in zip(ranges, chunks) {
            let characters = Array(chunk.phonemes.unicodeScalars)
            XCTAssertEqual(characters.count, range.count)
            XCTAssertLessThanOrEqual(characters.count, 62)
            XCTAssertEqual(characters.last, ".")
            let rebased = try XCTUnwrap(chunk.sources)
            for (position, mark) in rebased {
                XCTAssertEqual(characters[position], mark == "、" ? "," : ".")
                XCTAssertEqual(sources[position + range.lowerBound], mark)
            }
            let spans = KokoroAnePauses.spans(phonemes: chunk.phonemes, vocab: vocab, sources: rebased, pauses: pauses)
            // Marks inside the chunk keep their pause; the final `.` has no trailing space.
            XCTAssertEqual(spans.map(\.frames), [12, 12, 20, 12, 12, 20])
            for span in spans {
                // The same mark, with the same pause, in the single pass.
                let match = whole.first { $0.scalars.lowerBound == span.scalars.lowerBound + range.lowerBound }
                XCTAssertNotNil(match, "span \(span) has no counterpart in the single pass")
                XCTAssertEqual(match?.frames, span.frames)
                seen += 1
            }
        }
        XCTAssertEqual(seen, whole.count)
        XCTAssertEqual(chunks.compactMap(\.sources).reduce(0) { $0 + $1.count }, sources.count)
    }

    func testLegacyChunksAreUnchanged() {
        // Legacy keeps the 510 cap: the 320-scalar paragraph is a single pass.
        let legacy = KokoroAneManager.chunks(of: Self.paragraph, sources: nil, version: .legacy)
        XCTAssertEqual(legacy.map(\.phonemes), [Self.paragraph])
        XCTAssertEqual(KokoroAneManager.chunks(of: Self.paragraph, sources: nil, version: .v3).count, 8)
    }
}
#endif
