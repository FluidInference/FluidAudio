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

    /// One 32-word sentence with three clauses (175 scalars), as the English frontend
    /// phonemizes it: well over the 62-phoneme bucket, under the 510-phoneme chain cap.
    static let storm =
        "ɔlðˈO ðə stˈɔɹm hæd pˈæst bI mˈɪdnIt, ðə ɹˈɪvəɹ kˈɛpt ɹˈIzɪŋ fɔɹ tˈu mˈɔɹ dˈAz, "
        + "ænd ðə tˈWn kˈWnsəl fˈInəli ˈɔɹdəɹd ˈɛvɹiwˌʌn lˈɪvɪŋ nˌɪɹ ði ˈOld mˈɪl tu mˈuv tu hˈIəɹ ɡɹˈWnd."

    private func scalars(_ phonemes: String) -> [Character] {
        phonemes.unicodeScalars.map(Character.init)
    }

    private func chunks(
        _ phonemes: String, maxLength: Int = KokoroAneSentenceChunker.v3MaxPhonemes,
        hardLimit: Int = KokoroAneConstants.maxPhonemeLength
    ) -> [String] {
        let characters = scalars(phonemes)
        return KokoroAneSentenceChunker.chunkRanges(characters, maxLength: maxLength, hardLimit: hardLimit).map {
            String(characters[$0])
        }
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
        // U+200B is trimmed like whitespace, as PhonemeChunker trims it.
        XCTAssertEqual(chunks("\u{200B}həlˈoʊ.\u{200B} wˈɜːld.\u{200B}"), ["həlˈoʊ.\u{200B} wˈɜːld."])
    }

    func testCapCountsUnicodeScalars() {
        // `ɑ̃` is two scalars. Two 31-scalar sentences (16 Characters each) are 63 scalars
        // joined, so they do not pack; two 29-scalar sentences (59 joined) do.
        let wide = String(repeating: "ɑ̃", count: 15) + "."
        XCTAssertEqual(chunks(wide + " " + wide), [wide, wide])
        let narrow = String(repeating: "ɑ̃", count: 14) + "."
        XCTAssertEqual(chunks(narrow + " " + narrow), [narrow + " " + narrow])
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
        // A trailing fragment without a mark is its own unit and keeps no mark: it packs
        // with the sentence before it while that fits, else it is its own chunk.
        XCTAssertEqual(chunks(a + " " + "abcd abcd"), [a + " " + "abcd abcd"])
        XCTAssertEqual(chunks(sentence(60) + " " + "abcd abcd"), [sentence(60), "abcd abcd"])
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

    // MARK: - Sentences past the bucket

    func testLongSentenceIsNeverCutAtClausesOrWords() {
        // Clauses and words are no boundary: the whole sentence is one pass.
        let clauses = [sentence(30, mark: ","), sentence(28, mark: ";"), sentence(40, mark: ",")]
        let long = clauses.joined(separator: " ") + " " + sentence(20)
        XCTAssertEqual(chunks(long), [long])
        let words = Array(repeating: "abcd", count: 20).joined(separator: " ") + "."
        XCTAssertEqual(chunks(words), [words])
        // No boundary at all: still whole, up to the chain's cap.
        XCTAssertEqual(chunks(String(repeating: "a", count: 130)).map(\.count), [130])
        XCTAssertEqual(chunks(Self.storm), [Self.storm])
        XCTAssertEqual(Self.storm.unicodeScalars.count, 175)
    }

    func testLongSentenceNeverPacksWithItsNeighbours() {
        let short = sentence(20)
        let long = sentence(30, mark: ",") + " " + sentence(50, mark: ",") + " " + sentence(10)
        // The short sentences before and after stay their own chunks; the long one is whole.
        XCTAssertEqual(chunks(short + " " + long + " " + short), [short, long, short])
        // Short sentences on either side still pack with each other, not across the long one.
        let pair = sentence(20) + " " + sentence(20, mark: "!")
        XCTAssertEqual(chunks(pair + " " + long + " " + pair), [pair, long, pair])
    }

    func testOnlyTheChainCapCutsASentence() {
        // 520 scalars of words with a final mark: cut once at a word boundary at or
        // before 510 (PhonemeChunker), the remainder its own chunk.
        let words = Array(repeating: "abcd", count: 104).joined(separator: " ") + "."
        XCTAssertEqual(words.unicodeScalars.count, 520)
        let result = chunks(words)
        XCTAssertEqual(result.count, 2)
        XCTAssertEqual(result.joined(separator: " "), words)
        XCTAssertLessThanOrEqual(result[0].unicodeScalars.count, 510)
        XCTAssertTrue(result.allSatisfy { !$0.hasPrefix(" ") && !$0.hasSuffix(" ") })
        // Exactly the cap stays whole; one over is cut.
        XCTAssertEqual(chunks(String(repeating: "a", count: 510)).map(\.count), [510])
        XCTAssertEqual(chunks(String(repeating: "a", count: 511)).map(\.count), [510, 1])
        // A smaller hard limit cuts there, and the pieces never pack with neighbours.
        let short = sentence(20)
        XCTAssertEqual(
            chunks(short + " " + sentence(130) + " " + short, hardLimit: 70).map(\.count), [20, 69, 60, 20])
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
        // Both chunkers trim alike.
        let padded = "\u{200B} \(Self.storm) \n"
        XCTAssertEqual(KokoroAneManager.chunks(of: padded, sources: nil, version: .v3).map(\.phonemes), [Self.storm])
        XCTAssertEqual(
            KokoroAneManager.chunks(of: padded, sources: nil, version: .legacy).map(\.phonemes), [Self.storm])
    }
}
#endif
