#if TTS
import Foundation
import XCTest

@testable import FluidAudio

/// Inflect's chunker must count what the tokenizer counts: Unicode scalars,
/// where a combining mark is its own model symbol (#1227).
final class InflectChunkBudgetTests: XCTestCase {

    private var limit: Int {
        InflectConstants.phonemeLimit(
            encoderTokens: InflectConstants.encoderTokens, preferred: InflectConstants.maxPhonemeChunkChars)
    }

    func testPhonemeLimitKeepsInterspersedTokensInsideTheEncoder() {
        XCTAssertEqual(limit, 240)
        XCTAssertEqual(InflectConstants.phonemeLimit(encoderTokens: 512, preferred: 1000), 255)
        XCTAssertEqual(InflectSymbols.intersperse([Int32](repeating: 1, count: 255)).count, 511)
        XCTAssertEqual(InflectConstants.phonemeLimit(encoderTokens: 3, preferred: 10), 1)
        XCTAssertEqual(InflectConstants.phonemeLimit(encoderTokens: 2, preferred: 10), 0)
        XCTAssertEqual(InflectConstants.phonemeLimit(encoderTokens: 512, preferred: 0), 0)
    }

    func testSyllabicConsonantsFitTheEncoder() {
        // 319 Characters, 359 scalars: the Character-counted chunker produced a 535-token chunk.
        let phrase = "ə ˈlɪtl̩ ˈkɒtn̩ ˈbʌtn̩ ənd ə ˈbɒtl̩"
        let ipa = Array(repeating: phrase, count: 10).joined(separator: " ")
        let chunks = PhonemeChunker.chunkByUnicodeScalars(ipa, maxScalars: limit)
        XCTAssertGreaterThan(chunks.count, 1)
        for chunk in chunks {
            XCTAssertLessThanOrEqual(chunk.unicodeScalars.count, limit)
            XCTAssertLessThanOrEqual(InflectSymbols.encode(chunk).count, InflectConstants.encoderTokens)
        }
        XCTAssertEqual(chunks.joined(separator: " "), ipa, "no phoneme is lost or reordered")
    }

    func testCombiningMarkNeverStartsAChunk() {
        // 128 Characters, 256 scalars, no boundary anywhere: a scalar-counted hard
        // split must still keep each mark with its base.
        let ipa = String(repeating: "n\u{0329}", count: 128)
        let chunks = PhonemeChunker.chunkByUnicodeScalars(ipa, maxScalars: limit)
        XCTAssertEqual(chunks.count, 2)
        for chunk in chunks {
            XCTAssertLessThanOrEqual(InflectSymbols.encode(chunk).count, InflectConstants.encoderTokens)
            XCTAssertNotEqual(chunk.unicodeScalars.first, "\u{0329}")
            XCTAssertEqual(chunk.unicodeScalars.count % 2, 0, "every n keeps its syllabic mark")
        }
        XCTAssertEqual(chunks.joined(), ipa)
    }

    func testAGraphemeThatDoesNotFitMovesWhole() {
        let ipa = String(repeating: "a", count: 239) + "n\u{0329}"
        let chunks = PhonemeChunker.chunkByUnicodeScalars(ipa, maxScalars: 240)
        XCTAssertEqual(chunks, [String(repeating: "a", count: 239), "n\u{0329}"])
    }

    func testCharacterWeightedChunkingMatchesTheDefaultForPlainText() {
        let ipa = Array(repeating: "ðɪs ɪz ə ˈtɛst,", count: 40).joined(separator: " ")
        let plain = PhonemeChunker.chunk(ipa, maxLength: 240)
        let scalar = PhonemeChunker.chunkByUnicodeScalars(ipa, maxScalars: 240)
        XCTAssertEqual(plain, scalar, "without combining marks both measures agree")
    }
}
#endif
