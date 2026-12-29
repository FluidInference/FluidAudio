import XCTest

@testable import FluidAudio

final class Supertonic3TextChunkerTests: XCTestCase {

    // MARK: - Trivial inputs

    func testEmptyInputReturnsNoChunks() {
        XCTAssertEqual(Supertonic3TextChunker.chunk(text: "", maxLen: 110), [])
        XCTAssertEqual(Supertonic3TextChunker.chunk(text: "   \n   ", maxLen: 110), [])
    }

    func testShortInputReturnsSingleChunkUnchanged() {
        let chunks = Supertonic3TextChunker.chunk(
            text: "Hello there.", maxLen: 110)
        XCTAssertEqual(chunks, ["Hello there."])
    }

    func testInputAtMaxLenBoundaryFitsInOneChunk() {
        let text = String(repeating: "a", count: 110)
        let chunks = Supertonic3TextChunker.chunk(text: text, maxLen: 110)
        XCTAssertEqual(chunks.count, 1)
        XCTAssertEqual(chunks.first?.count, 110)
    }

    // MARK: - Sentence packing

    func testSentencesAreCombinedUpToMaxLen() {
        let text = "One. Two. Three. Four."
        let chunks = Supertonic3TextChunker.chunk(text: text, maxLen: 110)
        XCTAssertEqual(chunks.count, 1)
    }

    func testLongSentenceTriggersBoundarySplit() {
        // Two sentences of ~60 chars each — together exceed maxLen=80, so the
        // packer should emit two chunks, one per sentence.
        let sentenceA = String(repeating: "a", count: 60) + "."
        let sentenceB = String(repeating: "b", count: 60) + "."
        let chunks = Supertonic3TextChunker.chunk(
            text: "\(sentenceA) \(sentenceB)", maxLen: 80)
        XCTAssertEqual(chunks.count, 2)
        XCTAssertTrue(chunks.allSatisfy { $0.count <= 80 })
    }

    // MARK: - Abbreviation awareness

    func testAbbreviationDoesNotSplitMidSentence() {
        // "Dr." should not be treated as a sentence terminator. The packer
        // should keep "Dr. Smith arrived early." as one sentence.
        let chunks = Supertonic3TextChunker.chunk(
            text: "Dr. Smith arrived early. Then he left.", maxLen: 110)
        XCTAssertEqual(chunks.count, 1)
        XCTAssertTrue(chunks[0].contains("Dr. Smith"))
        XCTAssertTrue(chunks[0].contains("Then he left."))
    }

    // MARK: - Comma fallback

    func testLongSentenceFallsBackToCommaBoundaries() {
        let parts = (0..<6).map { _ in String(repeating: "x", count: 18) }
        let sentence = parts.joined(separator: ", ") + "."
        let chunks = Supertonic3TextChunker.chunk(text: sentence, maxLen: 50)
        XCTAssertGreaterThan(chunks.count, 1)
        XCTAssertTrue(chunks.allSatisfy { $0.count <= 50 })
    }

    func testCommasInsideNumbersStayWithTheirDigits() {
        XCTAssertEqual(
            Supertonic3TextChunker.chunk(
                text: "The company sold 3,500,000 units in the last quarter, which is more than in any year before.",
                maxLen: Supertonic3Constants.maxChunkLengthLatin),
            [
                "The company sold 3,500,000 units in the last quarter",
                "which is more than in any year before.",
            ])
        // German writes a decimal comma.
        XCTAssertEqual(
            Supertonic3TextChunker.chunk(
                text: "Der Preis stieg im letzten Monat auf 12,50 Euro, obwohl die Nachfrage gesunken ist.",
                maxLen: Supertonic3Constants.maxChunkLengthLatin),
            [
                "Der Preis stieg im letzten Monat auf 12,50 Euro",
                "obwohl die Nachfrage gesunken ist.",
            ])
    }

    func testNumberIsNotCutBetweenChunks() {
        XCTAssertEqual(
            Supertonic3TextChunker.chunk(
                text: "The stadium was full last night and the attendance was reported as 12,500 people.",
                maxLen: Supertonic3Constants.maxChunkLengthLatin),
            [
                "The stadium was full last night and the attendance was reported as",
                "12,500 people.",
            ])
    }

    // MARK: - Word fallback

    func testVeryLongCommaFreeRunFallsBackToWordBoundaries() {
        let words = Array(repeating: "word", count: 40)
        let sentence = words.joined(separator: " ") + "."
        let chunks = Supertonic3TextChunker.chunk(text: sentence, maxLen: 30)
        XCTAssertGreaterThan(chunks.count, 1)
        XCTAssertTrue(chunks.allSatisfy { $0.count <= 30 })
    }

    // MARK: - Text without spaces

    private static let japaneseParagraph =
        "昨日は朝から雨が降っていたので、家で本を読んでいました。午後になると空が明るくなり、友達から電話がかかってきました。"
        + "「一緒に散歩しませんか？」と言われたので、駅前の公園まで歩いて行きました。桜はまだ咲いていませんでしたが、とても気持ちのいい一日でした。"

    func testJapaneseParagraphSplitsAfterSentences() {
        let chunks = Supertonic3TextChunker.chunk(
            text: Self.japaneseParagraph, maxLen: Supertonic3Constants.maxChunkLengthCJK)
        XCTAssertEqual(
            chunks,
            [
                "昨日は朝から雨が降っていたので、家で本を読んでいました。",
                "午後になると空が明るくなり、友達から電話がかかってきました。",
                "「一緒に散歩しませんか？」と言われたので、駅前の公園まで歩いて行きました。",
                "桜はまだ咲いていませんでしたが、とても気持ちのいい一日でした。",
            ])
    }

    func testLongJapaneseSentenceSplitsAtCommas() {
        let chunks = Supertonic3TextChunker.chunk(
            text: "昨日は朝から雨が降っていたので、家で本を読んでいましたが、午後になると空が明るくなりました。", maxLen: 30)
        XCTAssertEqual(
            chunks, ["昨日は朝から雨が降っていたので、家で本を読んでいましたが", "午後になると空が明るくなりました。"])
    }

    func testRunWithoutAnyBoundaryStaysWithinTheCap() {
        let run = "今日はとても天気がいいので公園まで歩いて行って友達と一緒に写真を撮りました"
        let url =
            "https://example.com/articles/2026/12/a-very-long-article-title?utm_source=newsletter&utm_medium=email"
        for text in [run, url, "See \(url) for more."] {
            let chunks = Supertonic3TextChunker.chunk(text: text, maxLen: 20)
            XCTAssertTrue(chunks.allSatisfy { $0.count <= 20 }, "\(chunks)")
            XCTAssertEqual(
                chunks.joined().filter { !$0.isWhitespace }, text.filter { !$0.isWhitespace })
        }
    }

    func testJapaneseParagraphFitsTheTextWindow() {
        let chunks = Supertonic3Synthesizer.chunksFittingTextWindow(
            text: Self.japaneseParagraph, language: "ja", maxLen: Supertonic3Constants.maxChunkLengthCJK)
        XCTAssertEqual(chunks.joined(), Self.japaneseParagraph)
        for chunk in chunks {
            let scalars = Supertonic3UnicodeProcessor.preprocess(text: chunk, lang: "ja").unicodeScalars.count
            XCTAssertLessThanOrEqual(scalars, Supertonic3Constants.textTFixed)
        }
    }

    // MARK: - Paragraph split (blank-line boundary)

    func testParagraphsAreSplitOnBlankLines() {
        let text = "First paragraph.\n\nSecond paragraph."
        let chunks = Supertonic3TextChunker.chunk(text: text, maxLen: 110)
        XCTAssertEqual(chunks.count, 2)
        XCTAssertEqual(chunks[0], "First paragraph.")
        XCTAssertEqual(chunks[1], "Second paragraph.")
    }

    // MARK: - Text window guard (#1191)

    func testRaisedCapStillFitsTheTextWindow() {
        // At 110 characters this Vietnamese sentence expands past the 128-token
        // window after NFKD; the encoder would cut the tail off.
        let text =
            "Người dân thành phố đã xếp hàng từ sáng sớm để mua vé xem trận chung kết bóng đá được tổ chức tối nay."
        let chunks = Supertonic3Synthesizer.chunksFittingTextWindow(text: text, language: "vi", maxLen: 110)
        for chunk in chunks {
            let tokens = Supertonic3UnicodeProcessor.preprocess(text: chunk, lang: "vi").unicodeScalars.count
            XCTAssertLessThanOrEqual(tokens, Supertonic3Constants.textTFixed, chunk)
        }
        XCTAssertEqual(
            chunks.joined(separator: " ").split(separator: " "), text.split(separator: " "),
            "no words are dropped")
    }

    func testDefaultCapIsUnchangedByTheWindowGuard() {
        let text =
            "The stadium was full last night and the attendance was reported as 12,500 people. "
            + "Tickets sold out within an hour, and many fans watched from the bars nearby."
        let maxLen = Supertonic3Constants.maxChunkLengthLatin
        XCTAssertEqual(
            Supertonic3Synthesizer.chunksFittingTextWindow(text: text, language: "en", maxLen: maxLen),
            Supertonic3TextChunker.chunk(text: text, maxLen: maxLen))
    }

    func testDefaultCapFollowsTheVectorEstimator() {
        XCTAssertEqual(Supertonic3VectorEstimator.default, .aneBucketed(.int6))
        let cap = Supertonic3Constants.defaultMaxChunkLength
        XCTAssertEqual(cap("en", .default), Supertonic3Constants.maxChunkLengthLatinLong)
        XCTAssertEqual(cap("de", .aneBucketed(.int8)), Supertonic3Constants.maxChunkLengthLatinLong)
        XCTAssertEqual(cap("en", .fp16Dynamic), Supertonic3Constants.maxChunkLengthLatinLong)
        // int4 builds lose words on longer chunks (#1191).
        XCTAssertEqual(cap("en", .aneBucketed(.int4)), Supertonic3Constants.maxChunkLengthLatin)
        XCTAssertEqual(cap("en", .dynamic(.int4)), Supertonic3Constants.maxChunkLengthLatin)
        XCTAssertEqual(cap("ja", .default), Supertonic3Constants.maxChunkLengthCJK)
    }
}
