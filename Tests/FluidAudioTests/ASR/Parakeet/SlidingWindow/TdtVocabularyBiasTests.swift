import XCTest

@testable import FluidAudio

/// Top-K selection for decode-time vocabulary biasing in the TDT decoder, against a toy
/// piece table in FluidAudio's parsed form (word starts marked with a space).
final class TdtVocabularyBiasTests: XCTestCase {

    private let blankId = 99
    private let vocabulary: [Int: String] = [
        1: " T", 2: " Tri", 3: " G", 4: "ian", 5: "o", 6: " ja", 7: " g", 8: " gi", 9: "ке", 10: "<unk>",
    ]

    private func makeBias(_ text: String = "Giano") throws -> NemotronVocabularyBias {
        try XCTUnwrap(
            NemotronVocabularyBias(terms: [CustomVocabularyTerm(text: text)], tdtVocabulary: vocabulary))
    }

    func testSingleLetterStartUsesExactSpellingOnly() throws {
        // "Giano" has no multi-letter start piece in its own spelling (` gi` is lowercase).
        let boosted = Set(try makeBias().candidates().map(\.tokenId))
        XCTAssertTrue(boosted.contains(3), "' G' opens the term")
        XCTAssertFalse(boosted.contains(7), "' g' is another spelling")
        XCTAssertFalse(boosted.contains(4), "'ian' only continues the term")
    }

    func testLowercaseTermKeepsMultiLetterStartGuard() throws {
        let boosted = Set(try makeBias("giano").candidates().map(\.tokenId))
        XCTAssertTrue(boosted.contains(8), "' gi' opens the lowercase term")
        XCTAssertFalse(boosted.contains(7), "single-letter ' g' stays unboosted")
    }

    func testNemotronDefaultKeepsSingleLetterGuard() throws {
        let pieces: [Int: String] = [1: "▁G", 2: "ian", 3: "o"]
        let bias = try XCTUnwrap(NemotronVocabularyBias(terms: [CustomVocabularyTerm(text: "Giano")], pieces: pieces))
        XCTAssertNil(bias.candidateBoosts()[1])
    }

    func testBoostedCandidateWinsWithinMargin() throws {
        let picked = try XCTUnwrap(
            try makeBias().pick(label: 1, topKIds: [1, 2, 3], topKLogits: [-11.0, -12.0, -14.0], blankId: blankId))
        XCTAssertEqual(picked.token, 3)
        XCTAssertLessThan(picked.probability, 0.1)
    }

    func testPlainChoiceStandsBeyondMargin() throws {
        XCTAssertNil(try makeBias().pick(label: 1, topKIds: [1, 3], topKLogits: [-5.0, -14.0], blankId: blankId))
    }

    func testFilteredLabelIsNotUndoneByUnboostedArgmax() throws {
        // A language filter replaced the raw winner (9, Cyrillic) with 6; no term piece is in the top-K.
        XCTAssertNil(try makeBias().pick(label: 6, topKIds: [9, 6], topKLogits: [-3.0, -4.0], blankId: blankId))
    }

    func testDisallowedCandidateCannotWin() throws {
        // The language rules reject ' G' (e.g. a blocklisted piece); the boost must not bring it back.
        XCTAssertNil(
            try makeBias().pick(
                label: 1, topKIds: [1, 3], topKLogits: [-11.0, -12.0], blankId: blankId, allowed: { $0 != 3 }))
    }

    func testNonFiniteLogitsAreIgnored() throws {
        let picked = try XCTUnwrap(
            try makeBias().pick(label: 1, topKIds: [1, 3, 2], topKLogits: [-11.0, -12.0, .nan], blankId: blankId))
        XCTAssertEqual(picked.token, 3)
        XCTAssertGreaterThan(picked.probability, 0)
    }

    func testContinuationAfterObservedPrefix() throws {
        let bias = try makeBias()
        bias.observe(3)
        let picked = try XCTUnwrap(
            bias.pick(label: 6, topKIds: [6, 4], topKLogits: [-10.0, -12.0], blankId: blankId))
        XCTAssertEqual(picked.token, 4)
    }

    func testSingleLetterStartNeverReplacesBlank() throws {
        // A standing boost on ' G' against blank would insert it through any speech.
        XCTAssertNil(
            try makeBias().pick(label: blankId, topKIds: [blankId, 3], topKLogits: [-10.0, -12.0], blankId: blankId))
    }

    func testSingleLetterStartReplacesOnlyAnotherLetter() throws {
        let bias = try makeBias()
        XCTAssertNil(
            bias.pick(label: 2, topKIds: [2, 3], topKLogits: [-11.0, -12.0], blankId: blankId),
            "a longer piece (' Tri') stands")
        XCTAssertNil(
            bias.pick(label: 7, topKIds: [7, 3], topKLogits: [-11.0, -12.0], blankId: blankId),
            "' g' to ' G' would only change case")
    }

    func testMultiLetterStartMayReplaceBlank() throws {
        let picked = try XCTUnwrap(
            try makeBias("giano").pick(
                label: blankId, topKIds: [blankId, 8], topKLogits: [-10.0, -12.0], blankId: blankId))
        XCTAssertEqual(picked.token, 8)
    }

    func testBlankIsNeverBoosted() throws {
        XCTAssertNil(
            try makeBias().pick(label: blankId, topKIds: [blankId, 1], topKLogits: [-1.0, -20.0], blankId: blankId))
    }
}
