import XCTest

@testable import FluidAudio

final class EnglishBlocklistTests: XCTestCase {

    // Minimal vocab: a few English-exclusive and Latin-script French tokens.
    // Token IDs match the SentencePiece vocabulary used by Parakeet TDT v3.
    private let vocab: [Int: String] = [
        506: " the",
        575: " and",
        1868: " with",
        481: " le",
        393: " la",
        453: " et",
        999: " rendre",
        8192: "<blank>",
    ]
    private let blankId = 8192

    func testNoSubstitutionWhenLabelIsBlank() {
        var label = blankId
        var score: Float = 1.0
        TdtDecoderV3.applyEnglishBlocklist(
            label: &label,
            score: &score,
            topKIds: [481, 393],
            topKLogits: [1.0, 0.5],
            vocabulary: vocab,
            blankId: blankId
        )
        XCTAssertEqual(label, blankId)
        XCTAssertEqual(score, 1.0)
    }

    func testNoSubstitutionWhenLabelNotInBlocklist() {
        var label = 999  // ' rendre' — not an English-exclusive token
        var score: Float = 0.9
        TdtDecoderV3.applyEnglishBlocklist(
            label: &label,
            score: &score,
            topKIds: [999, 481],
            topKLogits: [2.0, 1.0],
            vocabulary: vocab,
            blankId: blankId
        )
        XCTAssertEqual(label, 999)
        XCTAssertEqual(score, 0.9)
    }

    func testNoSubstitutionWhenNoValidAlternativeInTopK() {
        var label = 506  // ' the'
        var score: Float = 0.8
        // Top-K contains only blocked English tokens and blank — nothing to substitute.
        TdtDecoderV3.applyEnglishBlocklist(
            label: &label,
            score: &score,
            topKIds: [506, 575, blankId],
            topKLogits: [3.0, 2.0, 1.0],
            vocabulary: vocab,
            blankId: blankId
        )
        XCTAssertEqual(label, 506)
        XCTAssertEqual(score, 0.8)
    }

    func testSubstitutesEnglishTokenWithBestLatinAlternative() {
        var label = 506  // ' the' — in blocklist
        var score: Float = 0.7
        // Top-K: ' the' wins, but ' le' (481) and ' et' (453) are valid French alternatives.
        TdtDecoderV3.applyEnglishBlocklist(
            label: &label,
            score: &score,
            topKIds: [506, 481, 453],
            topKLogits: [5.0, 4.0, 2.0],
            vocabulary: vocab,
            blankId: blankId
        )
        // Should pick ' le' (highest logit among non-blocked Latin alternatives)
        XCTAssertEqual(label, 481)
        XCTAssertGreaterThan(score, 0)
        XCTAssertLessThanOrEqual(score, 1)
    }

    func testSubstitutedScoreIsNormalisedProbability() {
        var label = 575  // ' and' — in blocklist
        var score: Float = 0.5
        // Two alternatives; substitution picks ' la' (393, logit 3.0).
        TdtDecoderV3.applyEnglishBlocklist(
            label: &label,
            score: &score,
            topKIds: [575, 393, 453],
            topKLogits: [4.0, 3.0, 1.0],
            vocabulary: vocab,
            blankId: blankId
        )
        XCTAssertEqual(label, 393)
        // Softmax over [4, 3, 1]: exp(3-4) / (exp(0) + exp(-1) + exp(-3))
        let maxL: Float = 4.0
        let sumExp = exp(4.0 - maxL) + exp(3.0 - maxL) + exp(1.0 - maxL)
        let expected = exp(3.0 - maxL) / sumExp
        XCTAssertEqual(score, expected, accuracy: 1e-5)
    }

    func testBlocklistAppliesOnlyToFrench() {
        XCTAssertTrue(TdtDecoderV3.englishBlocklistApplies(to: .french))

        // #840: the French-tuned blocklist corrupts other Latin-script
        // languages whose core vocabulary overlaps the blocked ids.
        XCTAssertFalse(TdtDecoderV3.englishBlocklistApplies(to: .german))
        XCTAssertFalse(TdtDecoderV3.englishBlocklistApplies(to: .dutch))
        XCTAssertFalse(TdtDecoderV3.englishBlocklistApplies(to: .italian))
        XCTAssertFalse(TdtDecoderV3.englishBlocklistApplies(to: .polish))
        XCTAssertFalse(TdtDecoderV3.englishBlocklistApplies(to: .spanish))

        XCTAssertFalse(TdtDecoderV3.englishBlocklistApplies(to: .english))
        XCTAssertFalse(TdtDecoderV3.englishBlocklistApplies(to: .russian))
        XCTAssertFalse(TdtDecoderV3.englishBlocklistApplies(to: nil))
    }

    func testBlocklistContainsExpectedTokens() {
        XCTAssertTrue(TdtDecoderV3.englishBlocklistIds.contains(506))  // ' the'
        XCTAssertTrue(TdtDecoderV3.englishBlocklistIds.contains(575))  // ' and'
        XCTAssertTrue(TdtDecoderV3.englishBlocklistIds.contains(1868))  // ' with'
        XCTAssertFalse(TdtDecoderV3.englishBlocklistIds.contains(481))  // ' le'
        XCTAssertFalse(TdtDecoderV3.englishBlocklistIds.contains(453))  // ' et'
    }

    /// #1301: these pieces are French words or start French words, so blocking them
    /// turned "soir" into "sort" and "fromage" into "fourage".
    func testBlocklistExcludesPiecesThatStartFrenchWords() {
        let frenchPieces: [Int: String] = [
            547: " so", 1960: " So",  // soir, soit, Sophie
            2681: " but", 3592: " But",  // but, butin
            750: " we", 1842: " We",  // week-end
            1491: " not",  // notamment, notaire
            1535: " her",  // herbe
            1103: " my",  // myriade, mystère
            3109: " from",  // fromage
        ]
        for (id, piece) in frenchPieces {
            XCTAssertFalse(TdtDecoderV3.englishBlocklistIds.contains(id), "\(piece) starts French words")
        }
    }

    func testFrenchWordStartIsKept() {
        var label = 547  // ' so', the start of "soir"
        var score: Float = 0.9
        TdtDecoderV3.applyEnglishBlocklist(
            label: &label,
            score: &score,
            topKIds: [547, 481],
            topKLogits: [5.0, 1.0],
            vocabulary: vocab.merging([547: " so"]) { _, new in new },
            blankId: blankId
        )
        XCTAssertEqual(label, 547)
        XCTAssertEqual(score, 0.9)
    }
}
