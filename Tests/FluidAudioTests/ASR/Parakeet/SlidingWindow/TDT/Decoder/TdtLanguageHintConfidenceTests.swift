import XCTest

@testable import FluidAudio

final class TdtLanguageHintConfidenceTests: XCTestCase {
    private let vocabulary = [1: "▁Стоп", 2: "▁Stop", 8192: ""]

    func testScriptSwapKeepsSelectedAndOriginalScoresSeparate() throws {
        let decision = TdtJointDecision(
            token: 1, probability: 0.95, durationBin: 0, topKIds: [2, 1], topKLogits: [0, 3])
        let standard = TdtDecoderV3(config: .default)
        let config = TdtConfig(languageHintConfidence: .unfilteredTop1)
        let decoder = TdtDecoderV3(config: ASRConfig(tdtConfig: config))

        let selected = standard.tokenLanguageFilter(decision, language: .english, vocabulary: vocabulary)
        let reported = decoder.tokenLanguageFilter(decision, language: .english, vocabulary: vocabulary)
        XCTAssertEqual(selected.token, 2)
        XCTAssertEqual(selected.score, 0.047426, accuracy: 1e-5)
        XCTAssertNil(selected.originalScore)
        XCTAssertEqual(reported.token, selected.token)
        XCTAssertEqual(reported.score, selected.score)
        XCTAssertEqual(reported.originalScore, decision.probability)

        // A high score for the original script must not rescue an otherwise
        // implausible retry after an empty decode.
        var hypothesis = TdtHypothesis(decState: try TdtDecoderState())
        hypothesis.ySequence = [2, 3]
        hypothesis.appendConfidence(reported.score, unfiltered: reported.originalScore)
        hypothesis.appendConfidence(0.9, unfiltered: nil)
        XCTAssertEqual(hypothesis.reportedConfidences, [0.95, 0.9])
        XCTAssertFalse(AsrManager.recoveryIsCredible(hypothesis))
        hypothesis.appendConfidence(0.12, unfiltered: 0.84)
        XCTAssertEqual(hypothesis.reportedConfidences, [0.95, 0.9, 0.84])
        XCTAssertEqual(hypothesis.tokenConfidences, [reported.score, 0.9, 0.12])
    }

    func testNoOverrideForBlankMatchingOrUnfilteredDecisions() {
        let config = TdtConfig(languageHintConfidence: .unfilteredTop1)
        let decoder = TdtDecoderV3(config: ASRConfig(tdtConfig: config))
        for (token, hint) in [(8192, Language.english), (1, .russian), (1, nil)] {
            let decision = TdtJointDecision(
                token: token, probability: 0.75, durationBin: 0, topKIds: [token, 2], topKLogits: [2, 0])
            let result = decoder.tokenLanguageFilter(decision, language: hint, vocabulary: vocabulary)
            XCTAssertEqual(result.token, token)
            XCTAssertEqual(result.score, decision.probability)
            XCTAssertNil(result.originalScore)
        }

        let noCandidate = TdtJointDecision(
            token: 1, probability: 0.75, durationBin: 0, topKIds: [1], topKLogits: [2])
        let result = decoder.tokenLanguageFilter(noCandidate, language: .english, vocabulary: vocabulary)
        XCTAssertEqual(result.token, noCandidate.token)
        XCTAssertEqual(result.score, noCandidate.probability)
        XCTAssertNil(result.originalScore)
    }
}
