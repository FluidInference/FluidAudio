import Foundation
import XCTest

@testable import FluidAudio

/// `CustomVocabularyTerm.neverReplace` (#1193): a span that holds a listed word keeps its transcribed text.
final class NeverReplaceTests: XCTestCase {
    private struct Fixture: Decodable {
        let id: String
        let text: String
        let tokenTimings: [TokenTiming]
    }

    // MARK: - Loading

    func testTheListSurvivesLoadingTokenizingAndEncoding() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".json")
        defer { try? FileManager.default.removeItem(at: url) }
        try Data(
            #"{"terms":[{"text":"MyRemotely","neverReplace":["мы могли","мы можем"]},{"text":"Rentvine"}]}"#.utf8
        ).write(to: url)
        let listed = ["мы могли", "мы можем"]

        let loaded = try CustomVocabularyContext.load(from: url)
        XCTAssertEqual(loaded.terms.map(\.neverReplace), [listed, nil])
        // Both tokenizing passes rebuild every term; the copies keep the list.
        XCTAssertEqual(loaded.tokenizingCtcOnlyVocabulary(using: encode).terms.first?.neverReplace, listed)
        XCTAssertEqual(loaded.tokenizingMissingCtcTokens(using: encode).context.terms.first?.neverReplace, listed)

        let term = try XCTUnwrap(loaded.terms.first)
        let decoded = try JSONDecoder().decode(CustomVocabularyTerm.self, from: JSONEncoder().encode(term))
        XCTAssertEqual(decoded.neverReplace, listed)
    }

    // MARK: - Matching

    func testAnEntryMatchesWholeWordsIgnoringCaseAndPunctuation() {
        let forms = VocabularyRescorer.prepareNeverReplaceForms(
            for: CustomVocabularyContext(terms: [
                CustomVocabularyTerm(text: "MyRemotely", neverReplace: ["Мы могли", " ", "мы"]),
                CustomVocabularyTerm(text: "myremotely", neverReplace: ["мы", "don’t"]),
                CustomVocabularyTerm(text: "Rentvine"),
            ]))
        // Empty entries are dropped, and terms with one text share one list, as they share aliases.
        XCTAssertEqual(forms, ["myremotely": ["мы могли", "мы", "don't"]])
        let entries = forms["myremotely"] ?? []

        XCTAssertEqual(VocabularyRescorer.neverReplaceEntry(in: "Мы могли,", entries: entries), "мы могли")
        XCTAssertEqual(VocabularyRescorer.neverReplaceEntry(in: "и мы", entries: entries), "мы")
        XCTAssertEqual(VocabularyRescorer.neverReplaceEntry(in: "Don't", entries: entries), "don't")
        XCTAssertNil(VocabularyRescorer.neverReplaceEntry(in: "мыло", entries: entries))
        XCTAssertNil(VocabularyRescorer.neverReplaceEntry(in: "My Remotely", entries: entries))
        XCTAssertNil(VocabularyRescorer.neverReplaceEntry(in: "мы могли", entries: []))
    }

    // MARK: - Rescoring

    /// `Solansky` → `Solanki` is a real correction on the `solanki` recording: real CTC 110M inference with
    /// fixed TDT output, as `VocabularySpanPreservationTests` uses it. Listing `solansky` keeps the transcribed
    /// word and the evidence says why; a listed word elsewhere in the sentence leaves the correction alone. With
    /// the acoustic rescue on, as the CLI runs a short vocabulary, the rescue's candidate for the word is
    /// blocked as well.
    func testAListedWordKeepsItsTextWhereTheTermWouldReplaceIt() async throws {
        let directory = CtcModels.defaultCacheDirectory()
        let models = try await installedCtcModels()
        let spotter = CtcKeywordSpotter(models: models)
        let tokenizer = try await CtcTokenizer.load(from: directory)
        let root = try XCTUnwrap(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
            .appendingPathComponent("Vocabulary")
        let fixtures = try JSONDecoder().decode(
            [Fixture].self, from: Data(contentsOf: root.appendingPathComponent("tdt-v3.json")))
        let fixture = try XCTUnwrap(fixtures.first { $0.id == "solanki" })
        let audio = try AudioConverter().resampleAudioFile(root.appendingPathComponent("solanki.wav"))
        let probabilities = try await spotter.computeLogProbs(for: audio)

        let rescueOff = VocabularyRescorer.Config(
            shortTermCbwTaperPivot: 5, shortTermCbwTaperExponent: 2, spotterRescueEnabled: false)
        func rescore(
            neverReplace: [String]?, config: VocabularyRescorer.Config = rescueOff, cbw: Float = 4.5,
            minSimilarity: Float = ContextBiasingConstants.minSimilarityFloor
        ) async throws -> (
            output: VocabularyRescorer.RescoreOutput, evidence: VocabularyRescorer.CandidateEvidenceOutput
        ) {
            let vocabulary = CustomVocabularyContext(terms: [
                CustomVocabularyTerm(
                    text: "Solanki", ctcTokenIds: tokenizer.encode("Solanki"), neverReplace: neverReplace)
            ])
            let rescorer = try await VocabularyRescorer.create(
                spotter: spotter, vocabulary: vocabulary, config: config, ctcModelDirectory: directory)
            let output = rescorer.ctcTokenRescore(
                transcript: fixture.text, tokenTimings: fixture.tokenTimings,
                logProbs: probabilities.logProbs, frameDuration: probabilities.frameDuration,
                cbw: cbw, marginSeconds: 0.5, minSimilarity: minSimilarity)
            let evidence = rescorer.ctcTokenEvaluateCandidates(
                transcript: fixture.text, tokenTimings: fixture.tokenTimings,
                logProbs: probabilities.logProbs, frameDuration: probabilities.frameDuration,
                cbw: cbw, marginSeconds: 0.5, minSimilarity: minSimilarity)
            return (output, evidence)
        }

        let corrected = fixture.text.replacingOccurrences(of: "Solansky", with: "Solanki")
        let unlisted = try await rescore(neverReplace: nil)
        XCTAssertEqual(unlisted.output.text, corrected)
        let elsewhere = try await rescore(neverReplace: ["Shankhar"])
        XCTAssertEqual(elsewhere.output.text, corrected)

        let listed = try await rescore(neverReplace: ["solansky"])
        XCTAssertEqual(listed.output.text, fixture.text)
        XCTAssertFalse(listed.output.wasModified)
        let blocked = listed.evidence.candidates.filter { $0.basePhrase.contains("Solansky") }
        XCTAssertFalse(blocked.isEmpty)
        for candidate in blocked {
            XCTAssertEqual(candidate.legacyOutcome, .unavailableEvidence)
            XCTAssertNil(candidate.rawVocabularyCTCScore)
            XCTAssertEqual(candidate.reason, "'solansky' is in the neverReplace list of 'Solanki'")
        }
        // The same spans reached the CTC comparison without the list.
        XCTAssertEqual(
            unlisted.evidence.candidates.filter { $0.basePhrase.contains("Solansky") }.map(\.wordRange),
            blocked.map(\.wordRange))

        let size = ContextBiasingConstants.rescorerConfig(forVocabSize: 1)
        let rescued = try await rescore(
            neverReplace: ["solansky"], config: .default, cbw: size.cbw, minSimilarity: size.minSimilarity)
        XCTAssertTrue(rescued.output.text.contains("Solansky"), rescued.output.text)
        let rescuedRows = rescued.evidence.candidates.filter { $0.basePhrase.contains("Solansky") }
        XCTAssertEqual(Set(rescuedRows.map(\.origin)), [.termCentricSingleWord, .spotterRescue])
        XCTAssertTrue(rescuedRows.allSatisfy { $0.legacyOutcome == .unavailableEvidence })
    }

    /// Deterministic stand-in for `CtcTokenizer.encode`, as `CustomVocabularyTests` uses: one id per character.
    private func encode(_ text: String) -> [Int] {
        text.unicodeScalars.map { Int($0.value) }
    }

    /// CTC 110M from the cache, or downloaded when `FLUIDAUDIO_RUN_ASR_E2E=1` (the CI E2E step).
    private func installedCtcModels() async throws -> CtcModels {
        let directory = CtcModels.defaultCacheDirectory()
        let allowDownload = ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_ASR_E2E"] == "1"
        try XCTSkipUnless(
            CtcModels.modelsExist(at: directory) || allowDownload,
            "CTC 110M not cached; set FLUIDAUDIO_RUN_ASR_E2E=1 to download")
        _ = try await CtcModels.download(to: directory)
        return try await CtcModels.loadDirect(from: directory)
    }
}
