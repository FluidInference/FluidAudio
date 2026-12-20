import Foundation
import XCTest

@testable import FluidAudio

@MainActor
final class VocabularySpanPreservationTests: XCTestCase {
    private struct Fixture: Decodable {
        let id: String
        let text: String
        let tokenTimings: [TokenTiming]
    }

    func testRecognizedPrefixesSurviveLongerCorrectionsWithoutConsumingOtherWords() {
        let words = ["John", "Collar", "met", "mister", "Quilter’s", "and", "Birkett", "Foster’s"]
        let timings = VocabularyRescorer.buildWordTimings(
            from: words.enumerated().map { index, word in
                TokenTiming(
                    token: "▁" + word, tokenId: index, startTime: Double(index),
                    endTime: Double(index + 1), confidence: 1)
            })
        let spans = VocabularyRescorer.recognizedVocabularySpans(
            in: timings, canonicalTerms: ["John", "Quilter", "Birkett Foster"].map { CustomVocabularyTerm(text: $0) })
        func candidate(_ phrase: String, term: String, range: Range<Int>) -> VocabularyRescorer.CTCMatchCandidate {
            .init(
                origin: .termCentricMultiWord, originalPhrase: phrase, vocabTerm: term,
                matchedAlias: nil, vocabTokens: [], similarity: 0.8, spanLength: range.count,
                spanIndices: Array(range), tokenRange: range,
                spanStartTime: Double(range.lowerBound), spanEndTime: Double(range.upperBound))
        }
        XCTAssertTrue(
            VocabularyRescorer.preservesRecognizedSpans(
                candidate("John Collar", term: "John Collier", range: 0..<2),
                recognizedSpans: spans, wordTimings: timings))
        XCTAssertFalse(
            VocabularyRescorer.preservesRecognizedSpans(
                candidate("mister Quilter’s", term: "Quilter", range: 3..<5),
                recognizedSpans: spans, wordTimings: timings))
        XCTAssertFalse(
            VocabularyRescorer.preservesRecognizedSpans(
                candidate("Birkett Foster’s", term: "Foster", range: 6..<8),
                recognizedSpans: spans, wordTimings: timings))
    }

    // Real CTC inference over recorded speech, with fixed TDT output so decoder
    // changes cannot conceal a rescorer regression. Downloads CTC 110M only when FLUIDAUDIO_RUN_ASR_E2E=1.
    func testRecognizedNamesKeepNeighboringWordsAndPossessives() async throws {
        let directory = CtcModels.defaultCacheDirectory()
        let models = try await installedCtcModels()
        let spotter = CtcKeywordSpotter(models: models)
        let tokenizer = try await CtcTokenizer.load(from: directory)
        let root = try XCTUnwrap(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
            .appendingPathComponent("Vocabulary")
        let fixtures = try JSONDecoder().decode(
            [Fixture].self, from: Data(contentsOf: root.appendingPathComponent("tdt-v3.json")))
        for fixture in fixtures where fixture.id.hasPrefix("quilter") {
            let audio = try AudioConverter().resampleAudioFile(root.appendingPathComponent(fixture.id + ".wav"))
            let probabilities = try await spotter.computeLogProbs(for: audio)
            let vocabulary = CustomVocabularyContext(terms: [
                CustomVocabularyTerm(text: "Quilter", ctcTokenIds: tokenizer.encode("Quilter"))
            ])
            for config in [VocabularyRescorer.Config(spotterRescueEnabled: false), taperedConfig] {
                let rescorer = try await VocabularyRescorer.create(
                    spotter: spotter, vocabulary: vocabulary, config: config, ctcModelDirectory: directory)
                let result = rescorer.ctcTokenRescore(
                    transcript: fixture.text, tokenTimings: fixture.tokenTimings,
                    logProbs: probabilities.logProbs, frameDuration: probabilities.frameDuration,
                    cbw: 4.5, marginSeconds: 0.5)
                XCTAssertEqual(result.text, fixture.text, fixture.id)
                XCTAssertFalse(result.wasModified, fixture.id)
            }
        }
    }

    func testLegitimateNameCorrectionsRemainAvailable() async throws {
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
        let cases: [([String], String)] = [
            (["Solanki"], fixture.text.replacingOccurrences(of: "Solansky", with: "Solanki")),
            // The listed prefix is already correct and must survive inside
            // the longer, legitimate full-name correction.
            (
                ["Superintendent", "Superintendent Chandra Shekhar Solanki"],
                fixture.text.replacingOccurrences(of: "Shanra Shankhar Solansky", with: "Chandra Shekhar Solanki")
            ),
        ]
        for (terms, expected) in cases {
            let vocabulary = CustomVocabularyContext(
                terms: terms.map {
                    CustomVocabularyTerm(text: $0, ctcTokenIds: tokenizer.encode($0))
                })
            let rescorer = try await VocabularyRescorer.create(
                spotter: spotter, vocabulary: vocabulary, config: taperedConfig, ctcModelDirectory: directory)
            let result = rescorer.ctcTokenRescore(
                transcript: fixture.text, tokenTimings: fixture.tokenTimings,
                logProbs: probabilities.logProbs, frameDuration: probabilities.frameDuration,
                cbw: 4.5, marginSeconds: 0.5)
            XCTAssertTrue(result.wasModified)
            XCTAssertEqual(result.text, expected)
        }
    }

    /// "…form a sort of shell": TDT heard `sort` at full confidence, and a similar listed term
    /// must not replace it on bias alone (#967). With the default bias, `sort` became `Sora`.
    func testAConfidentlyHeardWordIsNotReplacedBySimilarTerm() async throws {
        let directory = CtcModels.defaultCacheDirectory()
        let models = try await installedCtcModels()
        let spotter = CtcKeywordSpotter(models: models)
        let tokenizer = try await CtcTokenizer.load(from: directory)
        let root = try XCTUnwrap(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
            .appendingPathComponent("Vocabulary")
        let fixtures = try JSONDecoder().decode(
            [Fixture].self, from: Data(contentsOf: root.appendingPathComponent("tdt-v3.json")))
        let fixture = try XCTUnwrap(fixtures.first { $0.id == "sort-of-shell" })
        let audio = try AudioConverter().resampleAudioFile(root.appendingPathComponent("sort-of-shell.wav"))
        let probabilities = try await spotter.computeLogProbs(for: audio)
        // The #967 reporter's visible list; `Sora` is the term that replaced `sort`.
        let terms = [
            "Qwen", "EMEA", "Tuist", "Codex", "EnviousWispr", "EnviousStaging", "Envious Labs", "PostHog",
            "Qualtrics", "Saurabh", "Sora", "Astra",
        ]
        let vocabulary = CustomVocabularyContext(
            terms: terms.map { CustomVocabularyTerm(text: $0, ctcTokenIds: tokenizer.encode($0)) })
        let size = ContextBiasingConstants.rescorerConfig(forVocabSize: terms.count)
        let rescorer = try await VocabularyRescorer.create(
            spotter: spotter, vocabulary: vocabulary, config: .default, ctcModelDirectory: directory)
        let result = rescorer.ctcTokenRescore(
            transcript: fixture.text, tokenTimings: fixture.tokenTimings,
            logProbs: probabilities.logProbs, frameDuration: probabilities.frameDuration,
            cbw: size.cbw, marginSeconds: 0.5, minSimilarity: size.minSimilarity)
        XCTAssertEqual(result.text, fixture.text)
        XCTAssertFalse(result.wasModified)
    }

    /// A one-term vocabulary of a word nobody says must leave the speech alone (#1151). Without the rescue's
    /// similarity floors, `zzqqxvwj` replaced "is mister Quilter's" on CTC evidence alone.
    func testAnUnspokenTermDoesNotReplaceSpeechThroughTheRescue() async throws {
        let (output, _, transcript) = try await rescore("quilter-possessive", listing: "zzqqxvwj")
        XCTAssertEqual(output.text, transcript)
        XCTAssertFalse(output.wasModified)
    }

    /// "…than his matter.": the transcript's period is not speech, and scored with it `matter.` lost to a listed
    /// `Matterport` (#1151). The original phrase is also scored as spoken.
    func testASentenceFinalWordIsScoredWithoutItsPeriod() async throws {
        let (output, evidence, transcript) = try await rescore("quilter-possessive", listing: "Matterport")
        XCTAssertEqual(output.text, transcript)
        XCTAssertFalse(output.wasModified)
        // Weighed and rejected, not skipped before the comparison.
        XCTAssertTrue(
            evidence.candidates.contains {
                $0.basePhrase == "matter." && $0.canonicalTerm == "Matterport" && !$0.comparisonPassed
            })
    }

    /// "…form a sort of shell.": TDT heard `shell` at full confidence and the period at 0.92. The period
    /// doesn't make the word uncertain, so a listed `Shelby` gets no bias against it and loses on CTC (#1151).
    func testAConfidentlyHeardWordKeepsItsGuardBeforePunctuation() async throws {
        let (output, evidence, transcript) = try await rescore("sort-of-shell", listing: "Shelby")
        XCTAssertEqual(output.text, transcript)
        XCTAssertFalse(output.wasModified)
        XCTAssertTrue(
            evidence.candidates.contains {
                $0.basePhrase == "shell." && $0.canonicalTerm == "Shelby" && $0.effectiveBoost == 0
                    && !$0.comparisonPassed
            })
    }

    /// "…Chandra Shekhar Solanki said…": TDT heard "Shanra Shankhar Solansky". Besides its hit on `Solansky`
    /// (-5.4 per token), the spotter matched `Solanki` weakly on both neighbouring names (-7.0), and the rescue
    /// put `Solanki` on all three words. Only hits at the session's detection floor anchor a rescue now.
    func testTheRescuePlacesASpokenNameOnce() async throws {
        let (output, evidence, transcript) = try await rescore("solanki", listing: "Solanki")
        XCTAssertEqual(output.text, transcript.replacingOccurrences(of: "Solansky", with: "Solanki"))
        XCTAssertFalse(
            evidence.candidates.contains {
                $0.origin == .spotterRescue && ["Shanra", "Shankhar"].contains($0.basePhrase)
            })
    }

    func testMisspelledAndSplitNamesAreCorrectedWithoutBorrowingTheirEvidenceTwice() async throws {
        let directory = CtcModels.defaultCacheDirectory()
        let models = try await installedCtcModels()
        let spotter = CtcKeywordSpotter(models: models)
        let tokenizer = try await CtcTokenizer.load(from: directory)
        let root = try XCTUnwrap(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
            .appendingPathComponent("Vocabulary")
        let fixtures = try JSONDecoder().decode(
            [Fixture].self, from: Data(contentsOf: root.appendingPathComponent("tdt-v3.json")))
        for fixture in fixtures where fixture.id.hasPrefix("quilter") {
            let audio = try AudioConverter().resampleAudioFile(root.appendingPathComponent(fixture.id + ".wav"))
            let probabilities = try await spotter.computeLogProbs(for: audio)
            // Perturb the spelling/segmentation of the recorded TDT tokens only;
            // the human recording and its timestamps remain unchanged.
            for variant in ["misspelled", "alias", "split", "curly"] {
                let text = fixture.text.replacingOccurrences(
                    of: "Quilter", with: variant == "split" ? "Quil ter" : "Quiltor"
                )
                .replacingOccurrences(of: "'", with: variant == "curly" ? "’" : "'")
                let nameTokenIndex = try XCTUnwrap(fixture.tokenTimings.firstIndex { $0.token == "ter" })
                let timings = fixture.tokenTimings.enumerated().map { index, timing in
                    let token =
                        index == nameTokenIndex
                        ? (variant == "split" ? " ter" : "tor")
                        : timing.token.replacingOccurrences(of: "'", with: variant == "curly" ? "’" : "'")
                    return TokenTiming(
                        token: token, tokenId: timing.tokenId, startTime: timing.startTime,
                        endTime: timing.endTime, confidence: timing.confidence)
                }
                let vocabulary = CustomVocabularyContext(terms: [
                    CustomVocabularyTerm(
                        text: "Quilter", aliases: variant == "alias" ? ["Quiltor"] : nil,
                        ctcTokenIds: tokenizer.encode("Quilter"))
                ])
                let rescorer = try await VocabularyRescorer.create(
                    spotter: spotter, vocabulary: vocabulary, config: taperedConfig, ctcModelDirectory: directory)
                let output = rescorer.ctcTokenRescore(
                    transcript: text, tokenTimings: timings,
                    logProbs: probabilities.logProbs, frameDuration: probabilities.frameDuration,
                    cbw: 4.5, marginSeconds: 0.5)
                XCTAssertTrue(output.wasModified, "\(fixture.id)/\(variant)")
                XCTAssertEqual(
                    output.text, fixture.text.replacingOccurrences(of: "'", with: variant == "curly" ? "’" : "'"),
                    "\(fixture.id)/\(variant)")
            }
        }
    }

    func testRepeatedNamesWithNormalAndCoarseTimingsRetainTheLegitimateCorrection() async throws {
        let directory = CtcModels.defaultCacheDirectory()
        let models = try await installedCtcModels()
        let spotter = CtcKeywordSpotter(models: models)
        let tokenizer = try await CtcTokenizer.load(from: directory)
        let root = try XCTUnwrap(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
            .appendingPathComponent("Vocabulary")
        let first = try AudioConverter().resampleAudioFile(root.appendingPathComponent("quilter.wav"))
        let second = try AudioConverter().resampleAudioFile(root.appendingPathComponent("quilter-possessive.wav"))
        // Derived human speech: retain the complete name spans from the two
        // recordings using the stored TDT boundaries, then join the PCM samples.
        // This is an edited repetition control, not a natural continuous utterance.
        let firstName = Array(first[Int(0.56 * 16_000)..<Int(1.28 * 16_000)])
        let secondName = Array(second[Int(1.12 * 16_000)..<Int(1.92 * 16_000)])
        let audio = firstName + secondName
        let duration = Double(audio.count) / 16_000
        let boundary = Double(firstName.count) / 16_000
        let probabilities = try await spotter.computeLogProbs(for: audio)
        let vocabulary = CustomVocabularyContext(terms: [
            CustomVocabularyTerm(text: "Quilter", ctcTokenIds: tokenizer.encode("Quilter"))
        ])
        let rescorer = try await VocabularyRescorer.create(
            spotter: spotter, vocabulary: vocabulary, config: taperedConfig, ctcModelDirectory: directory)
        for coarse in [false, true] {
            let timings = [
                TokenTiming(
                    token: "▁Quilter", tokenId: 1, startTime: 0, endTime: coarse ? duration : boundary,
                    confidence: 1),
                TokenTiming(
                    token: "▁Quiltor's", tokenId: 2, startTime: coarse ? 0 : boundary, endTime: duration,
                    confidence: 1),
            ]
            let result = rescorer.ctcTokenRescore(
                transcript: "Quilter Quiltor's", tokenTimings: timings,
                logProbs: probabilities.logProbs, frameDuration: probabilities.frameDuration, cbw: 4.5,
                marginSeconds: 0.5)
            XCTAssertEqual(result.text, "Quilter Quilter's", "coarse=\(coarse)")
            XCTAssertTrue(result.wasModified, "coarse=\(coarse)")
        }
    }

    /// A recording rescored with a one-term vocabulary, the default config and the session's thresholds for
    /// one term, with the evidence for every candidate.
    private func rescore(
        _ id: String, listing term: String
    ) async throws -> (
        output: VocabularyRescorer.RescoreOutput, evidence: VocabularyRescorer.CandidateEvidenceOutput,
        transcript: String
    ) {
        let directory = CtcModels.defaultCacheDirectory()
        let models = try await installedCtcModels()
        let spotter = CtcKeywordSpotter(models: models)
        let tokenizer = try await CtcTokenizer.load(from: directory)
        let root = try XCTUnwrap(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
            .appendingPathComponent("Vocabulary")
        let fixtures = try JSONDecoder().decode(
            [Fixture].self, from: Data(contentsOf: root.appendingPathComponent("tdt-v3.json")))
        let fixture = try XCTUnwrap(fixtures.first { $0.id == id })
        let audio = try AudioConverter().resampleAudioFile(root.appendingPathComponent(id + ".wav"))
        let probabilities = try await spotter.computeLogProbs(for: audio)
        let vocabulary = CustomVocabularyContext(terms: [
            CustomVocabularyTerm(text: term, ctcTokenIds: tokenizer.encode(term))
        ])
        let size = ContextBiasingConstants.rescorerConfig(forVocabSize: 1)
        let rescorer = try await VocabularyRescorer.create(
            spotter: spotter, vocabulary: vocabulary, config: .default, ctcModelDirectory: directory)
        let output = rescorer.ctcTokenRescore(
            transcript: fixture.text, tokenTimings: fixture.tokenTimings,
            logProbs: probabilities.logProbs, frameDuration: probabilities.frameDuration,
            cbw: size.cbw, marginSeconds: 0.5, minSimilarity: size.minSimilarity)
        let evidence = rescorer.ctcTokenEvaluateCandidates(
            transcript: fixture.text, tokenTimings: fixture.tokenTimings,
            logProbs: probabilities.logProbs, frameDuration: probabilities.frameDuration,
            cbw: size.cbw, marginSeconds: 0.5, minSimilarity: size.minSimilarity)
        return (output, evidence, fixture.text)
    }

    private var taperedConfig: VocabularyRescorer.Config {
        .init(shortTermCbwTaperPivot: 5, shortTermCbwTaperExponent: 2, spotterRescueEnabled: false)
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
