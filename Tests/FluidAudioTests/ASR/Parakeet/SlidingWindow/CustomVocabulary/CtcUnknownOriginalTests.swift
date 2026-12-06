import XCTest

@testable import FluidAudio

/// The CTC 110M verifier has no Cyrillic pieces, so a Russian word encodes to a word boundary and one `<unk>` per
/// letter. Its CTC score then says nothing about the audio, and a Latin term with a loose alias match replaced
/// ordinary words (`онлайн` → Rentvine, #1193).
final class CtcUnknownOriginalTests: XCTestCase {

    func testMostlyUnknownNeedsMoreThanHalfTheTokens() {
        XCTAssertTrue(VocabularyRescorer.isMostlyUnknown([966, 0, 0, 0, 0, 0, 0], unknownTokenId: 0))
        XCTAssertTrue(VocabularyRescorer.isMostlyUnknown([7, 7, 3], unknownTokenId: 7))
        XCTAssertFalse(VocabularyRescorer.isMostlyUnknown([966, 0], unknownTokenId: 0))
        XCTAssertFalse(VocabularyRescorer.isMostlyUnknown([24, 808, 986], unknownTokenId: 0))
    }

    /// Real CTC inference over recorded speech with a fixed transcript. Needs the CTC 110M models; runs when they
    /// are cached or `FLUIDAUDIO_RUN_ASR_E2E=1` allows a download, otherwise skips.
    func testCyrillicOriginalIsNotReplacedByALooseLatinMatch() async throws {
        let directory = CtcModels.defaultCacheDirectory()
        let allowDownload = ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_ASR_E2E"] == "1"
        try XCTSkipUnless(
            CtcModels.modelsExist(at: directory) || allowDownload,
            "CTC 110M not cached; set FLUIDAUDIO_RUN_ASR_E2E=1 to download")
        _ = try await CtcModels.download(to: directory)
        let spotter = CtcKeywordSpotter(models: try await CtcModels.loadDirect(from: directory))
        let tokenizer = try await CtcTokenizer.load(from: directory)

        XCTAssertEqual(tokenizer.unknownTokenId, 0)
        for phrase in ["онлайн", "так как", "мы могли"] {
            XCTAssertTrue(
                VocabularyRescorer.isMostlyUnknown(tokenizer.encode(phrase), unknownTokenId: 0), phrase)
        }
        for phrase in ["matter.", "My Remotely"] {
            XCTAssertFalse(
                VocabularyRescorer.isMostlyUnknown(tokenizer.encode(phrase), unknownTokenId: 0), phrase)
        }

        let name = "01-validation-request-21.4s.wav"
        let url = try XCTUnwrap(
            Bundle.module.url(forResource: "Fixtures/\(name)", withExtension: nil)
                ?? Bundle.module.url(forResource: name, withExtension: nil))
        let probabilities = try await spotter.computeLogProbs(for: try AudioConverter().resampleAudioFile(url))

        let term = CustomVocabularyTerm(
            text: "Rentvine", aliases: ["андвайн"], ctcTokenIds: tokenizer.encode("Rentvine"))
        let rescorer = try await VocabularyRescorer.create(
            spotter: spotter, vocabulary: CustomVocabularyContext(terms: [term]), ctcModelDirectory: directory)
        func evaluate(_ originalPhrase: String, similarity: Float) -> VocabularyRescorer.CTCMatchResult {
            let wordTimings = VocabularyRescorer.buildWordTimings(from: [
                TokenTiming(token: "▁\(originalPhrase)", tokenId: 0, startTime: 7.9, endTime: 8.32, confidence: 0.5)
            ])
            let spans = VocabularyRescorer.recognizedVocabularySpans(in: wordTimings, canonicalTerms: [term])
            return rescorer.evaluateCTCMatch(
                candidate: .init(
                    origin: .termCentricSingleWord, originalPhrase: originalPhrase, vocabTerm: "Rentvine",
                    matchedAlias: "андвайн", vocabTokens: term.ctcTokenIds ?? [], similarity: similarity,
                    spanLength: 1, spanIndices: [0], tokenRange: 0..<1, spanStartTime: 7.9, spanEndTime: 8.32),
                wordTimings: wordTimings, recognizedSpans: spans, logProbs: probabilities.logProbs,
                frameDuration: probabilities.frameDuration, cbw: 4.5, marginSeconds: 0.5)
        }

        let loose = evaluate("онлайн", similarity: 0.57)
        XCTAssertFalse(loose.shouldReplace, loose.reason)
        XCTAssertFalse(loose.comparisonWasPerformed)

        // An exact alias match still reaches the CTC comparison.
        XCTAssertTrue(evaluate("андвайн", similarity: 1).comparisonWasPerformed)
    }
}
