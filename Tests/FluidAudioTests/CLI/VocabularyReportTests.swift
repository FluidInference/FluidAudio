import FluidAudio
import Foundation
import Testing

@testable import FluidAudioCLI

/// `--vocab-report` (#1193) writes `ctcTokenEvaluateCandidates` under the library's own field names.
struct VocabularyReportTests {
    @Test func theReportKeepsEachCandidatesEvidence() throws {
        let evidence = VocabularyRescorer.CandidateEvidenceOutput(
            baseText: "Мы могли", baseWords: ["Мы", "могли"],
            candidates: [
                .init(
                    candidateID: 3, origin: .termCentricMultiWord, basePhrase: "Мы могли",
                    canonicalTerm: "MyRemotely", matchedAlias: "My Remotely", similarity: 0.5,
                    rawVocabularyCTCScore: nil, rawOriginalCTCScore: -1.25, effectiveBoost: nil,
                    wordRange: 0..<2, tokenRange: nil, baseTextUTF8Range: 0..<15, startTime: 0.5, endTime: 1.25,
                    comparisonPassed: false, legacyOutcome: .unavailableEvidence,
                    reason: "'мы могли' is in the neverReplace list of 'MyRemotely'")
            ])
        let report = VocabularyReport(
            audioFile: "note.wav", evidence: evidence, rescoredText: "Мы могли", cbw: 3, minSimilarity: 0.5,
            marginSeconds: 0.5)

        let json = try #require(
            try JSONSerialization.jsonObject(with: JSONEncoder().encode(report)) as? [String: Any])
        #expect(json["audioFile"] as? String == "note.wav")
        #expect(json["baseText"] as? String == "Мы могли")
        #expect(json["baseWords"] as? [String] == ["Мы", "могли"])
        #expect(json["rescoredText"] as? String == "Мы могли")
        #expect(json["cbw"] as? Double == 3)
        let candidates = try #require(json["candidates"] as? [[String: Any]])
        let candidate = try #require(candidates.first)
        #expect(candidates.count == 1)
        #expect(candidate["candidateID"] as? Int == 3)
        #expect(candidate["origin"] as? String == "termCentricMultiWord")
        #expect(candidate["canonicalTerm"] as? String == "MyRemotely")
        #expect(candidate["matchedAlias"] as? String == "My Remotely")
        #expect(candidate["rawOriginalCTCScore"] as? Double == -1.25)
        #expect(candidate["wordRange"] as? [Int] == [0, 2])
        #expect(candidate["legacyOutcome"] as? String == "unavailableEvidence")
        #expect(candidate["reason"] as? String == "'мы могли' is in the neverReplace list of 'MyRemotely'")
        // Missing evidence is left out, never written as a sentinel.
        #expect(candidate["rawVocabularyCTCScore"] == nil)
        #expect(candidate["tokenRange"] == nil)
    }
}
