import Foundation

/// Decode-time custom vocabulary for the v3-family TDT decoder: `NemotronVocabularyBias`
/// applied to the joint's top-K logits. No CTC model is needed, so it works for every
/// language the TDT model transcribes.
extension NemotronVocabularyBias {

    /// Builds the bias from a TDT vocabulary, whose parsed pieces mark word starts with a
    /// space instead of SentencePiece's `▁`. Names the v3 vocab can only spell from a
    /// single letter ("Giano" = `▁G` + `ian` + `o`) keep that exact start boostable; for
    /// acronyms like "IBM" that is a standing boost on a frequent piece (` I`).
    convenience init?(terms: [CustomVocabularyTerm], tdtVocabulary: [Int: String]) {
        let pieces = tdtVocabulary.mapValues { piece in
            piece.hasPrefix(" ") ? "\u{2581}" + piece.dropFirst() : piece
        }
        self.init(terms: terms, pieces: pieces, singleLetterStarts: true)
    }

    /// The top-K candidate whose boosted logit beats the current choice `label` (which may
    /// already be a language-filter replacement), or `nil` when `label` stands. Only boosted
    /// tokens can overtake it, and blank is never boosted. Only top-K tokens can win, because
    /// the joint reports logits for those alone, and only those `allowed` (the language rules).
    /// A single-letter start (` G` of "Giano") may only replace another single letter
    /// (` T` of "Triana"): against a blank or a longer piece its standing boost inserts or
    /// truncates words through any speech, and a case-only swap (` g` → ` G`) just
    /// capitalizes words. On 300 LibriSpeech test-clean files with eight such terms set,
    /// 2 transcripts changed (both ` I` of "IBM").
    ///
    /// - Returns: the chosen token and its probability within the top-K.
    func pick(
        label: Int, topKIds: [Int], topKLogits: [Float], blankId: Int, allowed: (Int) -> Bool = { _ in true }
    ) -> (token: Int, probability: Float)? {
        let count = min(topKIds.count, topKLogits.count)
        guard count > 0, let labelIndex = topKIds[0..<count].firstIndex(of: label) else { return nil }
        let boosts = candidateBoosts()
        guard !boosts.isEmpty else { return nil }

        var bestIndex = labelIndex
        var bestScore = topKLogits[labelIndex] + (label == blankId ? 0 : boosts[label] ?? 0)
        for i in 0..<count where topKIds[i] != blankId && topKLogits[i].isFinite {
            guard let boost = boosts[topKIds[i]], allowed(topKIds[i]) else { continue }
            if singleLetterStartIdSet.contains(topKIds[i]),
                !singleLetterPieceIds.contains(label) || sameLetter(label, topKIds[i])
            {
                continue
            }
            let score = topKLogits[i] + boost
            if score > bestScore {
                bestScore = score
                bestIndex = i
            }
        }
        guard bestIndex != labelIndex else { return nil }

        let finite = topKLogits[0..<count].filter(\.isFinite)
        guard let maxLogit = finite.max() else { return nil }
        let sum = finite.reduce(Float(0)) { $0 + expf($1 - maxLogit) }
        let probability = sum > 0 ? expf(topKLogits[bestIndex] - maxLogit) / sum : 0
        return (topKIds[bestIndex], probability)
    }
}
