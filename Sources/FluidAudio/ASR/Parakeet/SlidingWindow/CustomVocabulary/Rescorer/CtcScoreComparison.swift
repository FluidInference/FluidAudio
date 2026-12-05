/// A missing CTC alignment means no opinion, not an infinitely weak rival.
/// Kept separate from model loading so the decision contract is testable.
enum CtcScoreComparison {
    /// nil means comparison unavailable; false means a valid comparison kept
    /// the original. Neither may apply a vocabulary replacement.
    static func shouldReplace(original: Float, vocabulary: Float, boost: Float) -> Bool? {
        guard original.isFinite, vocabulary.isFinite, boost.isFinite else { return nil }
        let boosted = vocabulary + boost
        guard boosted.isFinite else { return nil }
        return boosted > original
    }
}
