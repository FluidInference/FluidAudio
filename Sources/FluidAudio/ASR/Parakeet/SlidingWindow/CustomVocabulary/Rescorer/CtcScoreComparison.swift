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

    /// As above, except that an exact alias (or compound spelling) already says what the
    /// span means: when only the original has no alignment (a Cyrillic word spelled with
    /// one `<unk>` per letter needs more frames than its span has), the term's own
    /// alignment decides, as it did before unavailable scores abstained.
    static func shouldReplace(original: Float, vocabulary: Float, boost: Float, exactAlias: Bool) -> Bool? {
        if exactAlias, !original.isFinite, vocabulary.isFinite { return true }
        return shouldReplace(original: original, vocabulary: vocabulary, boost: boost)
    }
}
