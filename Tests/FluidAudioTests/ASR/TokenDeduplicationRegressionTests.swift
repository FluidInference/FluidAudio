import XCTest

@testable import FluidAudio

/// Regression tests for token deduplication algorithms.
/// These tests capture the behavior BEFORE refactoring to ensure the new SequenceMatcher
/// utilities preserve exact behavior after extraction.
final class TokenDeduplicationRegressionTests: XCTestCase {

    // MARK: - AsrManager Token Deduplication Tests

    /// Test punctuation deduplication (Stage 1). Ids are the v3 vocabulary's
    /// `.` `?` `!` (7883 / 7956 / 8020); the pre-#905 constant carried 7952 (`й`)
    /// and 7948 (`ó`) instead, so those must no longer count as punctuation.
    func testRemoveDuplicateTokenSequence_PunctuationDeduplication() async throws {
        let asrManager = AsrManager()

        // Period duplicated at the boundary (default fallback = v3 constant).
        let (deduped1, removed1) = asrManager.removeDuplicateTokenSequence(
            previous: [100, 101, 7883],
            current: [7883, 102, 103]
        )
        XCTAssertEqual(deduped1, [102, 103], "Should remove duplicate punctuation token")
        XCTAssertEqual(removed1, 1, "Should report 1 removed token")

        // Question mark duplicated.
        let (deduped2, removed2) = asrManager.removeDuplicateTokenSequence(
            previous: [200, 201, 7956],
            current: [7956, 202, 203]
        )
        XCTAssertEqual(deduped2, [202, 203], "Should remove duplicate question mark")
        XCTAssertEqual(removed2, 1, "Should report 1 removed token")

        // Exclamation mark duplicated.
        let (deduped3, removed3) = asrManager.removeDuplicateTokenSequence(
            previous: [300, 301, 8020],
            current: [8020, 302, 303]
        )
        XCTAssertEqual(deduped3, [302, 303], "Should remove duplicate exclamation mark")
        XCTAssertEqual(removed3, 1, "Should report 1 removed token")

        // The old guesses are letters in v3 (`й`, `ó`): a repeated one is not a
        // punctuation duplicate. Stages 2/3 fall back to ID equality without
        // timestamps, so use different ids around it to keep them out of play.
        let (deduped4, removed4) = asrManager.removeDuplicateTokenSequence(
            previous: [400, 401, 7952],
            current: [7948, 402, 403]
        )
        XCTAssertEqual(deduped4, [7948, 402, 403])
        XCTAssertEqual(removed4, 0)

        // A vocabulary-resolved set (v2 ids: `.` 841, `?` 854, `!` 885) is
        // honoured when passed explicitly; the v3 fallback would not match.
        let v2 = ASRConstants.punctuationTokenIds(in: [841: ".", 854: "?", 885: "!", 7883: "▁the"])
        XCTAssertEqual(v2, [841, 854, 885])
        let (deduped5, removed5) = asrManager.removeDuplicateTokenSequence(
            previous: [500, 501, 854],
            current: [854, 502, 503],
            punctuationTokens: v2
        )
        XCTAssertEqual(deduped5, [502, 503], "Should remove the v2 question mark")
        XCTAssertEqual(removed5, 1)
    }

    /// Test suffix-prefix overlap (Stage 2)
    func testRemoveDuplicateTokenSequence_SuffixPrefixOverlap() async throws {
        let asrManager = AsrManager()

        // Test case: 2-token overlap
        let (deduped1, removed1) = asrManager.removeDuplicateTokenSequence(
            previous: [100, 101, 102],
            current: [101, 102, 103, 104]
        )
        XCTAssertEqual(deduped1, [103, 104], "Should remove 2-token overlap")
        XCTAssertEqual(removed1, 2, "Should report 2 removed tokens")

        // Test case: 3-token overlap
        let (deduped2, removed2) = asrManager.removeDuplicateTokenSequence(
            previous: [100, 101, 102, 103],
            current: [101, 102, 103, 104, 105]
        )
        XCTAssertEqual(deduped2, [104, 105], "Should remove 3-token overlap")
        XCTAssertEqual(removed2, 3, "Should report 3 removed tokens")

        // Test case: Maximum overlap (12 tokens - maxOverlap default)
        let previous = Array(100..<115)  // 15 tokens
        let current = Array(103..<120)  // Overlap of 12 tokens (103-114)
        let (deduped3, removed3) = asrManager.removeDuplicateTokenSequence(
            previous: previous,
            current: current
        )
        XCTAssertEqual(deduped3, Array(115..<120), "Should remove up to maxOverlap tokens")
        XCTAssertEqual(removed3, 12, "Should respect maxOverlap limit")
    }

    /// Test bounded substring search (Stage 3)
    func testRemoveDuplicateTokenSequence_BoundedSubstringSearch() async throws {
        let asrManager = AsrManager()

        // Test case: Overlap not at exact boundary but within search window
        let (deduped1, removed1) = asrManager.removeDuplicateTokenSequence(
            previous: [100, 101, 102, 103, 104],
            current: [999, 102, 103, 104, 105]  // Match starts at offset 1 in current
        )
        // Should find [102, 103, 104] match at position 1 in current
        XCTAssertEqual(deduped1, [105], "Should find and remove offset overlap")
        XCTAssertTrue(removed1 == 4, "Should remove offset (1) + match length (3)")
    }

    /// Test edge cases
    func testRemoveDuplicateTokenSequence_EdgeCases() async throws {
        let asrManager = AsrManager()

        // Test case: No overlap
        let (deduped1, removed1) = asrManager.removeDuplicateTokenSequence(
            previous: [100, 101, 102],
            current: [200, 201, 202]
        )
        XCTAssertEqual(deduped1, [200, 201, 202], "Should return original if no overlap")
        XCTAssertEqual(removed1, 0, "Should report 0 removed tokens")

        // Test case: Empty current
        let (deduped2, removed2) = asrManager.removeDuplicateTokenSequence(
            previous: [100, 101, 102],
            current: []
        )
        XCTAssertEqual(deduped2, [] as [Int], "Should return empty for empty current")
        XCTAssertEqual(removed2, 0, "Should report 0 removed tokens")

        // Test case: Empty previous
        let (deduped3, removed3) = asrManager.removeDuplicateTokenSequence(
            previous: [],
            current: [100, 101, 102]
        )
        XCTAssertEqual(deduped3, [100, 101, 102], "Should return original if previous empty")
        XCTAssertEqual(removed3, 0, "Should report 0 removed tokens")

        // Test case: Single token overlap (too short, minimum is 2)
        let (deduped4, removed4) = asrManager.removeDuplicateTokenSequence(
            previous: [100, 101],
            current: [101, 102]
        )
        // Single token overlaps are only handled for punctuation in Stage 1
        // For non-punctuation, minimum match is 2 tokens
        XCTAssertEqual(deduped4, [101, 102], "Should not remove single non-punctuation overlap")
        XCTAssertEqual(removed4, 0, "Should report 0 removed tokens")
    }

    /// Test combined scenarios (punctuation + overlap)
    func testRemoveDuplicateTokenSequence_CombinedScenarios() async throws {
        let asrManager = AsrManager()

        // Test case: Punctuation removal followed by suffix-prefix match
        // Previous ends with period, current starts with period + has overlap
        let (deduped1, removed1) = asrManager.removeDuplicateTokenSequence(
            previous: [100, 101, 7883],
            current: [7883, 101, 102, 103]
        )
        // Stage 1: Remove punctuation (7883), working = [101, 102, 103]
        // Stage 2: No suffix-prefix match because previous doesn't end with 101
        XCTAssertEqual(deduped1, [101, 102, 103], "Should only remove punctuation")
        XCTAssertEqual(removed1, 1, "Should report 1 removed (punctuation)")
    }

    // MARK: - Issue #787: Temporal gating of prefix-collision dedup

    /// Token IDs from issue #787: two different Russian words that share the
    /// leading subword prefix " тра" + "ран" (= " тран").
    /// 6841 = " тра" (leading space / word-start marker), 2394 = "ран".
    private static let sharedPrefixA = 6841  // " тра"
    private static let sharedPrefixB = 2394  // "ран"

    /// The earlier word (трансформацию) sits in the tail of the accumulated
    /// history; the later, different word (транскрибируется) opens the new chunk.
    private var previousWithEarlierWord: [Int] {
        [10, 11, 12, Self.sharedPrefixA, Self.sharedPrefixB, 9001, 13, 14, 15]
    }
    private var currentWithLaterWord: [Int] {
        [Self.sharedPrefixA, Self.sharedPrefixB, 9002, 20, 21]
    }

    /// Without timestamps the legacy id-only matcher still strips the shared
    /// prefix — this documents the #787 bug and pins the fallback behavior.
    func testDedup_787_NoTimestamps_LegacyStripsSharedPrefix() {
        let asrManager = AsrManager()
        let (deduped, removed) = asrManager.removeDuplicateTokenSequence(
            previous: previousWithEarlierWord,
            current: currentWithLaterWord
        )
        XCTAssertEqual(deduped, [9002, 20, 21], "Legacy id-only path removes the shared prefix")
        XCTAssertEqual(removed, 2)
    }

    /// With global timestamps that put the two occurrences ~10s apart, the shared
    /// prefix must NOT be treated as a duplicate — the later word stays intact.
    func testDedup_787_FarApartTimestamps_KeepsSharedPrefix() {
        let asrManager = AsrManager()
        // 6841@frame 3, 2394@frame 4 in the earlier word.
        let previousTs = [0, 1, 2, 3, 4, 5, 6, 7, 8]
        // Same token IDs but ~10.4s (130 frames) later — a different utterance.
        let currentTs = [130, 131, 132, 133, 134]

        let (deduped, removed) = asrManager.removeDuplicateTokenSequence(
            previous: previousWithEarlierWord,
            current: currentWithLaterWord,
            previousTimestamps: previousTs,
            currentTimestamps: currentTs
        )
        XCTAssertEqual(
            deduped, currentWithLaterWord,
            "Temporally distant prefix collision must not be deduped (#787)")
        XCTAssertEqual(removed, 0)
    }

    /// A genuine chunk-boundary duplicate (same acoustic moment, near-identical
    /// global timestamps) must still be deduped when timestamps are supplied.
    func testDedup_787_CloseTimestamps_StillDedupes() {
        let asrManager = AsrManager()
        let previousTs = [0, 1, 2, 3, 4, 5, 6, 7, 8]
        // Same region re-decoded in the overlapping window: a few frames of jitter.
        let currentTs = [3, 4, 5, 6, 7]

        let (deduped, removed) = asrManager.removeDuplicateTokenSequence(
            previous: previousWithEarlierWord,
            current: currentWithLaterWord,
            previousTimestamps: previousTs,
            currentTimestamps: currentTs
        )
        XCTAssertEqual(deduped, [9002, 20, 21], "Real boundary overlap should still be deduped")
        XCTAssertEqual(removed, 2)
    }

    /// A gap just outside `frameTolerance` is rejected; just inside is accepted.
    func testDedup_787_ToleranceBoundary() {
        let asrManager = AsrManager()
        let previousTs = [0, 1, 2, 3, 4, 5, 6, 7, 8]
        let tolerance = ASRConstants.duplicateFrameTolerance

        // prefix at prev frame 3; current just beyond tolerance -> keep
        let justOutside = [3 + tolerance + 1, 3 + tolerance + 2, 100, 101, 102]
        let (dedupedOut, removedOut) = asrManager.removeDuplicateTokenSequence(
            previous: previousWithEarlierWord, current: currentWithLaterWord,
            previousTimestamps: previousTs, currentTimestamps: justOutside)
        XCTAssertEqual(removedOut, 0, "Gap beyond tolerance is not a duplicate")
        XCTAssertEqual(dedupedOut, currentWithLaterWord)

        // current just within tolerance -> dedup
        let justInside = [3 + tolerance, 4 + tolerance, 100, 101, 102]
        let (dedupedIn, removedIn) = asrManager.removeDuplicateTokenSequence(
            previous: previousWithEarlierWord, current: currentWithLaterWord,
            previousTimestamps: previousTs, currentTimestamps: justInside)
        XCTAssertEqual(removedIn, 2, "Gap within tolerance is a duplicate")
        XCTAssertEqual(dedupedIn, [9002, 20, 21])
    }

    // MARK: - SequenceMatcher Utility Tests

    /// Test SequenceMatcher.findSuffixPrefixMatch
    func testSequenceMatcher_SuffixPrefixMatch() {
        let previous = [100, 101, 102, 103]
        let current = [102, 103, 104, 105]

        let exactMatcher: (Int, Int) -> Bool = { $0 == $1 }

        let match = SequenceMatcher.findSuffixPrefixMatch(
            previous: previous,
            current: current,
            maxOverlap: 12,
            matcher: exactMatcher
        )

        XCTAssertNotNil(match, "Should find suffix-prefix match")
        XCTAssertEqual(match?.leftStartIndex, 2, "Should start at index 2 in previous")
        XCTAssertEqual(match?.rightStartIndex, 0, "Should start at index 0 in current")
        XCTAssertEqual(match?.length, 2, "Should match 2 tokens")
    }

    /// Test SequenceMatcher.findBoundedSubstringMatch
    func testSequenceMatcher_BoundedSubstringMatch() {
        let previous = [100, 101, 102, 103, 104]
        let current = [999, 102, 103, 104, 105]

        let exactMatcher: (Int, Int) -> Bool = { $0 == $1 }

        let match = SequenceMatcher.findBoundedSubstringMatch(
            previous: previous,
            current: current,
            maxSearchLength: 15,
            boundarySearchFrames: 10,
            matcher: exactMatcher
        )

        XCTAssertNotNil(match, "Should find bounded substring match")
        XCTAssertEqual(match?.leftStartIndex, 2, "Should start at index 2 in previous")
        XCTAssertEqual(match?.rightStartIndex, 1, "Should start at index 1 in current")
        XCTAssertEqual(match?.length, 3, "Should match 3 tokens")
    }

    /// Test SequenceMatcher.findLongestCommonSubsequence
    func testSequenceMatcher_LongestCommonSubsequence() {
        let left = [1, 2, 3, 4, 5]
        let right = [2, 3, 5, 6]

        let exactMatcher: (Int, Int) -> Bool = { $0 == $1 }

        let matches = SequenceMatcher.findLongestCommonSubsequence(
            left: left,
            right: right,
            matcher: exactMatcher
        )

        // LCS should find: 2, 3, 5 (indices: (1,0), (2,1), (4,2))
        XCTAssertEqual(matches.count, 3, "Should find 3 single-element matches")
        XCTAssertEqual(matches[0].leftStartIndex, 1, "First match at left[1]")
        XCTAssertEqual(matches[0].rightStartIndex, 0, "First match at right[0]")
        XCTAssertEqual(matches[1].leftStartIndex, 2, "Second match at left[2]")
        XCTAssertEqual(matches[1].rightStartIndex, 1, "Second match at right[1]")
        XCTAssertEqual(matches[2].leftStartIndex, 4, "Third match at left[4]")
        XCTAssertEqual(matches[2].rightStartIndex, 2, "Third match at right[2]")
    }

    /// Test SequenceMatcher.findContiguousMatches
    func testSequenceMatcher_ContiguousMatches() {
        let left = [1, 2, 3, 4, 5]
        let right = [2, 3, 4, 6, 7]

        let exactMatcher: (Int, Int) -> Bool = { $0 == $1 }

        let matches = SequenceMatcher.findContiguousMatches(
            left: left,
            right: right,
            matcher: exactMatcher
        )

        // Should find contiguous sequence: 2, 3, 4
        XCTAssertEqual(matches.count, 3, "Should find 3 contiguous matches")
        XCTAssertEqual(matches[0].leftStartIndex, 1, "First match at left[1]")
        XCTAssertEqual(matches[0].rightStartIndex, 0, "First match at right[0]")
        XCTAssertEqual(matches[1].leftStartIndex, 2, "Second match at left[2]")
        XCTAssertEqual(matches[1].rightStartIndex, 1, "Second match at right[1]")
        XCTAssertEqual(matches[2].leftStartIndex, 3, "Third match at left[3]")
        XCTAssertEqual(matches[2].rightStartIndex, 2, "Third match at right[2]")
    }

    /// Test SequenceMatcher.consolidateMatches
    func testSequenceMatcher_ConsolidateMatches() {
        // Create single-element matches that should be consolidated
        let matches = [
            SequenceMatch(leftStartIndex: 0, rightStartIndex: 0, length: 1),
            SequenceMatch(leftStartIndex: 1, rightStartIndex: 1, length: 1),
            SequenceMatch(leftStartIndex: 2, rightStartIndex: 2, length: 1),
            // Gap here
            SequenceMatch(leftStartIndex: 5, rightStartIndex: 5, length: 1),
            SequenceMatch(leftStartIndex: 6, rightStartIndex: 6, length: 1),
        ]

        let consolidated = SequenceMatcher<Int>.consolidateMatches(matches)

        XCTAssertEqual(consolidated.count, 2, "Should consolidate into 2 sequences")
        XCTAssertEqual(consolidated[0].leftStartIndex, 0, "First sequence starts at 0")
        XCTAssertEqual(consolidated[0].length, 3, "First sequence has length 3")
        XCTAssertEqual(consolidated[1].leftStartIndex, 5, "Second sequence starts at 5")
        XCTAssertEqual(consolidated[1].length, 2, "Second sequence has length 2")
    }

    // MARK: - Performance Tests

    /// Test performance of suffix-prefix matching
    func testPerformance_SuffixPrefixMatching() {
        let previous = Array(0..<1000)
        let current = Array(900..<2000)  // 100 token overlap

        let exactMatcher: (Int, Int) -> Bool = { $0 == $1 }

        measure {
            _ = SequenceMatcher.findSuffixPrefixMatch(
                previous: previous,
                current: current,
                maxOverlap: 12,
                matcher: exactMatcher
            )
        }
    }

    /// Test performance of LCS
    func testPerformance_LCS() {
        let left = Array(0..<100)
        let right = Array(50..<150)

        let exactMatcher: (Int, Int) -> Bool = { $0 == $1 }

        measure {
            _ = SequenceMatcher.findLongestCommonSubsequence(
                left: left,
                right: right,
                matcher: exactMatcher
            )
        }
    }

    // MARK: - Issue #855: last-window overlap re-decode must be stripped

    /// Captured from the issue #855 repro (repetitive speech, final flush window
    /// re-decoded from frame 0): the previous tail ends "...would go for where we
    /// would." and the re-decode repeats that run 1-3 frames later before the new
    /// words (" remove filler words."). The temporally-gated dedup must strip the
    /// re-decoded overlap (including the partial leading token) and keep the new
    /// trailing words.
    func testDedup_855_LastWindowRedecodeStripped() {
        let asrManager = AsrManager()
        let previous = [
            4223, 6882, 317, 910, 3463, 6314, 1316, 7950, 283, 7877, 1974, 4223, 1455, 509, 6843, 750, 4223, 7883,
        ]
        let previousTs = [100, 103, 105, 106, 108, 111, 113, 115, 117, 120, 122, 124, 126, 128, 130, 131, 134, 137]
        // 5831 is a partial word at the window edge; 4223...4223 re-decodes the
        // previous tail; 4942... are the genuinely new trailing words.
        let current = [5831, 4223, 1455, 509, 6843, 750, 4223, 4942, 1337, 309, 6312, 4128, 7870, 7883]
        let currentTs = [122, 125, 127, 130, 133, 135, 137, 139, 141, 144, 146, 150, 152, 154]

        let (deduped, removed) = asrManager.removeDuplicateTokenSequence(
            previous: previous,
            current: current,
            previousTimestamps: previousTs,
            currentTimestamps: currentTs
        )
        XCTAssertEqual(
            deduped, [4942, 1337, 309, 6312, 4128, 7870, 7883],
            "Re-decoded overlap must be stripped; trailing words must survive")
        XCTAssertEqual(removed, 7)
    }

    /// Same trace with the timestamps 10s apart: the identical token runs are then
    /// genuine repetition, not a seam duplicate, and must be kept (gate holds).
    func testDedup_855_FarApartRepetitionKept() {
        let asrManager = AsrManager()
        let previous = [1974, 4223, 1455, 509, 6843, 750, 4223]
        let previousTs = [10, 12, 14, 16, 18, 20, 22]
        let current = [1974, 4223, 1455, 509, 6843, 750, 4223, 4942]
        let currentTs = [145, 147, 149, 151, 153, 155, 157, 159]

        let (deduped, removed) = asrManager.removeDuplicateTokenSequence(
            previous: previous,
            current: current,
            previousTimestamps: previousTs,
            currentTimestamps: currentTs
        )
        XCTAssertEqual(deduped, current, "Repetition ~10s later is not a seam duplicate")
        XCTAssertEqual(removed, 0)
    }

    // MARK: - Issues #855 / #897: window re-decode plan (decoder-entry behavior)

    /// The plan drives the production decoder entry: frame-0 re-decode plus an
    /// emission cutoff. Removing the production change removes this helper, so
    /// these tests are coupled to the fix itself, not just to dedup.
    func testRedecodePlan_LastStreamingChunk() {
        let plan = AsrManager.redecodePlan(
            redecode: true,
            previousTokens: [1, 2, 3],
            previousTokenTimestamps: [130, 134, 137],
            globalFrameOffset: 112
        )
        XCTAssertEqual(plan.initialTimeIndexOverride, 0, "Final window must re-decode from frame 0")
        XCTAssertEqual(
            plan.emitTokensAfterFrame,
            137 - 112 - AsrManager.redecodeEmissionJitterFrames,
            "Cutoff = last emitted frame in window-local space minus the jitter margin")
    }

    func testRedecodePlan_CutoffClampedToZero() {
        let plan = AsrManager.redecodePlan(
            redecode: true,
            previousTokens: [1],
            previousTokenTimestamps: [3],
            globalFrameOffset: 112
        )
        XCTAssertEqual(plan.initialTimeIndexOverride, 0)
        XCTAssertEqual(plan.emitTokensAfterFrame, 0, "Cutoff before the window start suppresses nothing")
    }

    /// Every window after the first is a re-decode (#897), not only the final
    /// one: the plan is the same, anchored at the previous window's last word.
    func testRedecodePlan_AppliesToInteriorWindows() {
        let interior = AsrManager.redecodePlan(
            redecode: true,
            previousTokens: [10, 11, 12],
            previousTokenTimestamps: [100, 104, 109],
            globalFrameOffset: 62,
            lastWordStartFrame: 104
        )
        XCTAssertEqual(interior.initialTimeIndexOverride, 0, "Interior windows re-decode from frame 0 too")
        XCTAssertEqual(interior.emitTokensAfterFrame, 104 - 62 - AsrManager.redecodeEmissionJitterFrames)
    }

    func testRedecodePlan_DistinguishesFirstWindowFromEmptyFinalRedecode() {
        let legacy = AsrManager.redecodePlan(
            redecode: false,
            previousTokens: [1, 2],
            previousTokenTimestamps: [10, 20],
            globalFrameOffset: 0
        )
        XCTAssertNil(legacy.initialTimeIndexOverride, "Callers that opt out keep legacy navigation")
        XCTAssertNil(legacy.emitTokensAfterFrame)

        let noTimestamps = AsrManager.redecodePlan(
            redecode: true,
            previousTokens: [1, 2],
            previousTokenTimestamps: nil,
            globalFrameOffset: 0
        )
        XCTAssertNil(noTimestamps.initialTimeIndexOverride, "Batch callers (no timestamps) keep legacy navigation")
        XCTAssertNil(noTimestamps.emitTokensAfterFrame)

        let firstWindow = AsrManager.redecodePlan(
            redecode: false,
            previousTokens: [],
            previousTokenTimestamps: [],
            globalFrameOffset: 0
        )
        XCTAssertNil(firstWindow.initialTimeIndexOverride, "A first window keeps normal navigation")
        XCTAssertNil(firstWindow.emitTokensAfterFrame)

        let emptyFinalWindow = AsrManager.redecodePlan(
            redecode: true,
            previousTokens: [],
            previousTokenTimestamps: [],
            globalFrameOffset: 0
        )
        XCTAssertEqual(
            emptyFinalWindow.initialTimeIndexOverride, 0,
            "An EOF re-decode must reset navigation advanced by token-empty windows")
        XCTAssertNil(emptyFinalWindow.emitTokensAfterFrame, "No emitted prefix needs suppression")
    }

    /// Clip 03 at chunk 9 (#897): the re-decode after the seam reads `and the
    /// net new code and analyzing`; `code` repeats 20 frames after the previous
    /// window's `old code`. With the legacy 2 s tolerance the bounded substring
    /// matcher paired the two `c ode` sequences and chopped the whole prefix;
    /// the re-decode path passes twice the jitter margin instead.
    func testRemoveDuplicateTokenSequence_RedecodeToleranceKeepsRepeatedWord() {
        let asrManager = AsrManager()
        let previous = [506, 768, 7874, 298, 3241]  // ▁the ▁ol d ▁c ode
        let previousTs = [119, 122, 125, 128, 130]
        let current = [575, 506, 2464, 409, 7898, 298, 3241, 575, 6709]  // ▁and ▁the ▁net ▁ne w ▁c ode ▁and ▁anal
        let currentTs = [134, 137, 138, 143, 145, 148, 150, 155, 159]
        let legacy = asrManager.removeDuplicateTokenSequence(
            previous: previous, current: current, previousTimestamps: previousTs, currentTimestamps: currentTs,
            frameTolerance: ASRConstants.duplicateFrameTolerance)
        XCTAssertEqual(legacy.removedCount, 7, "documents the legacy false positive")
        let redecode = asrManager.removeDuplicateTokenSequence(
            previous: previous, current: current, previousTimestamps: previousTs, currentTimestamps: currentTs,
            frameTolerance: 2 * AsrManager.redecodeEmissionJitterFrames)
        XCTAssertEqual(redecode.removedCount, 0)
        XCTAssertEqual(redecode.deduped, current)
        // A genuine jitter duplicate inside the margin is still stripped.
        let jitter = asrManager.removeDuplicateTokenSequence(
            previous: previous, current: [298, 3241, 575], previousTimestamps: previousTs,
            currentTimestamps: [131, 133, 136], frameTolerance: 2 * AsrManager.redecodeEmissionJitterFrames)
        XCTAssertEqual(jitter.deduped, [575])
        XCTAssertEqual(jitter.removedCount, 2)
    }

    // MARK: - Issue #897: window seam reconciliation

    /// Clip 03 of the #855 fixtures: window 1 ends `▁and`@153 `▁an`@156 (the
    /// fragment of "analyzing" cut by the window edge); the re-decoded final
    /// window emits `,`@152 `▁and`@155 `▁anal`@159 `y`@162 … The cutoff must
    /// anchor at the last word start, the fragment must go, and the seam
    /// comma plus the re-emitted `and` must not survive as duplicates.
    func testRedecodePlan_CutoffAnchorsAtLastWordStart() {
        let plan = AsrManager.redecodePlan(
            redecode: true,
            previousTokens: [10, 11, 12, 13],
            previousTokenTimestamps: [147, 149, 153, 156],
            globalFrameOffset: 112,
            lastWordStartFrame: 156
        )
        XCTAssertEqual(plan.emitTokensAfterFrame, 156 - 112 - AsrManager.redecodeEmissionJitterFrames)
        // A multi-token last word anchors at its first token, not its last.
        let multi = AsrManager.redecodePlan(
            redecode: true,
            previousTokens: [10, 11, 12],
            previousTokenTimestamps: [140, 150, 160],
            globalFrameOffset: 112,
            lastWordStartFrame: 150
        )
        XCTAssertEqual(multi.emitTokensAfterFrame, 150 - 112 - AsrManager.redecodeEmissionJitterFrames)
    }

    func testTrailingWordStartIndex() {
        XCTAssertEqual(AsrManager.trailingWordStartIndex(pieces: ["▁c", "ode", "▁and", "▁an"]), 3)
        // The loaded vocabulary normalizes the boundary to a leading space.
        XCTAssertEqual(AsrManager.trailingWordStartIndex(pieces: [" c", "ode", " and", " an"]), 3)
        XCTAssertEqual(AsrManager.trailingWordStartIndex(pieces: ["▁c", "ode", "▁anal", "y", "z"]), 2)
        XCTAssertNil(AsrManager.trailingWordStartIndex(pieces: ["▁one", "word"]), "index 0 would drop everything")
        XCTAssertNil(AsrManager.trailingWordStartIndex(pieces: ["no", "starts"]))
        XCTAssertNil(AsrManager.trailingWordStartIndex(pieces: []))
    }

    /// A re-decoded apostrophe suffix glues the last word to a word a token
    /// subscriber already holds as stable (`▁it` stable, then `'` `s`). The next
    /// re-decode must retire only what lies past that stable prefix.
    func testRedecodeWordStart_NeverCutsIntoThePublishedStablePrefix() {
        let pieces = ["▁say", "▁it", "'", "s"]
        XCTAssertEqual(AsrManager.trailingWordStartIndex(pieces: pieces), 1)
        XCTAssertEqual(AsrManager.redecodeWordStart(pieces: pieces, stableTokenFloor: 0), 1)
        XCTAssertEqual(AsrManager.redecodeWordStart(pieces: pieces, stableTokenFloor: 2), 2)
        XCTAssertNil(
            AsrManager.redecodeWordStart(pieces: pieces, stableTokenFloor: 4),
            "an all-stable previous window has no word left to re-decode")
        XCTAssertNil(AsrManager.redecodeWordStart(pieces: ["▁one", "word"], stableTokenFloor: 0))
    }

    /// With the stable floor the seam can start mid-word (`'` after a stable
    /// `▁it`). Reconciliation may retire only tokens from that start onwards.
    func testReconcileFinalWindowSeam_MidWordStartNeverRetiresTheStablePrefix() {
        let previousPieces = ["▁say", "▁it", "'", "s"]
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3, 4],
            previousTimestamps: [10, 20, 25, 28],
            trailingWordStart: 2,
            currentTokens: [3, 4, 5],
            currentTimestamps: [25, 28, 40],
            currentPieces: ["'", "s", "▁now"],
            previousPieces: previousPieces
        )
        XCTAssertLessThanOrEqual(seam.droppedPrevious, previousPieces.count - 2)
        XCTAssertLessThan(seam.droppedCurrent, 3, "the new word after the seam is kept")
    }

    /// The floor splits `▁it ' s` after a stable `▁it`, and the re-decode emits the
    /// whole word again. Its copy of `▁it` goes before reconciliation, so the
    /// stable prefix is not repeated: `say it's now`, never `say it it's now`.
    func testFullWordReemissionAcrossAMidWordFloorKeepsTheStablePrefixOnce() {
        let previousTokens = [1, 2, 3, 4]
        let previousTimestamps = [10, 20, 25, 28]
        let previousPieces = ["▁say", "▁it", "'", "s"]
        var currentTokens = [2, 3, 4, 5]
        var currentTimestamps = [20, 25, 28, 40]
        var currentPieces = ["▁it", "'", "s", "▁now"]
        let flooredStart = AsrManager.redecodeWordStart(pieces: previousPieces, stableTokenFloor: 2)
        XCTAssertEqual(flooredStart, 2)

        let copy = AsrManager.reemittedStableWordHead(
            previousTokens: previousTokens, previousTimestamps: previousTimestamps,
            wordStart: 1, flooredStart: 2,
            currentTokens: currentTokens, currentTimestamps: currentTimestamps)
        XCTAssertEqual(copy, 1)
        currentTokens.removeFirst(copy)
        currentTimestamps.removeFirst(copy)
        currentPieces.removeFirst(copy)

        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: previousTokens, previousTimestamps: previousTimestamps,
            trailingWordStart: 2, currentTokens: currentTokens, currentTimestamps: currentTimestamps,
            currentPieces: currentPieces, previousPieces: previousPieces)
        let merged =
            Array(previousPieces.dropLast(seam.droppedPrevious))
            + Array(currentPieces.dropFirst(seam.droppedCurrent))
        XCTAssertEqual(merged, ["▁say", "▁it", "'", "s", "▁now"])
        XCTAssertGreaterThanOrEqual(previousPieces.count - seam.droppedPrevious, 2, "the stable prefix stays")
    }

    /// Only an exact, in-place copy of the stable part is removed.
    func testStableWordHeadNeedsTheSameTokensAtTheSameFrames() {
        func head(_ tokens: [Int], _ frames: [Int], wordStart: Int = 1) -> Int {
            AsrManager.reemittedStableWordHead(
                previousTokens: [1, 2, 3, 4], previousTimestamps: [10, 20, 25, 28],
                wordStart: wordStart, flooredStart: 2, currentTokens: tokens, currentTimestamps: frames)
        }
        XCTAssertEqual(head([2, 3], [20, 25]), 1)
        XCTAssertEqual(head([9, 3], [20, 25]), 0, "a different word is new speech")
        XCTAssertEqual(head([2, 3], [90, 95]), 0, "a later `it` is a real repetition")
        XCTAssertEqual(head([2, 3], [20, 25], wordStart: 2), 0, "no split word, nothing to remove")
    }

    /// Clip 03 of the #855 fixtures: previous `▁c ode ▁and ▁an`, re-decode
    /// `, ▁and ▁anal y z ing`. `an` is a strict prefix of `analyzing`: retire it;
    /// the seam comma and the re-emitted `and` (dup of the kept `and`@153) go.
    func testReconcileFinalWindowSeam_FragmentPrefixRetiresAndStripsSeam() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3, 4],
            previousTimestamps: [147, 149, 153, 156],
            trailingWordStart: 3,
            currentTokens: [99, 3, 5, 6, 7, 8],
            currentTimestamps: [152, 155, 159, 162, 164, 166],
            currentPieces: [",", " and", " anal", "y", "z", "ing"],
            previousPieces: [" c", "ode", " and", " an"]
        )
        XCTAssertEqual(seam.droppedPrevious, 1)
        XCTAssertEqual(seam.droppedCurrent, 2)
    }

    /// #897 corpus `99C654B5`: previous `… ▁in ▁the ▁box`, re-decode `x , ▁but …`.
    /// The leading `x` is a continuation piece — the tail of `box`, whose start
    /// fell under the cutoff — so `box` is kept and `x` dropped; the comma is
    /// real. The first version of this rule produced `in thex`.
    func testReconcileFinalWindowSeam_ContinuationHeadKeepsPreviousWord() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3],
            previousTimestamps: [300, 303, 306],
            trailingWordStart: 2,
            currentTokens: [30, 99, 31, 32],
            currentTimestamps: [308, 309, 311, 314],
            currentPieces: ["x", ",", " but", " she"],
            previousPieces: [" in", " the", " box"]
        )
        XCTAssertEqual(seam.droppedPrevious, 0, "`but` is not `box` nor an extension of it")
        XCTAssertEqual(seam.droppedCurrent, 1, "only the continuation tail `x` goes; the comma stays")
    }

    /// #897 corpus `0A575FDA`: previous `… ▁capture ▁every`, re-decode
    /// `turing ▁everything ▁saying`. The continuation `turing` is dropped, and
    /// `every` is a strict prefix of `everything`: retire the fragment.
    func testReconcileFinalWindowSeam_ContinuationThenPrefixRetires() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2],
            previousTimestamps: [400, 404],
            trailingWordStart: 1,
            currentTokens: [40, 41, 42],
            currentTimestamps: [407, 409, 414],
            currentPieces: ["turing", " everything", " saying"],
            previousPieces: [" capture", " every"]
        )
        XCTAssertEqual(seam.droppedPrevious, 1)
        XCTAssertEqual(seam.droppedCurrent, 1)
    }

    /// Same word re-emitted: keep the previous copy (it carries the period the
    /// re-decode omits at the audio end) and drop the re-emission as a duplicate.
    func testReconcileFinalWindowSeam_SameWordKeepsPreviousAndDropsReemission() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3, 4],  // … ▁them ▁out .
            previousTimestamps: [250, 254, 258, 261],
            trailingWordStart: 2,
            currentTokens: [3, 9],
            currentTimestamps: [259, 270],
            currentPieces: [" out", " uh"],
            previousPieces: [" help", " them", " out", "."]
        )
        XCTAssertEqual(seam.droppedPrevious, 0)
        XCTAssertEqual(seam.droppedCurrent, 1)
    }

    /// #897 corpus doubled-word shape: previous `… ▁two .`, re-decode `. ▁two ▁in`.
    /// The re-emitted period duplicates the kept one and the word behind it
    /// duplicates `two`: both go, nothing is retired.
    func testReconcileFinalWindowSeam_DuplicatePunctuationThenWordBothDropped() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 7883],  // ▁or ▁two .
            previousTimestamps: [200, 203, 205],
            trailingWordStart: 1,
            currentTokens: [7883, 2, 5],
            currentTimestamps: [204, 206, 212],
            currentPieces: [".", " two", " in"],
            previousPieces: [" or", " two", "."]
        )
        XCTAssertEqual(seam.droppedPrevious, 0)
        XCTAssertEqual(seam.droppedCurrent, 2)
    }

    /// A different word overlapping the previous word's span (`properly.` vs
    /// `correctly.`): the re-decode disagrees with more context — retire.
    func testReconcileFinalWindowSeam_DifferentOverlappingWordRetires() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 7883],
            previousTimestamps: [100, 104, 108],
            trailingWordStart: 1,
            currentTokens: [9, 7883, 10],
            currentTimestamps: [105, 109, 120],
            currentPieces: [" correctly", ".", " and"],
            previousPieces: [" it", " properly", "."]
        )
        XCTAssertEqual(seam.droppedPrevious, 2)
        XCTAssertEqual(seam.droppedCurrent, 0)
    }

    /// A different word that starts *after* the previous word's span: the
    /// re-decode skipped the previous word — keep it, drop nothing.
    func testReconcileFinalWindowSeam_LaterWordKeepsPrevious() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3],
            previousTimestamps: [100, 104, 108],
            trailingWordStart: 2,
            currentTokens: [9, 10],
            currentTimestamps: [130, 134],
            currentPieces: [" later", " words"],
            previousPieces: [" a", " b", " kept"]
        )
        XCTAssertEqual(seam.droppedPrevious, 0)
        XCTAssertEqual(seam.droppedCurrent, 0)
    }

    func testIsPunctuationPiece() {
        XCTAssertTrue(AsrManager.isPunctuationPiece(","))
        XCTAssertTrue(AsrManager.isPunctuationPiece("▁."))
        XCTAssertTrue(AsrManager.isPunctuationPiece(" ?"))
        XCTAssertFalse(AsrManager.isPunctuationPiece(" and"))
        XCTAssertFalse(AsrManager.isPunctuationPiece("▁"))
        XCTAssertFalse(AsrManager.isPunctuationPiece(""))
    }

    /// Same word, different segmentation: the previous `▁out` is one piece, the
    /// re-decode spells it `▁o` `ut` with a comma behind. Id-level matching
    /// cannot see the duplicate, so the same-word branch must consume the whole
    /// re-emitted word range itself.
    func testReconcileFinalWindowSeam_SameWordDifferentSegmentationIsConsumed() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3],  // ▁them ▁out .
            previousTimestamps: [254, 258, 261],
            trailingWordStart: 1,
            currentTokens: [40, 41, 99, 50],  // ▁o ut , ▁and
            currentTimestamps: [259, 260, 262, 270],
            currentPieces: [" o", "ut", ",", " and"],
            previousPieces: [" them", " out", "."]
        )
        XCTAssertEqual(seam.droppedPrevious, 0)
        XCTAssertEqual(
            seam.droppedCurrent, 3,
            "both pieces of the re-emitted `out` go, and so does the comma behind it: the kept `out.` already carries its punctuation"
        )
    }

    /// Punctuation policy, the other way round: the kept previous word has no
    /// trailing punctuation, so the re-decoded period is the only one and stays.
    func testReconcileFinalWindowSeam_SameWordKeepsRedecodedPunctuationWhenPreviousHasNone() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2],  // ▁them ▁out
            previousTimestamps: [254, 258],
            trailingWordStart: 1,
            currentTokens: [2, 7883, 50],  // ▁out . ▁and
            currentTimestamps: [259, 261, 270],
            currentPieces: [" out", ".", " and"],
            previousPieces: [" them", " out"]
        )
        XCTAssertEqual(seam.droppedPrevious, 0)
        XCTAssertEqual(seam.droppedCurrent, 1, "only the re-emitted word; its period is the only one")
    }

    /// `well` vs `we'll`: the comparison form keeps interior apostrophes, so the
    /// re-decoded contraction is a *different* overlapping word and retires the
    /// earlier `well` instead of being consumed as a re-emission of it. Both
    /// tokenizations of the contraction are covered.
    func testReconcileFinalWindowSeam_ContractionIsNotTheSameWord() {
        XCTAssertNotEqual(AsrManager.wordCore([" well"]), AsrManager.wordCore([" we'll"]))
        XCTAssertNotEqual(AsrManager.wordCore([" cant"]), AsrManager.wordCore([" can\u{2019}t"]))
        XCTAssertEqual(AsrManager.wordCore([" we", "'", "ll"]), "we'll")
        XCTAssertEqual(AsrManager.wordCore([" out", "."]), "out")
        XCTAssertEqual(AsrManager.firstWordPieces([" we", "'", "ll", " go"]), [" we", "'", "ll"])
        // Only a bare apostrophe/hyphen joins; the boundary-marked variants the v3
        // vocabulary also carries (" '" = 7306, " -" = 5071) start a new word.
        for joiner in ["'", "\u{2019}", "-"] {
            XCTAssertTrue(AsrManager.isJoiningPunctuationPiece(joiner), joiner)
            XCTAssertFalse(AsrManager.isJoiningPunctuationPiece(" " + joiner), "space-marked " + joiner)
            XCTAssertFalse(AsrManager.isJoiningPunctuationPiece("▁" + joiner), "boundary-marked " + joiner)
        }
        XCTAssertFalse(AsrManager.isJoiningPunctuationPiece(","))
        XCTAssertEqual(
            AsrManager.firstWordPieces([" rock", " -", "and", " roll"]), [" rock"],
            "a boundary-marked hyphen ends the word; it is not absorbed")
        XCTAssertEqual(AsrManager.firstWordPieces([" rock", "-", "and", " roll"]), [" rock", "-", "and"])

        let singlePiece = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2],  // ▁and ▁well
            previousTimestamps: [96, 100],
            trailingWordStart: 1,
            currentTokens: [30, 31],  // ▁we'll ▁go
            currentTimestamps: [101, 108],
            currentPieces: [" we'll", " go"],
            previousPieces: [" and", " well"]
        )
        XCTAssertEqual(singlePiece.droppedPrevious, 1, "the re-decoded contraction replaces `well`")
        XCTAssertEqual(singlePiece.droppedCurrent, 0)

        let splitPieces = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2],
            previousTimestamps: [96, 100],
            trailingWordStart: 1,
            currentTokens: [30, 99, 32, 33],  // ▁we ' ll ▁go
            currentTimestamps: [101, 102, 103, 108],
            currentPieces: [" we", "'", "ll", " go"],
            previousPieces: [" and", " well"]
        )
        XCTAssertEqual(splitPieces.droppedPrevious, 1)
        XCTAssertEqual(splitPieces.droppedCurrent, 0)
    }

    /// A word that begins with a boundary-marked apostrophe (`▁'` `cause`) is one
    /// word, not leading punctuation plus a stray continuation. Same-word
    /// consumption must cover exactly that word.
    func testReconcileFinalWindowSeam_LeadingApostropheWordIsOneWord() {
        XCTAssertEqual(AsrManager.firstWordPieces([" '", "cause", " every"]), [" '", "cause"])
        XCTAssertEqual(AsrManager.wordCore([" '", "cause"]), "cause")
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3],  // ▁just ▁' cause
            previousTimestamps: [96, 100, 101],
            trailingWordStart: 1,
            currentTokens: [2, 3, 9],  // ▁' cause ▁every
            currentTimestamps: [100, 102, 110],
            currentPieces: [" '", "cause", " every"],
            previousPieces: [" just", " '", "cause"]
        )
        XCTAssertEqual(seam.droppedPrevious, 0)
        XCTAssertEqual(seam.droppedCurrent, 2, "exactly the re-emitted `'cause`; `every` stays")
    }

    /// After keeping a punctuated previous word (`said` `.`), the trailing
    /// punctuation cleanup must stop at a boundary-marked apostrophe that begins
    /// the next word (`▁'` `cause`): only the re-emitted `said` goes. A pause
    /// separates `said` from `'cause`, so the run-on rule (#1183) keeps `said.`.
    func testReconcileFinalWindowSeam_PunctuationCleanupStopsAtNextWordStart() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 7883],  // ▁he ▁said .
            previousTimestamps: [96, 100, 103],
            trailingWordStart: 1,
            currentTokens: [2, 30, 31, 32],  // ▁said ▁' cause ▁more
            currentTimestamps: [101, 108, 109, 116],
            currentPieces: [" said", " '", "cause", " more"],
            previousPieces: [" he", " said", "."]
        )
        XCTAssertEqual(seam.droppedPrevious, 0)
        XCTAssertEqual(seam.droppedCurrent, 1, "only the re-emitted `said`; `'cause more` is intact")
        // The generic head rule has the same protection: a word-starting apostrophe
        // before the previous word's onset is not a seam artifact.
        let head = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2],
            previousTimestamps: [96, 100],
            trailingWordStart: 1,
            currentTokens: [30, 31, 32],  // ▁' cause ▁more
            currentTimestamps: [99, 101, 112],
            currentPieces: [" '", "cause", " more"],
            previousPieces: [" just", " so"]
        )
        XCTAssertEqual(head.droppedCurrent, 0)
    }

    /// End-aligned final window, clip 03 at chunk 10 (#897): the cutoff's
    /// jitter margin lets the re-decode re-emit `new` (the word before the
    /// previous last word `code`) at its original frame, then `code` itself.
    /// `new` is consumed as a re-emitted earlier word, so `code` compares
    /// with `code` (same word, kept) instead of being retired for `new`.
    func testReconcileFinalWindowSeam_ReemittedEarlierWordThenSameLastWord() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3, 4, 5, 6],  // ▁the ▁net ▁ne w ▁c ode
            previousTimestamps: [136, 138, 143, 144, 146, 147],
            trailingWordStart: 4,
            currentTokens: [3, 4, 5, 6, 7, 8],  // ▁ne w ▁c ode ▁and ▁anal
            currentTimestamps: [143, 145, 148, 150, 155, 159],
            currentPieces: [" ne", "w", " c", "ode", " and", " anal"],
            previousPieces: [" the", " net", " ne", "w", " c", "ode"]
        )
        XCTAssertEqual(seam.droppedPrevious, 0)
        XCTAssertEqual(seam.droppedCurrent, 4, "`new` and the re-emitted `code` go; `and` stays")
        // A different overlapping last word after the re-emitted `new` still
        // replaces the previous one.
        let different = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3, 4, 5, 6],
            previousTimestamps: [136, 138, 143, 144, 146, 147],
            trailingWordStart: 4,
            currentTokens: [3, 4, 5, 11, 7],  // ▁ne w ▁c old ▁and
            currentTimestamps: [143, 145, 148, 150, 155],
            currentPieces: [" ne", "w", " c", "old", " and"],
            previousPieces: [" the", " net", " ne", "w", " c", "ode"]
        )
        XCTAssertEqual(different.droppedPrevious, 2)
        XCTAssertEqual(different.droppedCurrent, 2)
    }

    /// End-aligned final window, clip 02 at chunk 7 (#897): a continuation head
    /// (`yt hing` of `anything`), two re-emitted words (`else`, `we`), then the
    /// previous last word `should` re-emitted with its continuation piece one
    /// frame outside the jitter window. Before: `sho` was stripped as a jitter
    /// duplicate but `uld` survived (`we shoulduld complete`).
    func testReconcileFinalWindowSeam_ReemittedWordsConsumedWhole() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3, 4, 5, 6],  // hing ▁el se ▁we ▁sho uld
            previousTimestamps: [190, 191, 192, 194, 195, 196],
            trailingWordStart: 4,
            currentTokens: [9, 1, 2, 3, 4, 5, 6, 10],  // yt hing ▁el se ▁we ▁sho uld ▁compl
            currentTimestamps: [190, 192, 193, 194, 197, 200, 201, 204],
            currentPieces: ["yt", "hing", " el", "se", " we", " sho", "uld", " compl"],
            previousPieces: ["hing", " el", "se", " we", " sho", "uld"]
        )
        XCTAssertEqual(seam.droppedPrevious, 0)
        XCTAssertEqual(seam.droppedCurrent, 7, "head, `else`, `we` and the whole re-emitted `should` go")
    }

    /// End-aligned final window, clip 01 at chunk 6 and 10 (#897): the
    /// re-decode's timestamps drift a few frames past the edge-decoded previous
    /// copy (`out`@247 re-emitted at 253, outside the 5-frame jitter margin).
    /// Before: read as a later repetition → `help them out out.`
    func testReconcileFinalWindowSeam_DriftedSameLastWordIsConsumed() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3, 4, 5, 6],  // ▁them ▁to ▁hel p ▁them ▁out
            previousTimestamps: [240, 242, 243, 244, 245, 247],
            trailingWordStart: 5,
            currentTokens: [2, 3, 4, 5, 6, 7883],  // ▁to ▁hel p ▁them ▁out .
            currentTimestamps: [242, 245, 247, 249, 253, 260],
            currentPieces: [" to", " hel", "p", " them", " out", "."],
            previousPieces: [" them", " to", " hel", "p", " them", " out"]
        )
        XCTAssertEqual(seam.droppedPrevious, 0)
        XCTAssertEqual(seam.droppedCurrent, 5, "re-emitted words and the drifted `out` go; the period stays")
        // Beyond the duplicate tolerance it is a genuine repetition.
        let later = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2],
            previousTimestamps: [96, 100],
            trailingWordStart: 1,
            currentTokens: [2, 31],
            currentTimestamps: [112, 119],
            currentPieces: [" go", " again"],
            previousPieces: [" let's", " go"]
        )
        XCTAssertEqual(later.droppedCurrent, 0)
    }

    /// LibriSpeech 3729-6852-0008 at chunk 11 (#897): the re-decode starts with
    /// `ist` (continuation of `Christ`, an earlier word), re-emits `had been
    /// the`, then spells the last word `Saviour` where the previous window had
    /// `Savior.`. Before: the continuation head blocked the retire rule and the
    /// id-level scan stripped `S` alone → `Savior. aviour of all mankind`.
    func testReconcileFinalWindowSeam_HeadOfEarlierWordDoesNotProtectLastWord() {
        let previousPieces = ["ist", " had", " been", " the", " S", "avi", "or", "."]
        let previousTs = [261, 263, 265, 266, 267, 268, 270, 273]
        let different = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3, 4, 5, 6, 7, 7883],
            previousTimestamps: previousTs,
            trailingWordStart: 4,
            currentTokens: [1, 2, 3, 4, 5, 10, 11, 12, 13, 14],  // ist ▁had ▁been ▁the ▁S av io ur ▁of ▁all
            currentTimestamps: [263, 265, 268, 270, 272, 273, 275, 277, 278, 280],
            currentPieces: ["ist", " had", " been", " the", " S", "av", "io", "ur", " of", " all"],
            previousPieces: previousPieces
        )
        XCTAssertEqual(different.droppedPrevious, 4, "`Savior.` retires for the re-decoded `Saviour`")
        XCTAssertEqual(different.droppedCurrent, 4, "head and re-emitted `had been the` go; `Saviour` stays")
        // Same spelling, and the re-decode runs on into `of all`: the kept copy's
        // period was the window edge, so it retires for the whole re-emitted
        // word, never `S` alone.
        let same = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3, 4, 5, 6, 7, 7883],
            previousTimestamps: previousTs,
            trailingWordStart: 4,
            currentTokens: [1, 2, 3, 4, 5, 6, 7, 13, 14],
            currentTimestamps: [263, 265, 268, 270, 272, 273, 275, 278, 280],
            currentPieces: ["ist", " had", " been", " the", " S", "avi", "or", " of", " all"],
            previousPieces: previousPieces
        )
        XCTAssertEqual(same.droppedPrevious, 4)
        XCTAssertEqual(same.droppedCurrent, 4)
    }

    /// A window edge can close a sentence the audio has not finished: `como
    /// yo.`, then the re-decode reads `yo pienso.` (#1183). The kept copy's
    /// period contradicts the re-decode, so `yo.` retires for it. The earlier
    /// `yo` of `como yo quiero`, suppressed 10 frames back, is not evidence of
    /// a repetition; a suppressed copy on the previous word's own frame is.
    func testReconcileFinalWindowSeam_EdgePunctuationRetiresWhenRedecodeRunsOn() {
        let previousPieces = [" como", " yo", " qu", "ier", "o", " y", " como", " yo", "."]
        let runOn = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3, 4, 5, 6, 1, 2, 7883],
            previousTimestamps: [13, 16, 20, 20, 21, 23, 24, 26, 28],
            trailingWordStart: 7,
            // The re-decode ends inside the jitter margin of the previous last frame.
            currentTokens: [5, 6, 1, 2, 8, 9, 7883],
            currentTimestamps: [22, 24, 26, 28, 30, 31, 32],
            currentPieces: ["o", " y", " como", " yo", " pien", "so", "."],
            previousPieces: previousPieces,
            suppressedPieces: [" yo", " qu"],
            suppressedTimestamps: [16, 20]
        )
        XCTAssertEqual(runOn.droppedPrevious, 2, "`yo.` retires")
        XCTAssertEqual(runOn.droppedCurrent, 3, "the head and re-emitted `y como` go; `yo pienso.` stays")
        let repetition = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 7883],  // ▁let's ▁go .
            previousTimestamps: [96, 100, 100],
            trailingWordStart: 1,
            currentTokens: [2, 31],  // ▁go ▁again
            currentTimestamps: [106, 109],
            currentPieces: [" go", " again"],
            previousPieces: [" let's", " go", "."],
            suppressedPieces: [" go"],
            suppressedTimestamps: [94]
        )
        XCTAssertEqual(repetition.droppedPrevious, 0, "`go.` was re-emitted (suppressed); `go again` is new")
        XCTAssertEqual(repetition.droppedCurrent, 0)
    }

    /// The run-on rule counts a word that begins with a boundary-marked
    /// apostrophe (`▁'` `cause`) as the next word: `said.` + `said 'cause more`
    /// with no pause retires `said.`, as `yo.` + `yo pienso` does.
    func testReconcileFinalWindowSeam_EdgePunctuationRetiresBeforeAnApostropheLedWord() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 7883],  // ▁he ▁said .
            previousTimestamps: [96, 100, 103],
            trailingWordStart: 1,
            currentTokens: [2, 30, 31, 32],  // ▁said ▁' cause ▁more
            currentTimestamps: [101, 104, 105, 112],
            currentPieces: [" said", " '", "cause", " more"],
            previousPieces: [" he", " said", "."]
        )
        XCTAssertEqual(seam.droppedPrevious, 2, "`said.` retires")
        XCTAssertEqual(seam.droppedCurrent, 0, "`said 'cause more` stays")
    }

    /// A late sentence-final mark does not stretch the previous word (#1195): the
    /// pieces of `einverstanden` end at frame 53 but its `.` comes at 69, and the
    /// fresh re-decode skips the word and starts with the next speaker's `Ich` at
    /// 72. `Ich` begins after the word, so `einverstanden.` stays.
    func testReconcileFinalWindowSeam_LateSentenceMarkKeepsAWordTheReDecodeSkipped() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3, 4, 5, 6, 7, 8, 9],
            previousTimestamps: [36, 39, 40, 42, 44, 47, 49, 53, 69],
            trailingWordStart: 4,
            currentTokens: [20, 21, 22, 23],
            currentTimestamps: [72, 75, 79, 81],
            currentPieces: [" Ich", " bin", " Ma", "x"],
            previousPieces: [" Aus", "w", "ert", "ung", " ein", "ver", "st", "anden", "."],
            stableTokenFloor: 4
        )
        XCTAssertEqual(seam.droppedPrevious, 0, "`Ich` begins after `einverstanden`; the re-decode skipped that word")
        XCTAssertEqual(seam.droppedCurrent, 0)
    }

    /// Control for #1195: a re-decode that re-reads a cut word still retires it,
    /// with a mark behind it or not.
    func testReconcileFinalWindowSeam_ACutWordWithAMarkIsStillRetiredForItsReReading() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3],
            previousTimestamps: [3767, 3770, 3773],
            trailingWordStart: 1,
            currentTokens: [30, 31, 32],
            currentTimestamps: [3774, 3776, 3779],
            currentPieces: [" ein", "mal", " durch"],
            previousPieces: [" noch", " ein", "."],
            stableTokenFloor: 1
        )
        XCTAssertEqual(seam.droppedPrevious, 2, "`ein.` is a fragment of `einmal`, which replaces it")
        XCTAssertEqual(seam.droppedCurrent, 0)
    }

    /// Which word a suppressed copy re-reads is decided by the kept words, not
    /// by which re-emission lands nearer: a suppressed copy of the last word
    /// that drifted further than the visible repetition still protects it, and
    /// a suppressed copy of an earlier occurrence protects nothing. Frames are
    /// those of a later window (non-zero offset).
    func testReconcileFinalWindowSeam_SuppressedCopyIsMatchedToItsOwnOccurrence() {
        let drifted = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 7883],  // ▁let's ▁go .
            previousTimestamps: [296, 300, 300],
            trailingWordStart: 1,
            currentTokens: [2, 31],  // ▁go ▁again
            currentTimestamps: [306, 309],
            currentPieces: [" go", " again"],
            previousPieces: [" let's", " go", "."],
            suppressedPieces: [" go"],
            suppressedTimestamps: [293]
        )
        XCTAssertEqual(drifted.droppedPrevious, 0, "`go.` was re-read 7 frames early; `go again` is a second word")
        XCTAssertEqual(drifted.droppedCurrent, 0)
        let earlier = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3, 4, 2],  // ▁we ▁go ▁where ▁you ▁go
            previousTimestamps: [236, 239, 241, 244, 247],
            trailingWordStart: 4,
            currentTokens: [2, 31],  // ▁go ▁home
            currentTimestamps: [253, 262],
            currentPieces: [" go", " home"],
            previousPieces: [" we", " go", " where", " you", " go"],
            suppressedPieces: [" go", " where", " you"],
            suppressedTimestamps: [239, 241, 244]
        )
        XCTAssertEqual(earlier.droppedPrevious, 0)
        XCTAssertEqual(
            earlier.droppedCurrent, 1, "the suppressed `go` is the first one; the visible `go` is the drifted copy")
    }

    /// The run-on rule needs all of its evidence. `yo.` stays when the
    /// re-decode keeps its own punctuation behind the word, when a pause
    /// separates the word from the next one, and when the kept copy carries
    /// no punctuation to contradict.
    func testReconcileFinalWindowSeam_EdgePunctuationStaysWithoutRunOnEvidence() {
        func droppedPrevious(
            previousPieces: [String] = [" como", " yo", "."], currentPieces: [String], currentTimestamps: [Int]
        ) -> Int {
            AsrManager.reconcileFinalWindowSeam(
                previousTokens: Array([1, 2, 7883].prefix(previousPieces.count)),
                previousTimestamps: Array([24, 26, 28].prefix(previousPieces.count)),
                trailingWordStart: 1,
                currentTokens: Array([2, 7883, 8, 9].suffix(currentPieces.count)),
                currentTimestamps: currentTimestamps,
                currentPieces: currentPieces,
                previousPieces: previousPieces
            ).droppedPrevious
        }
        XCTAssertEqual(
            droppedPrevious(currentPieces: [" yo", ".", " pien", "so"], currentTimestamps: [28, 29, 31, 32]), 0,
            "the re-decode closes the sentence too")
        XCTAssertEqual(
            droppedPrevious(currentPieces: [" yo", " pien", "so"], currentTimestamps: [28, 34, 35]), 0,
            "a pause follows the word")
        XCTAssertEqual(
            droppedPrevious(
                previousPieces: [" como", " yo"], currentPieces: [" yo", " pien", "so"],
                currentTimestamps: [28, 30, 31]), 0,
            "no punctuation to retire")
        XCTAssertEqual(
            droppedPrevious(currentPieces: [" yo", " pien", "so"], currentTimestamps: [28, 30, 31]), 2,
            "the same input with a period and no pause retires")
    }

    /// A fast repetition inside the duplicate tolerance (`go` at 100, `go
    /// again` at 106) is kept when the decoder already re-emitted the previous
    /// `go` before the cutoff (suppressed at 94): the visible `go` is a second
    /// word. Without that evidence the visible `go` is the re-emitted copy.
    func testReconcileFinalWindowSeam_FastRepetitionKeptWhenPreviousCopyWasSuppressed() {
        let kept = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2],  // ▁let's ▁go
            previousTimestamps: [96, 100],
            trailingWordStart: 1,
            currentTokens: [2, 31],  // ▁go ▁again
            currentTimestamps: [106, 115],
            currentPieces: [" go", " again"],
            previousPieces: [" let's", " go"],
            suppressedPieces: [" go"],
            suppressedTimestamps: [94]
        )
        XCTAssertEqual(kept.droppedPrevious, 0)
        XCTAssertEqual(kept.droppedCurrent, 0, "the previous `go` was re-emitted (suppressed); this one is new")
        let consumed = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2],
            previousTimestamps: [96, 100],
            trailingWordStart: 1,
            currentTokens: [2, 31],
            currentTimestamps: [106, 115],
            currentPieces: [" go", " again"],
            previousPieces: [" let's", " go"]
        )
        XCTAssertEqual(consumed.droppedCurrent, 1, "no suppressed copy: the visible `go` is the drifted re-emission")
    }

    /// Token ids are not punctuation evidence: id 7948 is `ó` in the v3
    /// vocabulary although it sits in `ASRConstants.punctuationTokens`. A word
    /// starting with it must not be dropped as a seam artifact.
    func testReconcileFinalWindowSeam_ClassifiesPunctuationByPieceNotId() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2],
            previousTimestamps: [96, 100],
            trailingWordStart: 1,
            currentTokens: [7948, 9],
            currentTimestamps: [107, 112],  // starts after the previous word's span: a new word
            currentPieces: [" ó", " si"],
            previousPieces: [" digo", " que"]
        )
        XCTAssertEqual(seam.droppedPrevious, 0)
        XCTAssertEqual(seam.droppedCurrent, 0, "`ó` is a word, not punctuation, regardless of its id")
    }

    /// A genuine later repetition of the same word (`go` … `go again`) must not
    /// be consumed: the same-word rule applies only when the re-emission starts
    /// within the previous word's span.
    func testReconcileFinalWindowSeam_LaterRepetitionOfSameWordIsKept() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2],  // ▁let's ▁go
            previousTimestamps: [96, 100],
            trailingWordStart: 1,
            currentTokens: [30, 2, 31],  // o ▁go ▁again
            currentTimestamps: [103, 115, 119],
            currentPieces: ["o", " go", " again"],
            previousPieces: [" let's", " go"]
        )
        XCTAssertEqual(seam.droppedPrevious, 0)
        XCTAssertEqual(seam.droppedCurrent, 1, "only the continuation head; the later `go` is a new word")
    }

    /// Adversarial for the prefix rule: a continuation head followed by a new
    /// word that merely extends the previous text (`an` … `another`). The new
    /// word starts after the previous word's span, so it is kept as a new word
    /// and the previous `an` survives.
    func testReconcileFinalWindowSeam_LaterExtendingWordDoesNotRetire() {
        let seam = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2],
            previousTimestamps: [96, 100],
            trailingWordStart: 1,
            currentTokens: [30, 31, 32],
            currentTimestamps: [103, 112, 116],
            currentPieces: ["x", " another", " thing"],
            previousPieces: [" is", " an"]
        )
        XCTAssertEqual(seam.droppedPrevious, 0, "`another` at 112 starts after `an`'s span; not a replacement")
        XCTAssertEqual(seam.droppedCurrent, 1, "the continuation head still goes")
    }

    func testReconcileFinalWindowSeam_EmptyEarlyMisalignedAndDegenerateInputsKeepPrevious() {
        let empty = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3, 4], previousTimestamps: [250, 254, 258, 261], trailingWordStart: 2,
            currentTokens: [], currentTimestamps: [], currentPieces: [], previousPieces: [" a", " b", " c", " d"])
        XCTAssertEqual(empty.droppedPrevious, 0)
        XCTAssertEqual(empty.droppedCurrent, 0)
        // Only a punctuation before the previous word's onset: nothing re-emitted.
        let earlyOnly = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3, 4], previousTimestamps: [250, 254, 258, 261], trailingWordStart: 2,
            currentTokens: [7883], currentTimestamps: [240], currentPieces: ["."],
            previousPieces: [" a", " b", " out", "."])
        XCTAssertEqual(earlyOnly.droppedPrevious, 0)
        XCTAssertEqual(earlyOnly.droppedCurrent, 1, "punctuation before the previous word's onset is a seam artifact")
        // Missing or misaligned piece arrays: a no-op, never a mass drop.
        let noPieces = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3], previousTimestamps: [100, 104, 108], trailingWordStart: 2,
            currentTokens: [9, 10], currentTimestamps: [110, 114])
        XCTAssertEqual(noPieces.droppedPrevious, 0)
        XCTAssertEqual(noPieces.droppedCurrent, 0)
        let misaligned = AsrManager.reconcileFinalWindowSeam(
            previousTokens: [1, 2, 3], previousTimestamps: [100, 104, 108], trailingWordStart: 2,
            currentTokens: [9, 10], currentTimestamps: [110, 114], currentPieces: [" only"],
            previousPieces: [" a", " b", " c"])
        XCTAssertEqual(misaligned.droppedCurrent, 0)
        XCTAssertEqual(
            AsrManager.reconcileFinalWindowSeam(
                previousTokens: [1], previousTimestamps: [5], trailingWordStart: 0,
                currentTokens: [2], currentTimestamps: [6], currentPieces: [" x"], previousPieces: [" y"]
            ).droppedPrevious, 0)
    }
}
