import Foundation
import XCTest

@testable import FluidAudio

/// The Swift port of `CohereAsrV2Processor.align_word_timestamps` against
/// values recorded from the upstream processor, tokenizer and torchaudio.
final class CohereWordAlignerTests: XCTestCase {

    // MARK: - Helpers

    /// Minimal synthetic BPE tokenizer for deterministic alignment tests.
    private func makeTestTokenizer() -> CohereAlignmentTokenizer {
        let vocab: [String: Int] = [
            "<unk>": 0,
            "▁hello": 1,
            "▁world": 2,
            "▁test": 3,
            "▁3": 4,
            ".": 5,
            "14": 6,
            "▁ss": 7,
            "a": 8,
            "b": 9,
            "c": 10,
            "▁a": 11,
            "▁b": 12,
            "<0xE2>": 13,
            "<0x98>": 14,
            "<0x83>": 15,
            "▁": 16,  // blankId
        ]
        let merges: [(String, String)] = [
            ("▁", "h"),
            ("▁h", "e"),
            ("▁he", "l"),
            ("▁hel", "l"),
            ("▁hell", "o"),
            ("▁", "w"),
            ("▁w", "o"),
            ("▁wo", "r"),
            ("▁wor", "l"),
            ("▁worl", "d"),
            ("▁", "t"),
            ("▁t", "e"),
            ("▁te", "s"),
            ("▁tes", "t"),
            ("▁", "3"),
            ("1", "4"),
            ("▁", "s"),
            ("▁s", "s"),
            ("▁", "a"),
            ("▁", "b"),
        ]
        return CohereAlignmentTokenizer(vocab: vocab, merges: merges)
    }

    /// The entries of the real `alignment_tokenizer.json` that encode the
    /// words below (111 tokens, 142 merges in rank order), extracted with
    /// the upstream tokenizer; `blankId` is the real 14,964.
    private func loadSubsetTokenizer() throws -> CohereAlignmentTokenizer {
        guard
            let url = Bundle.module.url(forResource: "cohere_alignment_tokenizer_subset", withExtension: "json")
        else {
            throw XCTSkip("cohere_alignment_tokenizer_subset.json missing from the test bundle")
        }
        return try CohereAlignmentTokenizer.load(from: url)
    }

    /// Row-major `[frames, vocabSize]` logits where each frame's label gets `highLogit`.
    private func makeLogits(
        frameTargets: [Int],
        vocabSize: Int,
        highLogit: Float = 10.0,
        lowLogit: Float = -5.0
    ) -> [Float] {
        var logits = [Float](repeating: lowLogit, count: frameTargets.count * vocabSize)
        for (t, label) in frameTargets.enumerated() {
            logits[t * vocabSize + label] = highLogit
        }
        return logits
    }

    // MARK: - Tokenizer normalization & BPE

    func testNormalizeWordMatchesUpstreamRules() {
        XCTAssertEqual(CohereAlignmentTokenizer.normalizeWord("Hello,"), "hello")
        XCTAssertEqual(CohereAlignmentTokenizer.normalizeWord("Straße"), "strasse")
        XCTAssertEqual(CohereAlignmentTokenizer.normalizeWord("3.14."), "3.14")
        XCTAssertEqual(CohereAlignmentTokenizer.normalizeWord("3\u{066B}14"), "3.14")
        XCTAssertEqual(CohereAlignmentTokenizer.normalizeWord("..."), "")
        XCTAssertEqual(CohereAlignmentTokenizer.normalizeWord("—?!"), "")
        // NFKC compatibility decomposition (fullwidth letters, ligatures)
        XCTAssertEqual(CohereAlignmentTokenizer.normalizeWord("ＡＢＣ"), "abc")
        XCTAssertEqual(CohereAlignmentTokenizer.normalizeWord("ﬁnance"), "finance")
    }

    func testCasefoldMatchesPythonWhereLowercasingDoesNot() {
        // Greek final sigma, capital sharp s, lunate sigma, iota subscript: `casefold()` maps
        // these where `lower()` keeps them; the alignment vocabulary only knows the folded forms.
        XCTAssertEqual(CohereAlignmentTokenizer.casefold("της"), "τησ")
        XCTAssertEqual(CohereAlignmentTokenizer.casefold("ΟΔΥΣΣΕΥΣ"), "οδυσσευσ")
        XCTAssertEqual(CohereAlignmentTokenizer.casefold("STRAẞE"), "strasse")
        // U+03F2 lunate sigma reaches the fold through NFKC (-> ς) first.
        XCTAssertEqual(CohereAlignmentTokenizer.normalizeWord("ϲ"), "σ")
        XCTAssertEqual(CohereAlignmentTokenizer.casefold("\u{1FB3}"), "\u{03B1}\u{03B9}")
        // Plain text is only lowercased.
        XCTAssertEqual(CohereAlignmentTokenizer.casefold("Hello World"), "hello world")
    }

    func testTokenizerLoadsPairArrayAndLegacyStringMerges() throws {
        let pairJSON = """
            {
              "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "vocab": {"<unk>": 0, "▁a": 1, "b": 2, "▁ab": 3, "▁": 4},
                "merges": [["▁", "a"], ["▁a", "b"]]
              }
            }
            """
        let tokPairs = try CohereAlignmentTokenizer.load(from: Data(pairJSON.utf8))
        XCTAssertEqual(tokPairs.blankId, 4)
        XCTAssertEqual(tokPairs.encodeWord("ab"), [3])

        let stringJSON = """
            {
              "model": {
                "type": "BPE",
                "vocab": {"<unk>": 0, "▁a": 1, "b": 2, "▁ab": 3, "▁": 4},
                "merges": ["▁ a", "▁a b"]
              }
            }
            """
        let tokStrings = try CohereAlignmentTokenizer.load(from: Data(stringJSON.utf8))
        XCTAssertEqual(tokStrings.encodeWord("ab"), [3])
    }

    func testTokenizerByteFallbackAndPunctuationSkip() {
        let tok = makeTestTokenizer()
        XCTAssertEqual(tok.encodeWord("..."), [])
        XCTAssertEqual(tok.encodeWord("3.14"), [4, 5, 6])
        XCTAssertEqual(tok.encodeWord("ß"), [7])
        let fallbackTok = CohereAlignmentTokenizer(
            vocab: ["<unk>": 0, "<0xC3>": 1, "<0xA9>": 2, "▁": 3],
            merges: []
        )
        // "é" (U+00E9) in UTF-8 is 0xC3 0xA9; the leading ▁ is the blank and is dropped.
        XCTAssertEqual(fallbackTok.encodeWord("é"), [1, 2])
    }

    /// Label ids recorded from `CohereAsrV2Processor._map_to_ctc_labels` (transformers 5.27.0).
    func testEncodeWordReproducesUpstreamLabels() throws {
        let tok = try loadSubsetTokenizer()
        XCTAssertEqual(tok.blankId, 14964)
        let expected: [(String, [Int])] = [
            ("Congress", [8461, 369]),
            ("Hello,", [278, 1826]),
            ("world!", [1361]),
            ("hello-world", [278, 7163, 282, 395]),
            ("3.14", [6263, 4091, 4950]),
            ("12\u{066B}5", [2442, 4539, 4511]),  // Arabic decimal separator between digits
            ("naïve", [690, 13177, 322]),
            ("ﬁnance", [7288]),  // NFKC expands the ligature
            ("Die", [479]),
            ("Stadt", [350, 9657]),
            ("Patrol", [3240, 5726]),
            // casefold, not lowercase: final sigma and ẞ
            ("της", [590, 12505]),
            ("Ως", [5501, 12505]),
            ("ΟΔΥΣΣΕΥΣ", [817, 12526, 7944, 2103, 7944]),
            ("STRAẞE", [916, 5020]),
            ("Straße", [916, 5020]),
            // combining marks are their own scalars, never fused with the base letter
            ("ساخنًا", [2800, 12511, 12689, 12534, 14135, 12511]),
            ("مُحَمَّد", [892, 13130, 12616, 12790, 12533, 12790, 13317, 12588]),
            // İ casefolds to i + U+0307, which byte-falls back as upstream
            ("İstanbul", [309, 205, 136, 347, 272, 12490, 375]),
            // Japanese pieces (no-space units)
            ("ロ", [12899]),
            ("さい", [6714]),
            ("です", [972]),
            ("B", [281]),
            ("数", [13203]),
        ]
        for (word, labels) in expected {
            XCTAssertEqual(tok.encodeWord(word), labels, word)
        }
        XCTAssertEqual(tok.encodeWord("、"), [])
        XCTAssertEqual(tok.encodeWord("\u{FFFD}"), [])
    }

    // MARK: - CTC Viterbi forced alignment & token merging

    func testForcedAlignStandardAndRepeatedTargets() throws {
        let vocabSize = 5
        let blank = 4
        let rawLogits = makeLogits(frameTargets: [blank, 1, 1, blank, 1, 2, blank], vocabSize: vocabSize)
        let logProbs = CohereWordAligner.logSoftmaxRows(rawLogits, frames: 7, vocabSize: vocabSize)

        let aligned = try XCTUnwrap(
            CohereWordAligner.forcedAlign(
                logProbs: logProbs, frames: 7, vocabSize: vocabSize, targets: [1, 1, 2], blankId: blank))
        XCTAssertEqual(aligned.labels, [blank, 1, 1, blank, 1, 2, blank])
        // torchaudio returns the chosen label's log-probability per frame: ~0 on a confident path.
        XCTAssertEqual(aligned.scores.count, 7)
        XCTAssertEqual(aligned.scores.map { abs($0) }.max()!, 0, accuracy: 1e-4)

        let spans = CohereWordAligner.mergeTokens(frameLabels: aligned.labels, blankId: blank)
        XCTAssertEqual(
            spans,
            [
                CohereWordAligner.LabelSpan(label: 1, start: 1, end: 3),
                CohereWordAligner.LabelSpan(label: 1, start: 4, end: 5),
                CohereWordAligner.LabelSpan(label: 2, start: 5, end: 6),
            ]
        )
    }

    /// Paths recorded from `torchaudio.functional.forced_align` 2.11.1 on exact ties.
    func testForcedAlignTieBreakingMatchesTorchaudio() throws {
        let half = log(Float(0.5))
        // x1 == x2 > x0 at step 2: torchaudio stays rather than skips, so label 1 covers steps 1-2.
        var lp = [Float](repeating: -20, count: 9)
        lp[0 * 3 + 0] = half
        lp[0 * 3 + 2] = half
        lp[1 * 3 + 0] = half
        lp[1 * 3 + 2] = half
        lp[2 * 3 + 1] = -0.01
        let tie = try XCTUnwrap(
            CohereWordAligner.forcedAlign(logProbs: lp, frames: 3, vocabSize: 3, targets: [0, 1], blankId: 2))
        XCTAssertEqual(tie.labels, [0, 1, 1])
        XCTAssertEqual(tie.scores[1], -20, accuracy: 1e-6)
        XCTAssertEqual(tie.scores[2], -0.01, accuracy: 1e-6)

        // Final blank and last label tie: torchaudio ends on the label.
        let quarter = log(Float(0.25))
        let flat = [Float](repeating: quarter, count: 5 * 4)
        let flatA = try XCTUnwrap(
            CohereWordAligner.forcedAlign(logProbs: flat, frames: 5, vocabSize: 4, targets: [1, 2], blankId: 3))
        XCTAssertEqual(flatA.labels, [1, 2, 2, 2, 2])
        let flatB = try XCTUnwrap(
            CohereWordAligner.forcedAlign(logProbs: flat, frames: 5, vocabSize: 4, targets: [1, 1], blankId: 3))
        XCTAssertEqual(flatB.labels, [1, 3, 1, 1, 1])
    }

    func testForcedAlignRowDivisorReadsEachRowTwice() throws {
        let vocabSize = 4
        let blank = 3
        // Two rows: label 1 then label 2; four alignment steps read rows 0, 0, 1, 1.
        let logProbs = CohereWordAligner.logSoftmaxRows(
            makeLogits(frameTargets: [1, 2], vocabSize: vocabSize), frames: 2, vocabSize: vocabSize)
        let aligned = try XCTUnwrap(
            CohereWordAligner.forcedAlign(
                logProbs: logProbs, frames: 4, vocabSize: vocabSize, targets: [1, 2], blankId: blank, rowDivisor: 2))
        XCTAssertEqual(aligned.labels, [1, 1, 2, 2])
    }

    func testForcedAlignRejectsWhatTorchaudioRaisesOn() {
        let logProbs = [Float](repeating: log(Float(0.25)), count: 3 * 4)
        // Too few frames for the labels plus their repeat.
        XCTAssertNil(
            CohereWordAligner.forcedAlign(logProbs: logProbs, frames: 2, vocabSize: 4, targets: [1, 1], blankId: 3))
        // Blank or a target outside the classes.
        XCTAssertNil(
            CohereWordAligner.forcedAlign(logProbs: logProbs, frames: 3, vocabSize: 4, targets: [1], blankId: 4))
        XCTAssertNil(
            CohereWordAligner.forcedAlign(logProbs: logProbs, frames: 3, vocabSize: 4, targets: [4], blankId: 3))
        XCTAssertNil(
            CohereWordAligner.forcedAlign(logProbs: logProbs, frames: 3, vocabSize: 4, targets: [3], blankId: 3))
    }

    func testLogSoftmaxPreservesSharedInputAndDropsPadding() {
        let logits: [Float] = [1000, 999, 998, -1000, -1000, -1000, 7, 8, 9]
        let normalized = CohereWordAligner.logSoftmaxRows(logits, frames: 2, vocabSize: 3)
        XCTAssertEqual(logits, [1000, 999, 998, -1000, -1000, -1000, 7, 8, 9])
        XCTAssertEqual(normalized.count, 6)
        XCTAssertEqual(normalized[0] - normalized[2], 2, accuracy: 1e-6)
        XCTAssertEqual(normalized[3], -log(Float(3)), accuracy: 1e-6)
        XCTAssertEqual(normalized[3], normalized[5])
        XCTAssertTrue(CohereWordAligner.logSoftmaxRows(logits, frames: 0, vocabSize: 3).isEmpty)
    }

    func testLogSoftmaxRowsNormalisesEachRow() {
        let logits: [Float] = [1, 2, 3, 0, 0, 0]
        let out = CohereWordAligner.logSoftmaxRows(logits, frames: 2, vocabSize: 3)
        for row in 0..<2 {
            let sum = (0..<3).map { exp(out[row * 3 + $0]) }.reduce(0, +)
            XCTAssertEqual(sum, 1, accuracy: 1e-5)
        }
        XCTAssertEqual(out[3], log(Float(1.0 / 3.0)), accuracy: 1e-6)
        XCTAssertEqual(out[2] - out[0], 2, accuracy: 1e-5)
    }

    func testAlignWindowSplitsFramesInTwoForFastSpeech() {
        let tok = makeTestTokenizer()
        let vocabSize = 17
        // "a a" -> labels [11, 11], repeats = 1 -> needs 3 frames.
        // With validMelFrames = 16 -> numFrames = 2 (< 3), so split = 2 gives 4 half-frames (step = 4).
        let logits = makeLogits(frameTargets: [11, 11], vocabSize: vocabSize)

        let result = CohereWordAligner.alignWindow(
            text: "a a",
            wordTimestampLogits: logits,
            vocabSize: vocabSize,
            validMelFrames: 16,
            wordBoundaryLogits: nil,
            tokenizer: tok,
            language: .english
        )

        XCTAssertNil(result.alignmentError)
        XCTAssertEqual(result.wordTimings.map(\.word), ["a", "a"])
        XCTAssertEqual(result.timedUnitIndices, [0, 1])
        XCTAssertLessThanOrEqual(result.wordTimings[0].endTime, result.wordTimings[1].startTime)
        XCTAssertLessThanOrEqual(result.wordTimings[1].endTime, 0.16)
    }

    func testAlignWindowReportsUnalignedWhenTooFewFrames() {
        let tok = makeTestTokenizer()
        let vocabSize = 17
        // 3 repeated labels need 5 frames; 1 encoder frame * 2 = 2 < 5.
        let logits = makeLogits(frameTargets: [11], vocabSize: vocabSize)

        let result = CohereWordAligner.alignWindow(
            text: "a a a",
            wordTimestampLogits: logits,
            vocabSize: vocabSize,
            validMelFrames: 8,
            tokenizer: tok,
            language: .english
        )

        XCTAssertTrue(result.wordTimings.isEmpty)
        XCTAssertEqual(result.unalignedWords.count, 3)
        XCTAssertEqual(result.unalignedWords.map(\.index), [0, 1, 2])
        XCTAssertEqual(
            result.alignmentError,
            "1 frames are too few for 3 CTC labels with 2 adjacent repeats, even with each frame split in two.")
    }

    // MARK: - 10 ms word-boundary refinement DP

    func testPlaceWordBoundariesSnapsToPeaks() {
        var startScores = [Double](repeating: -5.0, count: 60)
        var endScores = [Double](repeating: -5.0, count: 60)
        startScores[5] = -0.1
        endScores[19] = -0.1
        startScores[22] = -0.1
        endScores[37] = -0.1
        startScores[40] = -0.1
        endScores[55] = -0.1

        let placed = CohereWordAligner.placeWordBoundaries(
            startScores: startScores,
            endScores: endScores,
            anchors: [(8, 16), (24, 32), (40, 56)],
            window: 10,
            penalty: 0.05,
            minDuration: 6
        )

        XCTAssertEqual(placed?.count, 3)
        XCTAssertEqual(placed?[0].0, 5)
        XCTAssertEqual(placed?[0].1, 19)
        XCTAssertEqual(placed?[1].0, 22)
        XCTAssertEqual(placed?[1].1, 37)
        XCTAssertEqual(placed?[2].0, 40)
        XCTAssertEqual(placed?[2].1, 55)
    }

    func testPlaceWordBoundariesTieBreakingMatchesUpstream() {
        // Flat scores and zero penalty: upstream's running-max tie-breaking chooses the latest
        // valid position for earlier boundaries and the earliest argmax for the final boundary.
        let zeros = [Double](repeating: 0.0, count: 30)
        let placed = CohereWordAligner.placeWordBoundaries(
            startScores: zeros,
            endScores: zeros,
            anchors: [(4, 12), (16, 24)],
            window: 4,
            penalty: 0.0,
            minDuration: 6
        )

        XCTAssertEqual(placed?.count, 2)
        XCTAssertEqual(placed?[0].0, 8)
        XCTAssertEqual(placed?[0].1, 14)
        XCTAssertEqual(placed?[1].0, 14)
        XCTAssertEqual(placed?[1].1, 20)
    }

    func testPlaceWordBoundariesReturnsNilWhenInfeasible() {
        let zeros = [Double](repeating: 0.0, count: 10)
        // Two words each requiring minDuration=6 cannot fit in 10 positions.
        let placed = CohereWordAligner.placeWordBoundaries(
            startScores: zeros,
            endScores: zeros,
            anchors: [(0, 4), (5, 9)],
            window: 2,
            penalty: 0.05,
            minDuration: 6
        )
        XCTAssertNil(placed)
    }

    // MARK: - End-to-end window alignment & boundary refinement

    func testAlignWindowRefinesTo10msAndAppliesOffset() {
        let tok = makeTestTokenizer()
        let vocabSize = 17
        let blank = tok.blankId
        // 8 encoder frames = 64 mel frames (0.64 s).
        // "hello" (id 1) on encoder frames [1, 2] -> CTC anchor [8, 24]
        // "world" (id 2) on encoder frames [4, 5] -> CTC anchor [32, 48]
        let ctcLogits = makeLogits(
            frameTargets: [blank, 1, 1, blank, 2, 2, blank, blank],
            vocabSize: vocabSize
        )

        // Word-boundary head peaks at 10 ms frames: [10, 21] and [34, 46].
        let validMelFrames = 64
        var boundaryLogits = [Float](repeating: -6.0, count: validMelFrames * 2)
        boundaryLogits[10 * 2 + 0] = 6.0
        boundaryLogits[21 * 2 + 1] = 6.0
        boundaryLogits[34 * 2 + 0] = 6.0
        boundaryLogits[46 * 2 + 1] = 6.0

        let result = CohereWordAligner.alignWindow(
            text: "Hello, — world!",
            wordTimestampLogits: ctcLogits,
            vocabSize: vocabSize,
            validMelFrames: validMelFrames,
            wordBoundaryLogits: boundaryLogits,
            tokenizer: tok,
            language: .english,
            timeOffsetSeconds: 30.0
        )

        XCTAssertNil(result.alignmentError)
        XCTAssertEqual(result.wordTimings.count, 2)
        XCTAssertEqual(result.wordTimings[0].word, "Hello,")
        XCTAssertEqual(result.wordTimings[0].startTime, 30.10, accuracy: 1e-6)
        XCTAssertEqual(result.wordTimings[0].endTime, 30.21, accuracy: 1e-6)
        XCTAssertEqual(result.wordTimings[1].word, "world!")
        XCTAssertEqual(result.wordTimings[1].startTime, 30.34, accuracy: 1e-6)
        XCTAssertEqual(result.wordTimings[1].endTime, 30.46, accuracy: 1e-6)
        // The dash has no labels: it is unit 1 of the split text, so the timed units are 0 and 2.
        XCTAssertEqual(result.timedUnitIndices, [0, 2])

        // TokenTiming carries the word-start marker, so buildWordTimings gives the words back.
        XCTAssertEqual(result.tokenTimings.map(\.token), ["▁Hello,", "▁world!"])
        XCTAssertEqual(result.tokenTimings.map(\.tokenId), [-1, -1])
        XCTAssertEqual(buildWordTimings(from: result.tokenTimings).map(\.word), ["Hello,", "world!"])
        for timing in result.tokenTimings {
            XCTAssertGreaterThan(timing.confidence, 0.99)
            XCTAssertLessThanOrEqual(timing.confidence, 1)
        }
    }

    /// Aligns `text` on logits that favor `frames[t]` in frame `t`, more so for the frames in `strong`.
    private func times(
        _ text: String, frames: [Int], strong: [Int: Int] = [:], silent: [Bool],
        melFrames: Int? = nil, boundaries: [Float]? = nil, tokenizer: CohereAlignmentTokenizer? = nil
    ) -> CohereWordAligner.AlignmentResult {
        let vocabSize = 17
        var logits = makeLogits(frameTargets: frames, vocabSize: vocabSize)
        for (frame, label) in strong { logits[frame * vocabSize + label] = 40 }
        return CohereWordAligner.alignOwnedWindow(
            text: text, wordTimestampLogits: logits, vocabSize: vocabSize,
            validMelFrames: melFrames ?? frames.count * 8, wordBoundaryLogits: boundaries,
            tokenizer: tokenizer ?? makeTestTokenizer(), silentFrames: silent)
    }

    func testWordIsNotTimedInSilence() {
        // The head scores "world" higher in frame 1, which is silent, than in frame 6, where it is spoken.
        let frames = [1, 2, 16, 16, 16, 16, 2, 16]
        let unmasked = times("hello world", frames: frames, strong: [1: 2], silent: [])
        XCTAssertEqual(unmasked.wordTimings.map(\.startTime), [0, 0.08])
        let masked = times(
            "hello world", frames: frames, strong: [1: 2], silent: [false, true, true, true, true, true, false, false])
        XCTAssertEqual(masked.wordTimings.map(\.startTime), [0, 0.48])
        XCTAssertEqual(masked.wordTimings.map(\.endTime), [0.08, 0.56])
    }

    /// Speech below the silence level can still be transcribed, since the mel is normalized.
    func testNoMaskWhenEveryFrameIsSilent() {
        let frames = [16, 16, 1, 16, 16, 2, 16, 16]
        let result = times("hello world", frames: frames, silent: [Bool](repeating: true, count: 8))
        XCTAssertEqual(result.wordTimings.map(\.startTime), [0.16, 0.4])
        XCTAssertEqual(result.tokenTimings.map { $0.confidence > 0.9 }, [true, true])
    }

    func testNoMaskWhenAudibleFramesAreTooFew() {
        // "a a" needs a frame per label and a blank between them: three steps. One audible frame, split in two, has two.
        let frames = [16, 11, 16, 16, 11, 16]
        let result = times("a a", frames: frames, silent: [true, false, true, true, true, true])
        XCTAssertEqual(result.wordTimings.map(\.startTime), [0.08, 0.32])
    }

    func testAudibleFramesAreSplitWhenTheWordsNeedIt() {
        // Three labels in two audible frames: the mask holds at half frames, 40 ms each.
        let result = times(
            "hello world test", frames: [16, 1, 2, 16, 16, 3], strong: [5: 3],
            silent: [true, false, false, true, true, true])
        XCTAssertEqual(result.wordTimings.map(\.word), ["hello", "world", "test"])
        XCTAssertEqual(result.wordTimings.map(\.startTime), [0.08, 0.16, 0.2])
        XCTAssertEqual(result.wordTimings.map(\.endTime), [0.16, 0.2, 0.24])
    }

    /// Split frames can place a word past the end of the audio when the last frame is partial.
    func testNoWordStartsAfterItEnds() {
        let noMask = times("a a", frames: [11, 16], silent: [], melFrames: 9)
        XCTAssertEqual(noMask.wordTimings.map(\.startTime), [0, 0.09])
        XCTAssertEqual(noMask.wordTimings.map(\.endTime), [0.08, 0.09])

        let twoWords = times("hello world", frames: [1, 2], silent: [true, false], melFrames: 9)
        XCTAssertEqual(twoWords.wordTimings.map(\.startTime), [0.08, 0.09])
        XCTAssertEqual(twoWords.wordTimings.map(\.endTime), [0.09, 0.09])

        let threeWords = times(
            "hello world test", frames: [16, 16, 1, 2], strong: [3: 2], silent: [true, true, false, false],
            melFrames: 26)
        XCTAssertEqual(threeWords.wordTimings.map(\.startTime), [0.16, 0.24, 0.26])
        XCTAssertEqual(threeWords.wordTimings.map(\.endTime), [0.24, 0.26, 0.26])
        XCTAssertEqual(threeWords.tokenTimings.map(\.startTime), [0.16, 0.24, 0.26])
    }

    func testBoundaryRefinementStartsFromTheMaskedTimes() {
        // The boundary head likes "world" equally well at its silent place (0.10 s) and where it is spoken (0.50 s).
        var boundaries = [Float](repeating: -6, count: 64 * 2)
        for (start, end) in [(0, 7), (10, 17), (50, 57)] {
            boundaries[start * 2] = 6
            boundaries[end * 2 + 1] = 6
        }
        let frames = [1, 2, 16, 16, 16, 16, 2, 16]
        let silent = [false, true, true, true, true, true, false, false]
        let unmasked = times("hello world", frames: frames, strong: [1: 2], silent: [], boundaries: boundaries)
        XCTAssertEqual(unmasked.wordTimings.map(\.startTime), [0, 0.1])
        let masked = times("hello world", frames: frames, strong: [1: 2], silent: silent, boundaries: boundaries)
        XCTAssertNil(masked.alignmentError)
        XCTAssertEqual(masked.wordTimings.map(\.startTime), [0, 0.5])
        XCTAssertEqual(masked.wordTimings.map(\.endTime), [0.07, 0.57])
    }

    func testMaskShorterOrLongerThanTheWindow() {
        let frames = [1, 2, 16, 16, 16, 16, 2, 16]
        let short = times("hello world", frames: frames, strong: [1: 2], silent: [false, true])
        XCTAssertEqual(short.wordTimings.map(\.startTime), [0, 0.48])
        // Entries past the last frame neither count nor mask.
        let long = times(
            "hello world", frames: frames, strong: [1: 2],
            silent: [false, true] + [Bool](repeating: false, count: 6)
                + [Bool](repeating: true, count: 8))
        XCTAssertEqual(long.wordTimings.map(\.startTime), [0, 0.48])
    }

    func testNegativeBlankIdIsAnErrorNotATrap() {
        let tok = CohereAlignmentTokenizer(vocab: ["<unk>": 0, "\u{2581}": -1, "a": 8], merges: [])
        let result = times("a", frames: [16, 8, 8], silent: [true, false, false], tokenizer: tok)
        XCTAssertTrue(result.wordTimings.isEmpty)
        XCTAssertEqual(result.alignmentError, "Blank id -1 is outside the 17 CTC classes.")
    }

    func testSilentFramesStayBelowMinus80dBFS() {
        // One sample decides each 1,280-sample frame; the last frame is partial, the one after it past the audio.
        var audio = [Float](repeating: 0, count: 1_280 * 3 + 100)
        audio[1_279] = -0.99e-4
        audio[1_280] = 1.01e-4
        audio[3_839] = -1.01e-4
        XCTAssertEqual(CoherePipeline.silentFrames(audio, count: 5, hopLength: 160), [true, false, false, true, false])
    }

    func testSilentFramesFollowTheHopOfTheMel() {
        // Sound only in samples 640 to 1,279: frame 1 at a hop of 80, frame 0 at 160.
        var audio = [Float](repeating: 0, count: 2_560)
        for i in 640..<1_280 { audio[i] = 0.1 }
        XCTAssertEqual(CoherePipeline.silentFrames(audio, count: 4, hopLength: 80), [true, false, true, true])
        XCTAssertEqual(CoherePipeline.silentFrames(audio, count: 2, hopLength: 160), [false, true])
    }

    func testAlignWindowTimesGivenUnitsAndKeepsTheirIndices() {
        let tok = makeTestTokenizer()
        let vocabSize = 17
        let blank = tok.blankId
        let ctcLogits = makeLogits(frameTargets: [blank, 1, blank, 2], vocabSize: vocabSize)
        // Units as the pipeline derives them from decoder pieces; "" and "." carry no labels.
        let result = CohereWordAligner.alignWindow(
            text: "hello. world",
            units: ["", "hello", ".", "world"],
            wordTimestampLogits: ctcLogits,
            vocabSize: vocabSize,
            validMelFrames: 32,
            tokenizer: tok,
            language: .english
        )
        XCTAssertNil(result.alignmentError)
        XCTAssertEqual(result.wordTimings.map(\.word), ["hello", "world"])
        XCTAssertEqual(result.timedUnitIndices, [1, 3])
        XCTAssertEqual(result.wordTimings[0].startTime, 0.08, accuracy: 1e-6)
        XCTAssertEqual(result.wordTimings[0].endTime, 0.16, accuracy: 1e-6)
        XCTAssertEqual(result.wordTimings[1].startTime, 0.24, accuracy: 1e-6)
        XCTAssertEqual(result.wordTimings[1].endTime, 0.32, accuracy: 1e-6)
    }

    func testAlignWindowFallsBackToCtcWhenBoundaryPlacementIsInfeasible() {
        let tok = makeTestTokenizer()
        let vocabSize = 17
        let blank = tok.blankId
        let ctcLogits = makeLogits(frameTargets: [1, blank, 2], vocabSize: vocabSize)
        let validMelFrames = 20  // 0.20 s; 2 words with minDuration=15 cannot fit.
        let boundaryLogits = [Float](repeating: 0.0, count: validMelFrames * 2)

        let config = CohereWordAligner.Config(wordBoundaryWindowFrames: 4, wordBoundaryMinDurationFrames: 15)
        let result = CohereWordAligner.alignWindow(
            text: "hello world",
            wordTimestampLogits: ctcLogits,
            vocabSize: vocabSize,
            validMelFrames: validMelFrames,
            wordBoundaryLogits: boundaryLogits,
            tokenizer: tok,
            language: .english,
            config: config
        )

        XCTAssertEqual(
            result.alignmentError,
            "Infeasible word boundary placement: 2 words in 20 spectrogram frames with "
                + "`word_boundary_min_duration_frames=15` and `word_boundary_window_frames=4`; "
                + "the words keep the word timestamp head's times.")
        XCTAssertEqual(result.wordTimings.count, 2)
        XCTAssertEqual(result.wordTimings[0].startTime, 0.00, accuracy: 1e-6)
        XCTAssertEqual(result.wordTimings[0].endTime, 0.08, accuracy: 1e-6)
        XCTAssertEqual(result.wordTimings[1].startTime, 0.16, accuracy: 1e-6)
        // Capped at validMelFrames * 0.01 = 0.20 s (not 24 * 0.01 = 0.24 s).
        XCTAssertEqual(result.wordTimings[1].endTime, 0.20, accuracy: 1e-6)
    }

    func testAlignWindowReportsShortBoundaryLogitsInsteadOfSilentlyDegrading() {
        let tok = makeTestTokenizer()
        let vocabSize = 17
        let blank = tok.blankId
        let ctcLogits = makeLogits(frameTargets: [1, blank, 2], vocabSize: vocabSize)
        let result = CohereWordAligner.alignWindow(
            text: "hello world",
            wordTimestampLogits: ctcLogits,
            vocabSize: vocabSize,
            validMelFrames: 24,
            wordBoundaryLogits: [Float](repeating: 0, count: 46),
            tokenizer: tok,
            language: .english
        )
        XCTAssertEqual(result.wordTimings.count, 2)
        XCTAssertEqual(
            result.alignmentError,
            "Insufficient word boundary logits: expected 48 floats, got 46; the words keep the word timestamp head's times."
        )
    }

    func testNoSpaceScriptDetectionAndFallbackSplit() {
        XCTAssertTrue(CohereWordAligner.isNoSpaceText("今日はいい天気です", language: nil))
        XCTAssertFalse(CohereWordAligner.isNoSpaceText("Ciao mondo", language: nil))
        XCTAssertTrue(CohereWordAligner.isNoSpaceText("Hello", language: .japanese))
        XCTAssertFalse(CohereWordAligner.isNoSpaceText("今日はいい天気です", language: .english))
        XCTAssertEqual(CohereWordAligner.splitWords("今日APIです", noSpace: true), ["今", "日", "API", "で", "す"])
        XCTAssertEqual(CohereWordAligner.splitWords("  Ciao  mondo ", noSpace: false), ["Ciao", "mondo"])
    }
}

/// The pipeline's side of word timestamps: words from decoder pieces, and
/// cutting several windows' timings where their text is cut.
final class CohereWordTimestampStitchTests: XCTestCase {

    /// A toy decoder vocabulary: ids 0...4 and 3 are special as in the real one.
    private let vocabulary: [Int: String] = [
        13764: "▁",
        100: "▁the",
        101: "▁quick",
        102: "▁brown",
        103: "▁fox",
        104: "▁jumps",
        105: "▁over",
        106: "▁lazy",
        107: "▁dog",
        108: ".",
        109: "▁sta",
        110: "tion",
        111: "▁near",
        112: "▁you",
        200: "今",
        201: "日",
        202: "は",
        203: "、",
        204: "<0xE7>",
        205: "<0xA3>",
        206: "<0x81>",
        207: "気",
        300: "<|en|>",
    ]

    func testAlignmentUnitsGroupSpacedPiecesAtWordStarts() {
        let tokens = [300, 100, 101, 109, 110, 108, 3]  // <|en|> the quick sta tion . <eos>
        let units = CoherePipeline.alignmentUnits(tokenIds: tokens, vocabulary: vocabulary, noSpace: false)
        XCTAssertEqual(units.map(\.text), ["the", "quick", "station."])
        XCTAssertEqual(units.map(\.tokens), [1..<2, 2..<3, 3..<6])
    }

    func testAlignmentUnitsTimeEveryPieceForNoSpaceText() {
        // ▁ 今 日 は 、 <3 byte-fallback pieces> 気: the lone ▁ reads as "", bytes alone as U+FFFD (no labels upstream).
        let tokens = [13764, 200, 201, 202, 203, 204, 205, 206, 207]
        let units = CoherePipeline.alignmentUnits(tokenIds: tokens, vocabulary: vocabulary, noSpace: true)
        XCTAssertEqual(units.map(\.text), ["", "今", "日", "は", "、", "\u{FFFD}", "\u{FFFD}", "\u{FFFD}", "気"])
        XCTAssertEqual(units.map(\.tokens.lowerBound), Array(0..<9))
    }

    func testMergeTokenStreamsWithCutReportsWhereBothSidesWereCut() {
        let prefix = [100, 101, 102, 103, 104, 105, 100]  // the quick brown fox jumps over the
        let suffix = [102, 103, 104, 105, 100, 106, 107]  // brown fox jumps over the lazy dog
        let merge = CoherePipeline.mergeTokenStreamsWithCut(prefix: prefix, suffix: suffix)
        XCTAssertEqual(merge.tokens, [100, 101, 102, 103, 104, 105, 100, 106, 107])
        XCTAssertEqual(merge.prefixKept, 7)
        XCTAssertEqual(merge.suffixSkipped, 5)
        XCTAssertEqual(merge.tokens, CoherePipeline.mergeTokenStreams(prefix: prefix, suffix: suffix))

        let none = CoherePipeline.mergeTokenStreamsWithCut(prefix: [100, 101], suffix: [106, 107])
        XCTAssertEqual(none.tokens, [100, 101, 106, 107])
        XCTAssertEqual(none.prefixKept, 2)
        XCTAssertEqual(none.suffixSkipped, 0)
    }

    private func window(
        tokens: [Int], words: [(String, Double, Double, Range<Int>)]
    ) -> CoherePipeline.WindowOutput {
        let timings = words.map { WordTiming(word: $0.0, startTime: $0.1, endTime: $0.2) }
        let tokenTimings = words.map {
            TokenTiming(token: "▁" + $0.0, tokenId: -1, startTime: $0.1, endTime: $0.2, confidence: 1)
        }
        let result = CoherePipeline.TranscriptionResult(
            text: CoherePipeline.convertTokensToText(tokens, vocabulary: vocabulary), tokenIds: tokens,
            encoderSeconds: 0, decoderSeconds: 0, totalSeconds: 0, cappedWindows: 0,
            wordTimings: timings, tokenTimings: tokenTimings)
        return CoherePipeline.WindowOutput(result: result, timedWordTokenRanges: words.map(\.3))
    }

    func testStitchWindowsCutsTimingsWhereTheTextIsCut() {
        let sr = CohereAsrConfig.sampleRate
        // Window 1 (0-35 s) ends "... jumps over the"; window 2 (30-65 s) starts "brown fox jumps over the lazy dog".
        let w1 = window(
            tokens: [100, 101, 102, 103, 104, 105, 100],
            words: [
                ("the", 28.0, 28.2, 0..<1), ("quick", 28.2, 28.5, 1..<2), ("brown", 28.5, 28.9, 2..<3),
                ("fox", 29.0, 29.3, 3..<4), ("jumps", 31.0, 31.4, 4..<5), ("over", 31.4, 31.7, 5..<6),
                ("the", 31.7, 31.9, 6..<7),
            ])
        let w2 = window(
            tokens: [102, 103, 104, 105, 100, 106, 107],
            words: [
                ("brown", 28.6, 29.0, 0..<1), ("fox", 29.0, 29.4, 1..<2), ("jumps", 31.0, 31.5, 2..<3),
                ("over", 31.5, 31.7, 3..<4), ("the", 31.7, 32.0, 4..<5), ("lazy", 32.0, 32.4, 5..<6),
                ("dog", 32.4, 32.9, 6..<7),
            ])
        let stitched = CoherePipeline.stitchWindows(
            [(0..<(35 * sr), w1), ((30 * sr)..<(65 * sr), w2)], vocabulary: vocabulary)
        XCTAssertEqual(
            CoherePipeline.convertTokensToText(stitched.tokens, vocabulary: vocabulary),
            "the quick brown fox jumps over the lazy dog")
        // One timing per word of the text, the overlap's words from the prefix (as the text's tokens are).
        XCTAssertEqual(
            stitched.wordTimings.map(\.word), ["the", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog"])
        XCTAssertEqual(stitched.wordTimings[6].startTime, 31.7, accuracy: 1e-9)
        XCTAssertEqual(stitched.wordTimings[6].endTime, 31.9, accuracy: 1e-9)
        XCTAssertEqual(stitched.wordTimings[7].word, "lazy")
        XCTAssertEqual(stitched.tokenTimings.map(\.token), stitched.wordTimings.map { "▁" + $0.word })
    }

    func testStitchWindowsKeepsThePrefixWordACutSplits() {
        let sr = CohereAsrConfig.sampleRate
        // The common run ends inside "station" (▁sta | tion): the text keeps the prefix's "▁sta" and the
        // suffix's "tion"; the timing for "station" comes once, from the prefix.
        let w1 = window(
            tokens: [100, 103, 104, 105, 100, 109, 110],
            words: [
                ("the", 1.0, 1.2, 0..<1), ("fox", 1.2, 1.5, 1..<2), ("jumps", 31.0, 31.4, 2..<3),
                ("over", 31.4, 31.7, 3..<4), ("the", 31.7, 31.9, 4..<5), ("station", 31.9, 32.5, 5..<7),
            ])
        let w2 = window(
            tokens: [104, 105, 100, 109, 110, 111, 112],
            words: [
                ("jumps", 31.0, 31.5, 0..<1), ("over", 31.5, 31.7, 1..<2), ("the", 31.7, 32.0, 2..<3),
                ("station", 32.0, 32.6, 3..<5), ("near", 32.6, 32.9, 5..<6), ("you", 32.9, 33.2, 6..<7),
            ])
        let stitched = CoherePipeline.stitchWindows(
            [(0..<(35 * sr), w1), ((30 * sr)..<(65 * sr), w2)], vocabulary: vocabulary)
        XCTAssertEqual(
            CoherePipeline.convertTokensToText(stitched.tokens, vocabulary: vocabulary),
            "the fox jumps over the station near you")
        XCTAssertEqual(
            stitched.wordTimings.map(\.word), ["the", "fox", "jumps", "over", "the", "station", "near", "you"])
        XCTAssertEqual(stitched.wordTimings[5].startTime, 31.9, accuracy: 1e-9)
        XCTAssertEqual(stitched.wordTimings[6].word, "near")
    }

    func testStitchWindowsRespellsAWordTheCutSplitsAsTheTextDoes() {
        let sr = CohereAsrConfig.sampleRate
        // The prefix heard "students." (▁students + .), the suffix "students to ...": the common run ends at
        // ▁students, so the text drops the prefix's "." and the timing keeps the prefix's times under the
        // text's spelling, "students".
        let w1 = window(
            tokens: [100, 103, 104, 105, 100, 101, 108],
            words: [
                ("the", 1.0, 1.2, 0..<1), ("fox", 1.2, 1.5, 1..<2), ("jumps", 31.0, 31.4, 2..<3),
                ("over", 31.4, 31.7, 3..<4), ("the", 31.7, 31.9, 4..<5), ("quick.", 31.9, 32.5, 5..<7),
            ])
        let w2 = window(
            tokens: [104, 105, 100, 101, 111, 112],
            words: [
                ("jumps", 31.0, 31.5, 0..<1), ("over", 31.5, 31.7, 1..<2), ("the", 31.7, 32.0, 2..<3),
                ("quick", 32.0, 32.6, 3..<4), ("near", 32.6, 32.9, 4..<5), ("you", 32.9, 33.2, 5..<6),
            ])
        let stitched = CoherePipeline.stitchWindows(
            [(0..<(35 * sr), w1), ((30 * sr)..<(65 * sr), w2)], vocabulary: vocabulary)
        XCTAssertEqual(
            CoherePipeline.convertTokensToText(stitched.tokens, vocabulary: vocabulary),
            "the fox jumps over the quick near you")
        XCTAssertEqual(
            stitched.wordTimings.map(\.word), ["the", "fox", "jumps", "over", "the", "quick", "near", "you"])
        XCTAssertEqual(stitched.wordTimings[5].startTime, 31.9, accuracy: 1e-9)
        XCTAssertEqual(stitched.wordTimings[5].endTime, 32.5, accuracy: 1e-9)
        XCTAssertEqual(stitched.tokenTimings[5].token, "▁quick")
    }

    func testStitchWindowsConcatenatesWindowsThatShareNoAudio() {
        let sr = CohereAsrConfig.sampleRate
        let w1 = window(tokens: [100, 103], words: [("the", 0.5, 0.7, 0..<1), ("fox", 0.7, 1.0, 1..<2)])
        let w2 = window(tokens: [106, 107], words: [("lazy", 20.5, 20.8, 0..<1), ("dog", 20.8, 21.2, 1..<2)])
        let stitched = CoherePipeline.stitchWindows(
            [(0..<(20 * sr), w1), ((20 * sr)..<(40 * sr), w2)], vocabulary: vocabulary)
        XCTAssertEqual(stitched.tokens, [100, 103, 106, 107])
        XCTAssertEqual(stitched.wordTimings.map(\.word), ["the", "fox", "lazy", "dog"])
    }
}
