import Foundation
import XCTest

@testable import FluidAudio

final class CohereWordAlignerTests: XCTestCase {

    // MARK: - Helpers

    /// Minimal synthetic BPE tokenizer for deterministic tests.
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

    /// Build row-major `[frames, vocabSize]` logits where each frame's `activeLabel` gets `highLogit`.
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
        // NFKC compatibility decomposition (fullwidth digits & letters)
        XCTAssertEqual(CohereAlignmentTokenizer.normalizeWord("ＡＢＣ"), "abc")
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
        // Punctuation-only word produces no CTC labels.
        XCTAssertEqual(tok.encodeWord("..."), [])
        // Word with decimal keeps the dot between digits.
        XCTAssertEqual(tok.encodeWord("3.14"), [4, 5, 6])
        // German ß casefolds to ss.
        XCTAssertEqual(tok.encodeWord("ß"), [7])
        // Character not in vocab falls back to UTF-8 <0xXX> tokens (☃ is U+2603 = E2 98 83,
        // which is a symbol so test an unlisted letter instead via custom vocab).
        let fallbackTok = CohereAlignmentTokenizer(
            vocab: ["<unk>": 0, "<0xC3>": 1, "<0xA9>": 2, "▁": 3],
            merges: []
        )
        // "é" (U+00E9) in UTF-8 is 0xC3 0xA9; leading ▁ is blank and stripped.
        XCTAssertEqual(fallbackTok.encodeWord("é"), [1, 2])
    }

    // MARK: - CTC Viterbi forced alignment & token merging

    func testForcedAlignStandardAndRepeatedTargets() {
        let vocabSize = 5
        let blank = 4
        // Sequence: [blank, 1, 1, blank, 1, 2, blank]
        let rawLogits = makeLogits(frameTargets: [blank, 1, 1, blank, 1, 2, blank], vocabSize: vocabSize)
        let logProbs = CohereWordAligner.logSoftmaxRows(rawLogits, frames: 7, vocabSize: vocabSize)

        let path = CohereWordAligner.forcedAlign(
            logProbs: logProbs,
            frames: 7,
            vocabSize: vocabSize,
            targets: [1, 1, 2],
            blankId: blank
        )
        XCTAssertEqual(path, [blank, 1, 1, blank, 1, 2, blank])

        let spans = CohereWordAligner.mergeTokens(frameLabels: path, blankId: blank)
        XCTAssertEqual(
            spans,
            [
                CohereWordAligner.LabelSpan(label: 1, start: 1, end: 3),
                CohereWordAligner.LabelSpan(label: 1, start: 4, end: 5),
                CohereWordAligner.LabelSpan(label: 2, start: 5, end: 6),
            ]
        )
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
        XCTAssertEqual(result.wordTimings.count, 2)
        XCTAssertEqual(result.wordTimings[0].word, "a")
        XCTAssertEqual(result.wordTimings[1].word, "a")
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
        XCTAssertNotNil(result.alignmentError)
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
        // Flat scores and zero penalty: upstream running-max tie-breaking chooses the latest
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
        boundaryLogits[10 * 2 + 0] = 6.0  // start word 0
        boundaryLogits[21 * 2 + 1] = 6.0  // end word 0
        boundaryLogits[34 * 2 + 0] = 6.0  // start word 1
        boundaryLogits[46 * 2 + 1] = 6.0  // end word 1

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

        // TokenTiming carries leading space for spaced languages (matching VocabularyBoostingSession).
        XCTAssertEqual(result.tokenTimings.map(\.token), [" Hello,", " world!"])
        XCTAssertEqual(result.tokenTimings[0].startTime, 30.10, accuracy: 1e-6)
        XCTAssertEqual(result.tokenTimings[1].endTime, 30.46, accuracy: 1e-6)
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

        XCTAssertNotNil(result.alignmentError)
        XCTAssertEqual(result.wordTimings.count, 2)
        XCTAssertEqual(result.wordTimings[0].startTime, 0.00, accuracy: 1e-6)
        XCTAssertEqual(result.wordTimings[0].endTime, 0.08, accuracy: 1e-6)
        XCTAssertEqual(result.wordTimings[1].startTime, 0.16, accuracy: 1e-6)
        // Capped at validMelFrames * 0.01 = 0.20 s (not 24 * 0.01 = 0.24 s).
        XCTAssertEqual(result.wordTimings[1].endTime, 0.20, accuracy: 1e-6)
    }

    func testNoSpaceScriptDetectionAndTokenFormatting() {
        XCTAssertTrue(CohereWordAligner.isNoSpaceText("今日はいい天気です", language: nil))
        XCTAssertFalse(CohereWordAligner.isNoSpaceText("Ciao mondo", language: nil))
        XCTAssertTrue(CohereWordAligner.isNoSpaceText("Hello", language: .japanese))
        XCTAssertEqual(CohereWordAligner.splitWords("今日APIです", noSpace: true), ["今", "日", "API", "で", "す"])
    }

    // MARK: - Multi-window stitching

    func testStitchWindowTimingsNonOverlappingAndSliding() {
        let sr = CohereAsrConfig.sampleRate

        // Non-overlapping pause chunks: concatenated directly.
        let w1 = [TokenTiming(token: " one", tokenId: 0, startTime: 0.5, endTime: 1.0, confidence: 1.0)]
        let w2 = [TokenTiming(token: " two", tokenId: 0, startTime: 20.5, endTime: 21.0, confidence: 1.0)]
        let pauseStitched = CohereWordAligner.stitchWindowTimings(
            [(0..<(20 * sr), w1), ((20 * sr)..<(40 * sr), w2)],
            sampleRate: sr
        )
        XCTAssertEqual(pauseStitched.map(\.token), [" one", " two"])

        // Sliding windows with 5 s overlap (0..35s and 30..65s -> midpoint 32.5s):
        // Words in overlap are reconciled at 32.5s without duplication.
        let s1 = [
            TokenTiming(token: " alpha", tokenId: 0, startTime: 29.0, endTime: 30.0, confidence: 1.0),
            TokenTiming(token: " beta", tokenId: 0, startTime: 31.0, endTime: 32.0, confidence: 1.0),
            TokenTiming(token: " gamma", tokenId: 0, startTime: 33.0, endTime: 34.0, confidence: 1.0),
        ]
        let s2 = [
            TokenTiming(token: " beta", tokenId: 0, startTime: 31.0, endTime: 32.0, confidence: 1.0),
            TokenTiming(token: " gamma", tokenId: 0, startTime: 33.0, endTime: 34.0, confidence: 1.0),
            TokenTiming(token: " delta", tokenId: 0, startTime: 35.5, endTime: 36.0, confidence: 1.0),
        ]
        let slidingStitched = CohereWordAligner.stitchWindowTimings(
            [(0..<(35 * sr), s1), ((30 * sr)..<(65 * sr), s2)],
            sampleRate: sr
        )
        XCTAssertEqual(slidingStitched.map(\.token), [" alpha", " beta", " gamma", " delta"])
    }
}
