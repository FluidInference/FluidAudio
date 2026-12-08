import Accelerate
import Foundation

/// BPE tokenizer for Cohere Transcribe 2.0's CTC word-timestamp head
/// (`alignment_tokenizer/tokenizer.json`).
///
/// Mirrors the upstream `CohereAsrV2Processor._map_to_ctc_labels` pipeline:
/// NFKC + Unicode casefold, normalizer stripping punctuation/symbols (keeping
/// decimal points between digits), `▁` word-start prefix, BPE merges in rank
/// order with `<0xXX>` UTF-8 byte fallback, and blank (`▁`) removal.
public final class CohereAlignmentTokenizer: Sendable {
    public static let defaultWordStartToken = "▁"

    public let vocab: [String: Int]
    public let blankId: Int
    public let unkId: Int
    public let wordStartToken: String
    private let mergeRanks: [String: Int]

    public enum Error: Swift.Error, LocalizedError {
        case fileNotFound(URL)
        case invalidJSON(String)
        case missingField(String)

        public var errorDescription: String? {
            switch self {
            case .fileNotFound(let url):
                return "Cohere alignment tokenizer file not found at \(url.path)"
            case .invalidJSON(let message):
                return "Invalid Cohere alignment tokenizer JSON: \(message)"
            case .missingField(let field):
                return "Missing required field in Cohere alignment tokenizer: \(field)"
            }
        }
    }

    public init(
        vocab: [String: Int],
        merges: [(String, String)],
        wordStartToken: String = CohereAlignmentTokenizer.defaultWordStartToken,
        unkToken: String = "<unk>"
    ) {
        self.vocab = vocab
        self.wordStartToken = wordStartToken
        self.blankId = vocab[wordStartToken] ?? (vocab.values.max().map { $0 + 1 } ?? 0)
        self.unkId = vocab[unkToken] ?? 0
        var ranks: [String: Int] = [:]
        ranks.reserveCapacity(merges.count)
        for (index, pair) in merges.enumerated() {
            ranks[Self.pairKey(pair.0, pair.1)] = index
        }
        self.mergeRanks = ranks
    }

    /// Load from a Hugging Face `tokenizer.json` (e.g. `alignment_tokenizer/tokenizer.json`).
    /// Accepts both array-of-pairs merges (`[["▁", "t"], ...]`, tokenizers >= 0.20)
    /// and legacy space-separated string merges (`["▁ t", ...]`).
    public static func load(
        from tokenizerURL: URL,
        wordStartToken: String = CohereAlignmentTokenizer.defaultWordStartToken
    ) throws -> CohereAlignmentTokenizer {
        guard FileManager.default.fileExists(atPath: tokenizerURL.path) else {
            throw Error.fileNotFound(tokenizerURL)
        }
        let data = try Data(contentsOf: tokenizerURL)
        return try load(from: data, wordStartToken: wordStartToken)
    }

    /// Load from raw `tokenizer.json` bytes.
    public static func load(
        from data: Data,
        wordStartToken: String = CohereAlignmentTokenizer.defaultWordStartToken
    ) throws -> CohereAlignmentTokenizer {
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw Error.invalidJSON("Root is not a JSON object")
        }
        guard let model = json["model"] as? [String: Any] else {
            throw Error.missingField("model")
        }
        guard let vocabDict = model["vocab"] as? [String: Int] else {
            throw Error.missingField("model.vocab")
        }
        let merges: [(String, String)]
        if let pairArrays = model["merges"] as? [[String]] {
            merges = pairArrays.compactMap { pair in
                guard pair.count == 2 else { return nil }
                return (pair[0], pair[1])
            }
        } else if let mergeStrings = model["merges"] as? [String] {
            merges = mergeStrings.compactMap { line in
                let parts = line.split(separator: " ", maxSplits: 1)
                guard parts.count == 2 else { return nil }
                return (String(parts[0]), String(parts[1]))
            }
        } else {
            merges = []
        }
        let unkToken = (model["unk_token"] as? String) ?? "<unk>"
        return CohereAlignmentTokenizer(
            vocab: vocabDict,
            merges: merges,
            wordStartToken: wordStartToken,
            unkToken: unkToken
        )
    }

    /// Normalize a word the same way upstream `CohereAsrV2Processor._map_to_ctc_labels`
    /// and `alignment_tokenizer/tokenizer.json` do:
    /// NFKC -> casefold (`ß` -> `ss`) -> collapse whitespace -> convert Arabic decimal
    /// separator (`\u{066B}`) between digits to `.` -> strip control/punctuation/symbol
    /// scalars except `.` between digits -> trim.
    public static func normalizeWord(_ word: String) -> String {
        // NFKC + casefold (matching Python's `unicodedata.normalize("NFKC", word).casefold()`).
        let nfkc = word.precomposedStringWithCompatibilityMapping
        let casefolded = nfkc.replacingOccurrences(of: "ß", with: "ss").lowercased()

        // Collapse whitespace and ASCII control separators U+001C..U+001F to a single space.
        var collapsed: [UnicodeScalar] = []
        collapsed.reserveCapacity(casefolded.unicodeScalars.count)
        var inSpace = false
        for scalar in casefolded.unicodeScalars {
            let isSep = scalar.properties.isWhitespace || (0x1C...0x1F).contains(scalar.value)
            if isSep {
                if !inSpace {
                    collapsed.append(" ")
                    inSpace = true
                }
            } else {
                collapsed.append(scalar)
                inSpace = false
            }
        }

        // Convert Arabic decimal separator U+066B between digits to '.', then strip
        // control (C*), punctuation (P*), and symbol (S*) except '.' between digits.
        var filtered: [UnicodeScalar] = []
        filtered.reserveCapacity(collapsed.count)
        for i in collapsed.indices {
            var scalar = collapsed[i]
            let prevIsDigit = i > 0 && isNumericDigit(collapsed[i - 1])
            let nextIsDigit = i + 1 < collapsed.count && isNumericDigit(collapsed[i + 1])
            if scalar.value == 0x066B && prevIsDigit && nextIsDigit {
                scalar = "."
            }
            if scalar == "." {
                if prevIsDigit && nextIsDigit {
                    filtered.append(scalar)
                }
                continue
            }
            if isDroppedCategory(scalar) {
                continue
            }
            filtered.append(scalar)
        }

        // Trim leading/trailing spaces.
        var start = 0
        var end = filtered.count
        while start < end && filtered[start] == " " { start += 1 }
        while end > start && filtered[end - 1] == " " { end -= 1 }
        guard start < end else { return "" }
        return String(String.UnicodeScalarView(filtered[start..<end]))
    }

    /// Encode a single word into non-blank CTC label IDs.
    /// Returns an empty array for punctuation-only or empty words.
    public func encodeWord(_ word: String) -> [Int] {
        let normalized = Self.normalizeWord(word)
        guard !normalized.isEmpty else { return [] }

        let prefixed = wordStartToken + normalized.replacingOccurrences(of: " ", with: wordStartToken)
        var pieces = prefixed.map { String($0) }

        // Apply BPE merges in rank order.
        while pieces.count >= 2 {
            var bestRank = Int.max
            var bestIndex = -1
            for i in 0..<(pieces.count - 1) {
                if let rank = mergeRanks[Self.pairKey(pieces[i], pieces[i + 1])], rank < bestRank {
                    bestRank = rank
                    bestIndex = i
                }
            }
            guard bestIndex >= 0 else { break }
            pieces[bestIndex] = pieces[bestIndex] + pieces[bestIndex + 1]
            pieces.remove(at: bestIndex + 1)
        }

        var ids: [Int] = []
        ids.reserveCapacity(pieces.count)
        for piece in pieces {
            if let id = vocab[piece] {
                if id != blankId { ids.append(id) }
            } else {
                // Byte fallback: `<0xXX>` uppercase hex for each UTF-8 byte.
                for byte in piece.utf8 {
                    let hex = String(format: "<0x%02X>", byte)
                    let id = vocab[hex] ?? unkId
                    if id != blankId { ids.append(id) }
                }
            }
        }
        return ids
    }

    private static func pairKey(_ left: String, _ right: String) -> String {
        left + "\u{0000}" + right
    }

    private static func isNumericDigit(_ scalar: UnicodeScalar) -> Bool {
        switch scalar.properties.generalCategory {
        case .decimalNumber, .otherNumber:
            return true
        default:
            return false
        }
    }

    private static func isDroppedCategory(_ scalar: UnicodeScalar) -> Bool {
        switch scalar.properties.generalCategory {
        case .control, .format, .surrogate, .privateUse, .unassigned,
            .connectorPunctuation, .dashPunctuation, .openPunctuation, .closePunctuation,
            .initialPunctuation, .finalPunctuation, .otherPunctuation,
            .mathSymbol, .currencySymbol, .modifierSymbol, .otherSymbol:
            return true
        default:
            return false
        }
    }
}

/// Host-side word-level timestamp alignment for Cohere Transcribe 2.0 and 2.0 Nano.
///
/// Mirrors `CohereAsrV2Processor.align_word_timestamps` from Hugging Face `transformers`:
/// 1. CTC Viterbi forced alignment over the 80 ms word-timestamp head logits (`word_timestamp_layer: 8`).
/// 2. Optional 10 ms word-boundary refinement via 1D dynamic programming over the
///    dilated-conv word-boundary head logits (`word_boundary_layer: 18` Nano / `24` 2B).
/// 3. Multi-window timestamp stitching for `CoherePipeline.transcribeLong`.
public enum CohereWordAligner {

    /// Parameters matching `CohereAsrV2Processor.__init__` defaults.
    public struct Config: Sendable, Equatable {
        /// Spectrogram frames per encoder frame (`CohereAsrV2EncoderConfig.subsampling_factor`).
        public let subsamplingFactor: Int
        /// Duration of one spectrogram frame in seconds (`160 / 16000 = 0.01` s).
        public let hopDuration: Double
        /// Maximum shift (in 10 ms spectrogram frames) the word-boundary head may move a boundary
        /// away from its CTC anchor.
        public let wordBoundaryWindowFrames: Int
        /// Penalty subtracted per spectrogram frame away from the CTC anchor.
        public let wordBoundaryPenalty: Double
        /// Minimum word duration (in 10 ms spectrogram frames) during boundary refinement.
        public let wordBoundaryMinDurationFrames: Int

        public init(
            subsamplingFactor: Int = 8,
            hopDuration: Double = Double(CohereAsrConfig.MelSpec.hopLength) / Double(CohereAsrConfig.sampleRate),
            wordBoundaryWindowFrames: Int = 48,
            wordBoundaryPenalty: Double = 0.05,
            wordBoundaryMinDurationFrames: Int = 6
        ) {
            self.subsamplingFactor = subsamplingFactor
            self.hopDuration = hopDuration
            self.wordBoundaryWindowFrames = wordBoundaryWindowFrames
            self.wordBoundaryPenalty = wordBoundaryPenalty
            self.wordBoundaryMinDurationFrames = wordBoundaryMinDurationFrames
        }
    }

    /// A word that had CTC labels but could not be aligned (e.g., too few frames).
    public struct UnalignedWord: Sendable, Equatable {
        public let text: String
        public let index: Int

        public init(text: String, index: Int) {
            self.text = text
            self.index = index
        }
    }

    /// Alignment output for a single window or stitched recording.
    public struct AlignmentResult: Sendable {
        public let wordTimings: [WordTiming]
        public let tokenTimings: [TokenTiming]
        public let unalignedWords: [UnalignedWord]
        public let alignmentError: String?

        public init(
            wordTimings: [WordTiming],
            tokenTimings: [TokenTiming],
            unalignedWords: [UnalignedWord] = [],
            alignmentError: String? = nil
        ) {
            self.wordTimings = wordTimings
            self.tokenTimings = tokenTimings
            self.unalignedWords = unalignedWords
            self.alignmentError = alignmentError
        }
    }

    /// A collapsed span of identical non-blank labels on the CTC frame grid (`[start, end)`).
    public struct LabelSpan: Sendable, Equatable {
        public let label: Int
        public let start: Int
        public let end: Int

        public init(label: Int, start: Int, end: Int) {
            self.label = label
            self.start = start
            self.end = end
        }
    }

    // MARK: - Window alignment

    /// Align words of `text` against one window's alignment-head outputs.
    ///
    /// - Parameters:
    ///   - text: Decoded transcript for this window.
    ///   - wordTimestampLogits: Row-major `[numFrames, vocabSize]` FP32 logits from the CTC head
    ///     (at least `ceil(validMelFrames / subsamplingFactor)` rows).
    ///   - vocabSize: Number of CTC classes per frame (e.g. `14_965`).
    ///   - validMelFrames: Number of valid 10 ms spectrogram frames in this window.
    ///   - wordBoundaryLogits: Optional row-major `[validMelFrames, 2]` FP32 logits (`[start, end]`)
    ///     from the word-boundary head. When `nil`, coarse 80 ms CTC timestamps are returned.
    ///   - tokenizer: CTC alignment tokenizer (`alignment_tokenizer/tokenizer.json`).
    ///   - language: Named language, or `nil` for auto-detected (CJK script heuristic applies).
    ///   - timeOffsetSeconds: Start time of this window in the full audio (for `transcribeLong`).
    ///   - config: Alignment parameters (defaults match upstream `CohereAsrV2Processor`).
    public static func alignWindow(
        text: String,
        wordTimestampLogits: [Float],
        vocabSize: Int,
        validMelFrames: Int,
        wordBoundaryLogits: [Float]? = nil,
        tokenizer: CohereAlignmentTokenizer,
        language: CohereAsrConfig.Language? = nil,
        timeOffsetSeconds: TimeInterval = 0,
        config: Config = Config()
    ) -> AlignmentResult {
        guard validMelFrames > 0, vocabSize > 0 else {
            return AlignmentResult(wordTimings: [], tokenTimings: [])
        }
        let numFrames = (validMelFrames + config.subsamplingFactor - 1) / config.subsamplingFactor
        guard wordTimestampLogits.count >= numFrames * vocabSize else {
            return AlignmentResult(
                wordTimings: [],
                tokenTimings: [],
                alignmentError:
                    "Insufficient CTC logits: expected at least \(numFrames * vocabSize) floats, got \(wordTimestampLogits.count)."
            )
        }

        let noSpace = isNoSpaceText(text, language: language)
        let rawWords = splitWords(text, noSpace: noSpace)
        let mappedWords: [(word: String, labels: [Int])] = rawWords.map { ($0, tokenizer.encodeWord($0)) }
        let labels = mappedWords.flatMap(\.labels)
        guard !labels.isEmpty else {
            return AlignmentResult(wordTimings: [], tokenTimings: [])
        }

        var repeats = 0
        if labels.count > 1 {
            for i in 0..<(labels.count - 1) where labels[i] == labels[i + 1] {
                repeats += 1
            }
        }

        // A frame per label, plus one between adjacent repeats; for fast speech split each frame in two.
        let split: Int
        if numFrames >= labels.count + repeats {
            split = 1
        } else if numFrames * 2 >= labels.count + repeats {
            split = 2
        } else {
            let unaligned = unalignedWords(from: mappedWords)
            let error =
                "\(numFrames) frames are too few for \(labels.count) CTC labels with \(repeats) adjacent repeats, even with each frame split in two."
            return AlignmentResult(
                wordTimings: [],
                tokenTimings: [],
                unalignedWords: unaligned,
                alignmentError: error
            )
        }

        var logProbs = logSoftmaxRows(wordTimestampLogits, frames: numFrames, vocabSize: vocabSize)
        let alignFrames: Int
        if split == 2 {
            logProbs = repeatInterleaveRows(logProbs, frames: numFrames, cols: vocabSize, factor: 2)
            alignFrames = numFrames * 2
        } else {
            alignFrames = numFrames
        }

        let frameLabels = forcedAlign(
            logProbs: logProbs,
            frames: alignFrames,
            vocabSize: vocabSize,
            targets: labels,
            blankId: tokenizer.blankId
        )
        let merged = mergeTokens(frameLabels: frameLabels, blankId: tokenizer.blankId)
        guard merged.count == labels.count else {
            let unaligned = unalignedWords(from: mappedWords)
            return AlignmentResult(
                wordTimings: [],
                tokenTimings: [],
                unalignedWords: unaligned,
                alignmentError: "Forced alignment produced \(merged.count) spans for \(labels.count) CTC labels."
            )
        }

        let step = config.subsamplingFactor / split
        var wordSpans: [(word: String, startFrame: Int, endFrame: Int)] = []
        wordSpans.reserveCapacity(mappedWords.count)
        var cursor = 0
        for (word, wordLabels) in mappedWords {
            guard !wordLabels.isEmpty else { continue }
            let first = merged[cursor]
            let last = merged[cursor + wordLabels.count - 1]
            cursor += wordLabels.count
            wordSpans.append((word, first.start * step, last.end * step))
        }

        let ctcSpans: [(word: String, start: Double, end: Double)] = wordSpans.map { span in
            let start = Double(span.startFrame) * config.hopDuration
            let end = Double(min(span.endFrame, validMelFrames)) * config.hopDuration
            return (span.word, start, end)
        }

        var finalSpans = ctcSpans
        var alignmentError: String?

        if let boundaryLogits = wordBoundaryLogits, boundaryLogits.count >= validMelFrames * 2 {
            // Log-sigmoid scores for start (col 0) and end (col 1), plus a repeated final position
            // so the last word can end at `validMelFrames`.
            var startScores = [Double](repeating: 0, count: validMelFrames + 1)
            var endScores = [Double](repeating: 0, count: validMelFrames + 1)
            for f in 0..<validMelFrames {
                startScores[f] = logSigmoid(Double(boundaryLogits[2 * f]))
                endScores[f] = logSigmoid(Double(boundaryLogits[2 * f + 1]))
            }
            startScores[validMelFrames] = startScores[validMelFrames - 1]
            endScores[validMelFrames] = endScores[validMelFrames - 1]

            let anchors = wordSpans.map { (Double($0.startFrame), Double($0.endFrame)) }
            if let refined = placeWordBoundaries(
                startScores: startScores,
                endScores: endScores,
                anchors: anchors,
                window: Double(config.wordBoundaryWindowFrames),
                penalty: config.wordBoundaryPenalty,
                minDuration: config.wordBoundaryMinDurationFrames
            ) {
                finalSpans = zip(wordSpans, refined).map { span, bounds in
                    (span.word, Double(bounds.0) * config.hopDuration, Double(bounds.1) * config.hopDuration)
                }
            } else {
                alignmentError =
                    "Infeasible word boundary placement: \(wordSpans.count) words in \(validMelFrames) spectrogram frames with minDuration=\(config.wordBoundaryMinDurationFrames) and window=\(config.wordBoundaryWindowFrames); keeping CTC times."
            }
        }

        var wordTimings: [WordTiming] = []
        var tokenTimings: [TokenTiming] = []
        wordTimings.reserveCapacity(finalSpans.count)
        tokenTimings.reserveCapacity(finalSpans.count)

        for (word, start, end) in finalSpans {
            let shiftedStart = roundTo10ms(timeOffsetSeconds + start)
            let shiftedEnd = roundTo10ms(timeOffsetSeconds + end)
            wordTimings.append(WordTiming(word: word, startTime: shiftedStart, endTime: shiftedEnd))
            let tokenText = noSpace ? word : " " + word
            tokenTimings.append(
                TokenTiming(
                    token: tokenText,
                    tokenId: 0,
                    startTime: shiftedStart,
                    endTime: shiftedEnd,
                    confidence: 1.0
                )
            )
        }

        return AlignmentResult(
            wordTimings: wordTimings,
            tokenTimings: tokenTimings,
            unalignedWords: [],
            alignmentError: alignmentError
        )
    }

    // MARK: - CTC Viterbi forced alignment

    /// Per-row `log_softmax` over `[frames, vocabSize]` in Float32.
    public static func logSoftmaxRows(_ logits: [Float], frames: Int, vocabSize: Int) -> [Float] {
        var out = [Float](repeating: 0, count: frames * vocabSize)
        logits.withUnsafeBufferPointer { srcBuf in
            out.withUnsafeMutableBufferPointer { dstBuf in
                guard let srcBase = srcBuf.baseAddress, let dstBase = dstBuf.baseAddress else { return }
                for t in 0..<frames {
                    let rowOffset = t * vocabSize
                    let srcRow = srcBase.advanced(by: rowOffset)
                    let dstRow = dstBase.advanced(by: rowOffset)

                    var rowMax: Float = -.infinity
                    vDSP_maxv(srcRow, 1, &rowMax, vDSP_Length(vocabSize))

                    var negMax = -rowMax
                    vDSP_vsadd(srcRow, 1, &negMax, dstRow, 1, vDSP_Length(vocabSize))

                    var sumExp: Double = 0
                    for v in 0..<vocabSize {
                        sumExp += exp(Double(dstRow[v]))
                    }
                    var negLogSumExp = -Float(log(sumExp))
                    vDSP_vsadd(dstRow, 1, &negLogSumExp, dstRow, 1, vDSP_Length(vocabSize))
                }
            }
        }
        return out
    }

    /// Exact CTC Viterbi forced alignment matching `torchaudio.functional.forced_align`.
    ///
    /// - Parameters:
    ///   - logProbs: Row-major `[frames, vocabSize]` log-probabilities.
    ///   - frames: Number of time steps `T`.
    ///   - vocabSize: Number of classes `V`.
    ///   - targets: Non-blank target label IDs of length `L` (`L >= 1`).
    ///   - blankId: Blank token ID.
    /// - Returns: Aligned label ID for each frame `0..<T` (blank or target).
    public static func forcedAlign(
        logProbs: [Float],
        frames: Int,
        vocabSize: Int,
        targets: [Int],
        blankId: Int
    ) -> [Int] {
        guard frames > 0, !targets.isEmpty else { return [] }

        let numTargets = targets.count
        let numStates = 2 * numTargets + 1
        var stateLabel = [Int](repeating: blankId, count: numStates)
        for i in 0..<numTargets {
            stateLabel[2 * i + 1] = targets[i]
        }

        let negInf: Float = -.infinity
        var prev = [Float](repeating: negInf, count: numStates)
        var curr = [Float](repeating: negInf, count: numStates)
        // Backpointer delta in {0, 1, 2} meaning previous state was s - delta.
        var backpointers = [UInt8](repeating: 0, count: frames * numStates)

        prev[0] = logProbs[blankId]
        if numStates > 1 {
            prev[1] = logProbs[stateLabel[1]]
        }

        for t in 1..<frames {
            let rowOffset = t * vocabSize
            let bpOffset = t * numStates
            for s in 0..<numStates {
                let label = stateLabel[s]
                var bestScore = prev[s]
                var bestDelta: UInt8 = 0

                if s >= 1 {
                    let cand = prev[s - 1]
                    if cand > bestScore {
                        bestScore = cand
                        bestDelta = 1
                    }
                }
                if s >= 2 && label != blankId && label != stateLabel[s - 2] {
                    let cand = prev[s - 2]
                    if cand > bestScore {
                        bestScore = cand
                        bestDelta = 2
                    }
                }

                curr[s] = bestScore.isFinite ? bestScore + logProbs[rowOffset + label] : negInf
                backpointers[bpOffset + s] = bestDelta
            }
            swap(&prev, &curr)
        }

        var state = numStates - 1
        if numStates >= 2 && prev[numStates - 2] > prev[numStates - 1] {
            state = numStates - 2
        }

        var path = [Int](repeating: blankId, count: frames)
        for t in stride(from: frames - 1, through: 0, by: -1) {
            path[t] = stateLabel[state]
            if t > 0 {
                state -= Int(backpointers[t * numStates + state])
            }
        }
        return path
    }

    /// Collapse consecutive identical non-blank labels into half-open `[start, end)` spans,
    /// matching `torchaudio.functional.merge_tokens`.
    public static func mergeTokens(frameLabels: [Int], blankId: Int) -> [LabelSpan] {
        var spans: [LabelSpan] = []
        var i = 0
        let count = frameLabels.count
        while i < count {
            let label = frameLabels[i]
            if label == blankId {
                i += 1
                continue
            }
            var j = i + 1
            while j < count && frameLabels[j] == label {
                j += 1
            }
            spans.append(LabelSpan(label: label, start: i, end: j))
            i = j
        }
        return spans
    }

    // MARK: - 10 ms word-boundary refinement DP

    /// Dynamic program placing start and end frames for every word such that
    /// `start_0 < end_0 <= start_1 < end_1 <= ...`, each word is at least `minDuration`
    /// frames long, and each boundary stays within `window` frames of its CTC anchor.
    ///
    /// Exact port of `_place_word_boundaries` from Hugging Face `transformers`
    /// `processing_cohere_asr_v2.py`.
    public static func placeWordBoundaries(
        startScores: [Double],
        endScores: [Double],
        anchors: [(Double, Double)],
        window: Double,
        penalty: Double,
        minDuration: Int
    ) -> [(Int, Int)]? {
        guard !anchors.isEmpty else { return [] }
        let numPositions = startScores.count
        guard numPositions > 0, endScores.count == numPositions else { return nil }

        let unreachable = -1e18
        let unreachableThreshold = unreachable / 2.0

        var previousStart = 0
        var previousValues: [Double]?
        var previousBest: [Double] = []
        var previousBestIndex: [Int] = []
        var backpointers: [(start: Int, indices: [Int])?] = []
        backpointers.reserveCapacity(2 * anchors.count)

        for boundary in 0..<(2 * anchors.count) {
            let isEnd = (boundary % 2 == 1)
            let anchor = isEnd ? anchors[boundary / 2].1 : anchors[boundary / 2].0
            let low = max(0, Int(floor(anchor - window)))
            let high = min(numPositions - 1, Int(ceil(anchor + window)))
            guard low <= high else { return nil }

            let count = high - low + 1
            let baseScores = isEnd ? endScores : startScores
            var values = [Double](repeating: unreachable, count: count)

            if let prevVals = previousValues {
                let gap = isEnd ? minDuration : 0
                let prevLastIdx = prevVals.count - 1
                var bpIndices = [Int](repeating: 0, count: count)
                for offset in 0..<count {
                    let pos = low + offset
                    let score = baseScores[pos] - penalty * abs(Double(pos) - anchor)
                    let latest = min(pos - gap, previousStart + prevLastIdx) - previousStart
                    if latest >= 0 {
                        let best = previousBest[latest]
                        if best > unreachableThreshold {
                            values[offset] = score + best
                        }
                        bpIndices[offset] = previousBestIndex[latest]
                    }
                }
                backpointers.append((previousStart, bpIndices))
            } else {
                for offset in 0..<count {
                    let pos = low + offset
                    values[offset] = baseScores[pos] - penalty * abs(Double(pos) - anchor)
                }
                backpointers.append(nil)
            }

            var maxVal = unreachable
            for v in values where v > maxVal { maxVal = v }
            guard maxVal > unreachableThreshold else { return nil }

            // Running prefix max; among equal maxima, prefer the latest position (`>=`).
            var runBest = [Double](repeating: unreachable, count: count)
            var runIdx = [Int](repeating: 0, count: count)
            var curBest = values[0]
            var curIdx = 0
            runBest[0] = curBest
            runIdx[0] = 0
            for i in 1..<count {
                if values[i] >= curBest {
                    curBest = values[i]
                    curIdx = i
                }
                runBest[i] = curBest
                runIdx[i] = curIdx
            }

            previousStart = low
            previousValues = values
            previousBest = runBest
            previousBestIndex = runIdx
        }

        guard let finalValues = previousValues else { return nil }
        var bestOffset = 0
        var bestFinal = finalValues[0]
        for i in 1..<finalValues.count {
            if finalValues[i] > bestFinal {
                bestFinal = finalValues[i]
                bestOffset = i
            }
        }

        var position = previousStart + bestOffset
        var path = [Int](repeating: 0, count: 2 * anchors.count)
        path[2 * anchors.count - 1] = position
        var windowStart = previousStart
        for boundary in stride(from: 2 * anchors.count - 1, through: 1, by: -1) {
            guard let bp = backpointers[boundary] else { return nil }
            position = bp.start + bp.indices[position - windowStart]
            windowStart = bp.start
            path[boundary - 1] = position
        }

        return (0..<anchors.count).map { (path[2 * $0], path[2 * $0 + 1]) }
    }

    // MARK: - Multi-window stitching

    /// Stitch per-window `TokenTiming` arrays produced by `transcribeLong` into one timeline.
    ///
    /// Non-overlapping windows (`.pauseAligned`, or sliding windows separated by a skipped silent
    /// window) are concatenated directly. Overlapping `.sliding` windows reconcile their shared
    /// boundary at the midpoint of the overlap so words spoken in the 5 s overlap are not duplicated.
    public static func stitchWindowTimings(
        _ windows: [(range: Range<Int>, timings: [TokenTiming])],
        sampleRate: Int = CohereAsrConfig.sampleRate
    ) -> [TokenTiming] {
        var result: [TokenTiming] = []
        var previousEndSample: Int?

        for window in windows {
            if let prevEnd = previousEndSample, prevEnd > window.range.lowerBound {
                let midpoint = Double(window.range.lowerBound + prevEnd) / (2.0 * Double(sampleRate))
                // Keep words from the previous window whose midpoint falls before the overlap midpoint,
                // and words from the new window whose midpoint falls at or after it.
                while let last = result.last, (last.startTime + last.endTime) * 0.5 >= midpoint {
                    result.removeLast()
                }
                for timing in window.timings where (timing.startTime + timing.endTime) * 0.5 >= midpoint {
                    result.append(timing)
                }
            } else {
                result.append(contentsOf: window.timings)
            }
            previousEndSample = window.range.upperBound
        }
        return result
    }

    // MARK: - Helpers

    /// Numerically stable `log(sigmoid(x))`.
    static func logSigmoid(_ x: Double) -> Double {
        x >= 0 ? -log1p(exp(-x)) : x - log1p(exp(x))
    }

    /// Whether `text` should be timed token/character-by-character rather than split on spaces.
    static func isNoSpaceText(_ text: String, language: CohereAsrConfig.Language?) -> Bool {
        if let language {
            return language.writesWithoutSpaces
        }
        var totalLetters = 0
        var cjkOrKana = 0
        for scalar in text.unicodeScalars {
            switch scalar.properties.generalCategory {
            case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
                totalLetters += 1
                if isChineseOrJapaneseScalar(scalar) {
                    cjkOrKana += 1
                }
            default:
                break
            }
        }
        return totalLetters > 0 && 2 * cjkOrKana > totalLetters
    }

    static func splitWords(_ text: String, noSpace: Bool) -> [String] {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }
        if noSpace {
            // Split into individual CJK/kana characters while keeping contiguous ASCII/Latin runs together.
            var tokens: [String] = []
            var latinRun = ""
            for scalar in trimmed.unicodeScalars {
                if scalar.properties.isWhitespace {
                    if !latinRun.isEmpty {
                        tokens.append(latinRun)
                        latinRun = ""
                    }
                } else if isChineseOrJapaneseScalar(scalar) {
                    if !latinRun.isEmpty {
                        tokens.append(latinRun)
                        latinRun = ""
                    }
                    tokens.append(String(scalar))
                } else {
                    latinRun.unicodeScalars.append(scalar)
                }
            }
            if !latinRun.isEmpty { tokens.append(latinRun) }
            return tokens
        }
        return trimmed.split(whereSeparator: \.isWhitespace).map(String.init)
    }

    private static func isChineseOrJapaneseScalar(_ scalar: UnicodeScalar) -> Bool {
        switch scalar.value {
        case 0x4E00...0x9FFF,
            0x3400...0x4DBF,
            0x20000...0x2A6DF,
            0x2A700...0x2B73F,
            0x2B740...0x2B81F,
            0x2B820...0x2CEAF,
            0xF900...0xFAFF,
            0x2F800...0x2FA1F,
            0x3040...0x30FF,
            0x31F0...0x31FF,
            0xFF66...0xFF9F:
            return true
        default:
            return false
        }
    }

    private static func repeatInterleaveRows(_ input: [Float], frames: Int, cols: Int, factor: Int) -> [Float] {
        var out = [Float](repeating: 0, count: frames * factor * cols)
        input.withUnsafeBufferPointer { srcBuf in
            out.withUnsafeMutableBufferPointer { dstBuf in
                guard let srcBase = srcBuf.baseAddress, let dstBase = dstBuf.baseAddress else { return }
                let rowBytes = cols * MemoryLayout<Float>.stride
                for t in 0..<frames {
                    let srcRow = srcBase.advanced(by: t * cols)
                    for k in 0..<factor {
                        let dstRow = dstBase.advanced(by: (t * factor + k) * cols)
                        memcpy(dstRow, srcRow, rowBytes)
                    }
                }
            }
        }
        return out
    }

    private static func unalignedWords(from mapped: [(word: String, labels: [Int])]) -> [UnalignedWord] {
        var out: [UnalignedWord] = []
        var idx = 0
        for (word, labels) in mapped where !labels.isEmpty {
            out.append(UnalignedWord(text: word, index: idx))
            idx += 1
        }
        return out
    }

    private static func roundTo10ms(_ seconds: Double) -> Double {
        (seconds * 100.0).rounded() / 100.0
    }
}
