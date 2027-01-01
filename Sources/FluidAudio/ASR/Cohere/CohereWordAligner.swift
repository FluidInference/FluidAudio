import Accelerate
import Foundation

/// Tokenizer of Cohere Transcribe 2.0's word timestamp (CTC) head: BPE with
/// byte fallback over casefolded text, from the upstream
/// `alignment_tokenizer/tokenizer.json` (shipped as `alignment_tokenizer.json`
/// next to the Core ML models). Its `▁` token (the last class, 14,964) is the
/// CTC blank, so it is dropped from every label sequence, as upstream
/// `CohereAsrV2Processor._map_to_ctc_labels` does.
public final class CohereAlignmentTokenizer: Sendable {
    public static let defaultWordStartToken = "\u{2581}"

    public let vocab: [String: Int]
    public let blankId: Int
    public let unkId: Int
    public let wordStartToken: String
    private let mergeRanks: [String: Int]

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

    /// Load a Hugging Face `tokenizer.json`. Accepts array-of-pairs merges
    /// (`[["▁", "t"], ...]`, tokenizers >= 0.20) and legacy space-separated
    /// string merges (`["▁ t", ...]`).
    public static func load(
        from tokenizerURL: URL,
        wordStartToken: String = CohereAlignmentTokenizer.defaultWordStartToken
    ) throws -> CohereAlignmentTokenizer {
        guard FileManager.default.fileExists(atPath: tokenizerURL.path) else {
            throw CohereAsrError.modelNotFound("Alignment tokenizer not found at \(tokenizerURL.path)")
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
            throw CohereAsrError.invalidInput("Alignment tokenizer JSON root is not an object")
        }
        guard let model = json["model"] as? [String: Any] else {
            throw CohereAsrError.invalidInput("Alignment tokenizer JSON has no `model`")
        }
        guard let vocabDict = model["vocab"] as? [String: Int] else {
            throw CohereAsrError.invalidInput("Alignment tokenizer JSON has no `model.vocab`")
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

    /// Normalize a word the way upstream `_map_to_ctc_labels` and the
    /// alignment tokenizer's normalizer do: NFKC, casefold, collapse
    /// whitespace, Arabic decimal separator (U+066B) between digits to `.`,
    /// drop control / punctuation / symbol scalars except a `.` between
    /// digits, trim.
    public static func normalizeWord(_ word: String) -> String {
        let nfkc = word.precomposedStringWithCompatibilityMapping
        let casefolded = casefold(nfkc)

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

        var start = 0
        var end = filtered.count
        while start < end && filtered[start] == " " { start += 1 }
        while end > start && filtered[end - 1] == " " { end -= 1 }
        guard start < end else { return "" }
        return String(String.UnicodeScalarView(filtered[start..<end]))
    }

    /// Python's `str.casefold()`: full lowercasing plus the CaseFolding.txt
    /// mappings that differ from it (ß → ss, final sigma ς → σ, the Greek
    /// iota-subscript forms, Cherokee lowercase → uppercase, ...). The table
    /// was generated by comparing `casefold()` with `lower()` after NFKC over
    /// every code point; applied after `lowercased()` it reproduces
    /// `casefold()` for all of them.
    static func casefold(_ text: String) -> String {
        let lowered = text.lowercased()
        var needsFixup = false
        for scalar in lowered.unicodeScalars where casefoldFixups[scalar.value] != nil {
            needsFixup = true
            break
        }
        guard needsFixup else { return lowered }
        var out = String.UnicodeScalarView()
        for scalar in lowered.unicodeScalars {
            if let replacement = casefoldFixups[scalar.value] {
                out.append(contentsOf: replacement.unicodeScalars)
            } else {
                out.append(scalar)
            }
        }
        return String(out)
    }

    /// Lowercased scalar → its casefold, where the two differ (155 entries).
    static let casefoldFixups: [UInt32: String] = {
        let pairs: [(String, String)] = [
            ("\u{00DF}", "\u{0073}\u{0073}"),
            ("\u{01F0}", "\u{006A}\u{030C}"),
            ("\u{0345}", "\u{03B9}"),
            ("\u{0390}", "\u{03B9}\u{0308}\u{0301}"),
            ("\u{03B0}", "\u{03C5}\u{0308}\u{0301}"),
            ("\u{03C2}", "\u{03C3}"),
            ("\u{13F8}", "\u{13F0}"),
            ("\u{13F9}", "\u{13F1}"),
            ("\u{13FA}", "\u{13F2}"),
            ("\u{13FB}", "\u{13F3}"),
            ("\u{13FC}", "\u{13F4}"),
            ("\u{13FD}", "\u{13F5}"),
            ("\u{1C80}", "\u{0432}"),
            ("\u{1C81}", "\u{0434}"),
            ("\u{1C82}", "\u{043E}"),
            ("\u{1C83}", "\u{0441}"),
            ("\u{1C84}", "\u{0442}"),
            ("\u{1C85}", "\u{0442}"),
            ("\u{1C86}", "\u{044A}"),
            ("\u{1C87}", "\u{0463}"),
            ("\u{1C88}", "\u{A64B}"),
            ("\u{1E96}", "\u{0068}\u{0331}"),
            ("\u{1E97}", "\u{0074}\u{0308}"),
            ("\u{1E98}", "\u{0077}\u{030A}"),
            ("\u{1E99}", "\u{0079}\u{030A}"),
            ("\u{1F50}", "\u{03C5}\u{0313}"),
            ("\u{1F52}", "\u{03C5}\u{0313}\u{0300}"),
            ("\u{1F54}", "\u{03C5}\u{0313}\u{0301}"),
            ("\u{1F56}", "\u{03C5}\u{0313}\u{0342}"),
            ("\u{1F80}", "\u{1F00}\u{03B9}"),
            ("\u{1F81}", "\u{1F01}\u{03B9}"),
            ("\u{1F82}", "\u{1F02}\u{03B9}"),
            ("\u{1F83}", "\u{1F03}\u{03B9}"),
            ("\u{1F84}", "\u{1F04}\u{03B9}"),
            ("\u{1F85}", "\u{1F05}\u{03B9}"),
            ("\u{1F86}", "\u{1F06}\u{03B9}"),
            ("\u{1F87}", "\u{1F07}\u{03B9}"),
            ("\u{1F90}", "\u{1F20}\u{03B9}"),
            ("\u{1F91}", "\u{1F21}\u{03B9}"),
            ("\u{1F92}", "\u{1F22}\u{03B9}"),
            ("\u{1F93}", "\u{1F23}\u{03B9}"),
            ("\u{1F94}", "\u{1F24}\u{03B9}"),
            ("\u{1F95}", "\u{1F25}\u{03B9}"),
            ("\u{1F96}", "\u{1F26}\u{03B9}"),
            ("\u{1F97}", "\u{1F27}\u{03B9}"),
            ("\u{1FA0}", "\u{1F60}\u{03B9}"),
            ("\u{1FA1}", "\u{1F61}\u{03B9}"),
            ("\u{1FA2}", "\u{1F62}\u{03B9}"),
            ("\u{1FA3}", "\u{1F63}\u{03B9}"),
            ("\u{1FA4}", "\u{1F64}\u{03B9}"),
            ("\u{1FA5}", "\u{1F65}\u{03B9}"),
            ("\u{1FA6}", "\u{1F66}\u{03B9}"),
            ("\u{1FA7}", "\u{1F67}\u{03B9}"),
            ("\u{1FB2}", "\u{1F70}\u{03B9}"),
            ("\u{1FB3}", "\u{03B1}\u{03B9}"),
            ("\u{1FB4}", "\u{03AC}\u{03B9}"),
            ("\u{1FB6}", "\u{03B1}\u{0342}"),
            ("\u{1FB7}", "\u{03B1}\u{0342}\u{03B9}"),
            ("\u{1FC2}", "\u{1F74}\u{03B9}"),
            ("\u{1FC3}", "\u{03B7}\u{03B9}"),
            ("\u{1FC4}", "\u{03AE}\u{03B9}"),
            ("\u{1FC6}", "\u{03B7}\u{0342}"),
            ("\u{1FC7}", "\u{03B7}\u{0342}\u{03B9}"),
            ("\u{1FD2}", "\u{03B9}\u{0308}\u{0300}"),
            ("\u{1FD6}", "\u{03B9}\u{0342}"),
            ("\u{1FD7}", "\u{03B9}\u{0308}\u{0342}"),
            ("\u{1FE2}", "\u{03C5}\u{0308}\u{0300}"),
            ("\u{1FE4}", "\u{03C1}\u{0313}"),
            ("\u{1FE6}", "\u{03C5}\u{0342}"),
            ("\u{1FE7}", "\u{03C5}\u{0308}\u{0342}"),
            ("\u{1FF2}", "\u{1F7C}\u{03B9}"),
            ("\u{1FF3}", "\u{03C9}\u{03B9}"),
            ("\u{1FF4}", "\u{03CE}\u{03B9}"),
            ("\u{1FF6}", "\u{03C9}\u{0342}"),
            ("\u{1FF7}", "\u{03C9}\u{0342}\u{03B9}"),
            ("\u{AB70}", "\u{13A0}"),
            ("\u{AB71}", "\u{13A1}"),
            ("\u{AB72}", "\u{13A2}"),
            ("\u{AB73}", "\u{13A3}"),
            ("\u{AB74}", "\u{13A4}"),
            ("\u{AB75}", "\u{13A5}"),
            ("\u{AB76}", "\u{13A6}"),
            ("\u{AB77}", "\u{13A7}"),
            ("\u{AB78}", "\u{13A8}"),
            ("\u{AB79}", "\u{13A9}"),
            ("\u{AB7A}", "\u{13AA}"),
            ("\u{AB7B}", "\u{13AB}"),
            ("\u{AB7C}", "\u{13AC}"),
            ("\u{AB7D}", "\u{13AD}"),
            ("\u{AB7E}", "\u{13AE}"),
            ("\u{AB7F}", "\u{13AF}"),
            ("\u{AB80}", "\u{13B0}"),
            ("\u{AB81}", "\u{13B1}"),
            ("\u{AB82}", "\u{13B2}"),
            ("\u{AB83}", "\u{13B3}"),
            ("\u{AB84}", "\u{13B4}"),
            ("\u{AB85}", "\u{13B5}"),
            ("\u{AB86}", "\u{13B6}"),
            ("\u{AB87}", "\u{13B7}"),
            ("\u{AB88}", "\u{13B8}"),
            ("\u{AB89}", "\u{13B9}"),
            ("\u{AB8A}", "\u{13BA}"),
            ("\u{AB8B}", "\u{13BB}"),
            ("\u{AB8C}", "\u{13BC}"),
            ("\u{AB8D}", "\u{13BD}"),
            ("\u{AB8E}", "\u{13BE}"),
            ("\u{AB8F}", "\u{13BF}"),
            ("\u{AB90}", "\u{13C0}"),
            ("\u{AB91}", "\u{13C1}"),
            ("\u{AB92}", "\u{13C2}"),
            ("\u{AB93}", "\u{13C3}"),
            ("\u{AB94}", "\u{13C4}"),
            ("\u{AB95}", "\u{13C5}"),
            ("\u{AB96}", "\u{13C6}"),
            ("\u{AB97}", "\u{13C7}"),
            ("\u{AB98}", "\u{13C8}"),
            ("\u{AB99}", "\u{13C9}"),
            ("\u{AB9A}", "\u{13CA}"),
            ("\u{AB9B}", "\u{13CB}"),
            ("\u{AB9C}", "\u{13CC}"),
            ("\u{AB9D}", "\u{13CD}"),
            ("\u{AB9E}", "\u{13CE}"),
            ("\u{AB9F}", "\u{13CF}"),
            ("\u{ABA0}", "\u{13D0}"),
            ("\u{ABA1}", "\u{13D1}"),
            ("\u{ABA2}", "\u{13D2}"),
            ("\u{ABA3}", "\u{13D3}"),
            ("\u{ABA4}", "\u{13D4}"),
            ("\u{ABA5}", "\u{13D5}"),
            ("\u{ABA6}", "\u{13D6}"),
            ("\u{ABA7}", "\u{13D7}"),
            ("\u{ABA8}", "\u{13D8}"),
            ("\u{ABA9}", "\u{13D9}"),
            ("\u{ABAA}", "\u{13DA}"),
            ("\u{ABAB}", "\u{13DB}"),
            ("\u{ABAC}", "\u{13DC}"),
            ("\u{ABAD}", "\u{13DD}"),
            ("\u{ABAE}", "\u{13DE}"),
            ("\u{ABAF}", "\u{13DF}"),
            ("\u{ABB0}", "\u{13E0}"),
            ("\u{ABB1}", "\u{13E1}"),
            ("\u{ABB2}", "\u{13E2}"),
            ("\u{ABB3}", "\u{13E3}"),
            ("\u{ABB4}", "\u{13E4}"),
            ("\u{ABB5}", "\u{13E5}"),
            ("\u{ABB6}", "\u{13E6}"),
            ("\u{ABB7}", "\u{13E7}"),
            ("\u{ABB8}", "\u{13E8}"),
            ("\u{ABB9}", "\u{13E9}"),
            ("\u{ABBA}", "\u{13EA}"),
            ("\u{ABBB}", "\u{13EB}"),
            ("\u{ABBC}", "\u{13EC}"),
            ("\u{ABBD}", "\u{13ED}"),
            ("\u{ABBE}", "\u{13EE}"),
            ("\u{ABBF}", "\u{13EF}"),
        ]
        var table: [UInt32: String] = [:]
        table.reserveCapacity(pairs.count)
        for (key, value) in pairs {
            table[key.unicodeScalars.first!.value] = value
        }
        return table
    }()

    /// Encode one word into its non-blank CTC label ids: `▁` + the normalized
    /// word with spaces as `▁`, split into Unicode scalars (what the Rust
    /// tokenizers do; a Swift `Character` could fuse a base letter with a
    /// combining mark into a piece the vocabulary never holds), BPE merges by
    /// rank, byte fallback (`<0xXX>`) for pieces outside the vocabulary.
    /// Empty for punctuation-only or empty words.
    public func encodeWord(_ word: String) -> [Int] {
        let normalized = Self.normalizeWord(word)
        guard !normalized.isEmpty else { return [] }

        let prefixed = wordStartToken + normalized.replacingOccurrences(of: " ", with: wordStartToken)
        var pieces = prefixed.unicodeScalars.map { String($0) }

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

/// Host-side word timestamps for Cohere Transcribe 2.0 and 2.0 Nano, the
/// port of `CohereAsrV2Processor.align_word_timestamps`:
/// 1. CTC forced alignment (`torchaudio.functional.forced_align`) of the
///    transcript's labels on the word timestamp head's 80 ms frames.
/// 2. A dynamic program that moves every word's start and end to the 10 ms
///    frame the word boundary head prefers, within 48 frames of the CTC
///    anchors (`_place_word_boundaries`).
/// `CoherePipeline` runs it per window; `transcribeLong` cuts the windows'
/// timings where it cuts their text.
public enum CohereWordAligner {

    /// Upstream `processor_config.json` values.
    public struct Config: Sendable, Equatable {
        /// Spectrogram frames per encoder frame (`subsampling_factor`).
        public let subsamplingFactor: Int
        /// One spectrogram frame in seconds (`160 / 16000`).
        public let hopDuration: Double
        /// How far (in 10 ms frames) the word boundary head may move a
        /// boundary from its CTC anchor (`word_boundary_window_frames`).
        public let wordBoundaryWindowFrames: Int
        /// Score subtracted per frame of distance from the anchor (`word_boundary_penalty`).
        public let wordBoundaryPenalty: Double
        /// Shortest word, in frames (`word_boundary_min_duration_frames`).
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

    /// A word with CTC labels that could not be timed (the window held too
    /// few frames for the text); `index` counts the words with labels.
    public struct UnalignedWord: Sendable, Equatable {
        public let text: String
        public let index: Int

        public init(text: String, index: Int) {
            self.text = text
            self.index = index
        }
    }

    /// One window's alignment.
    public struct AlignmentResult: Sendable {
        /// The timed words, in text order.
        public let wordTimings: [WordTiming]
        /// The same as `TokenTiming`s: `token` is `▁` + the word, `tokenId`
        /// -1, `confidence` the mean CTC posterior of the word's labels.
        public let tokenTimings: [TokenTiming]
        /// Index, into the units `alignWindow` was given (or the words it
        /// split), of each timed word.
        public let timedUnitIndices: [Int]
        public let unalignedWords: [UnalignedWord]
        public let alignmentError: String?

        public init(
            wordTimings: [WordTiming],
            tokenTimings: [TokenTiming],
            timedUnitIndices: [Int] = [],
            unalignedWords: [UnalignedWord] = [],
            alignmentError: String? = nil
        ) {
            self.wordTimings = wordTimings
            self.tokenTimings = tokenTimings
            self.timedUnitIndices = timedUnitIndices
            self.unalignedWords = unalignedWords
            self.alignmentError = alignmentError
        }
    }

    /// A run of one non-blank label on the CTC frame grid, `[start, end)`.
    struct LabelSpan: Equatable {
        let label: Int
        let start: Int
        let end: Int
    }

    // MARK: - Window alignment

    /// Time the words of one window.
    ///
    /// - Parameters:
    ///   - text: The window's transcript, used to split words when `units` is nil.
    ///   - units: The words to time, as upstream `_split_words` makes them:
    ///     for Japanese and Chinese one per decoder piece, otherwise the text
    ///     between `▁` word starts (`CoherePipeline.alignmentUnits`). When
    ///     nil, `text` is split on whitespace (per Han/kana character for
    ///     no-space text), an approximation of the tokenizer's pieces.
    ///   - wordTimestampLogits: Row-major `[numFrames, vocabSize]` logits of
    ///     the CTC head, at least `ceil(validMelFrames / 8)` rows.
    ///   - vocabSize: Classes per frame (14,965, blank last).
    ///   - validMelFrames: Valid 10 ms frames in the window.
    ///   - wordBoundaryLogits: Row-major `[validMelFrames, 2]` (start, end)
    ///     logits of the word boundary head; nil keeps the 80 ms CTC times.
    ///   - language: The named language; nil applies the upstream
    ///     Han/kana-majority guess for token-level timing.
    ///   - timeOffsetSeconds: Added to every time; the window's start on the
    ///     recording's clock, on the 10 ms grid.
    public static func alignWindow(
        text: String,
        units: [String]? = nil,
        wordTimestampLogits: [Float],
        vocabSize: Int,
        validMelFrames: Int,
        wordBoundaryLogits: [Float]? = nil,
        tokenizer: CohereAlignmentTokenizer,
        language: CohereAsrConfig.Language? = nil,
        timeOffsetSeconds: TimeInterval = 0,
        config: Config = Config()
    ) -> AlignmentResult {
        alignOwnedWindow(
            text: text, units: units, wordTimestampLogits: wordTimestampLogits, vocabSize: vocabSize,
            validMelFrames: validMelFrames, wordBoundaryLogits: wordBoundaryLogits, tokenizer: tokenizer,
            language: language, timeOffsetSeconds: timeOffsetSeconds, config: config)
    }

    // The pipeline owns its copy of the head output. Transfer that buffer to the
    // normalizer. The public entry point above keeps normal Array value semantics.
    // `silentFrames`: CTC frames in which every label but the blank is penalized. The head
    // scores some short words far above the blank in digital silence.
    static func alignOwnedWindow(
        text: String,
        units: [String]? = nil,
        wordTimestampLogits: consuming [Float],
        vocabSize: Int,
        validMelFrames: Int,
        wordBoundaryLogits: [Float]? = nil,
        tokenizer: CohereAlignmentTokenizer,
        language: CohereAsrConfig.Language? = nil,
        timeOffsetSeconds: TimeInterval = 0,
        silentFrames: [Bool] = [],
        config: Config = Config()
    ) -> AlignmentResult {
        guard validMelFrames > 0, vocabSize > 0 else {
            return AlignmentResult(wordTimings: [], tokenTimings: [])
        }
        let numFrames = (validMelFrames + config.subsamplingFactor - 1) / config.subsamplingFactor
        guard wordTimestampLogits.count >= numFrames * vocabSize else {
            return AlignmentResult(
                wordTimings: [], tokenTimings: [],
                alignmentError:
                    "Insufficient CTC logits: expected at least \(numFrames * vocabSize) floats, got \(wordTimestampLogits.count)."
            )
        }
        guard tokenizer.blankId >= 0, tokenizer.blankId < vocabSize else {
            return AlignmentResult(
                wordTimings: [], tokenTimings: [],
                alignmentError: "Blank id \(tokenizer.blankId) is outside the \(vocabSize) CTC classes.")
        }

        let noSpace = isNoSpaceText(text, language: language)
        let rawWords = units ?? splitWords(text, noSpace: noSpace)
        let mappedWords: [(word: String, labels: [Int])] = rawWords.map { ($0, tokenizer.encodeWord($0)) }
        let labels = mappedWords.flatMap(\.labels)
        guard !labels.isEmpty else {
            return AlignmentResult(wordTimings: [], tokenTimings: [])
        }
        guard labels.allSatisfy({ $0 >= 0 && $0 < vocabSize }) else {
            return AlignmentResult(
                wordTimings: [], tokenTimings: [], unalignedWords: unalignedWords(from: mappedWords),
                alignmentError: "A CTC label is outside the \(vocabSize) classes; tokenizer and head do not match.")
        }

        var repeats = 0
        for i in 0..<(labels.count - 1) where labels[i] == labels[i + 1] {
            repeats += 1
        }

        // A frame per label, plus one between adjacent repeats; for fast speech split each frame in two.
        // Silent frames are masked only while the words of the whole window fit into the other frames.
        let audibleFrames = numFrames - silentFrames.prefix(numFrames).count { $0 }
        let masksSilence = audibleFrames < numFrames && audibleFrames * 2 >= labels.count + repeats
        let usableFrames = masksSilence ? audibleFrames : numFrames
        let split: Int
        if usableFrames >= labels.count + repeats {
            split = 1
        } else if usableFrames * 2 >= labels.count + repeats {
            split = 2
        } else {
            return AlignmentResult(
                wordTimings: [], tokenTimings: [], unalignedWords: unalignedWords(from: mappedWords),
                alignmentError:
                    "\(numFrames) frames are too few for \(labels.count) CTC labels with \(repeats) adjacent repeats, even with each frame split in two."
            )
        }

        var logProbs = logSoftmaxRows(consume wordTimestampLogits, frames: numFrames, vocabSize: vocabSize)
        if masksSilence {
            for frame in 0..<min(numFrames, silentFrames.count) where silentFrames[frame] {
                let row = frame * vocabSize
                for label in 0..<vocabSize { logProbs[row + label] = silentFrameLabelLogProb }
                logProbs[row + tokenizer.blankId] = 0
            }
        }
        guard
            let aligned = forcedAlign(
                logProbs: logProbs, frames: numFrames * split, vocabSize: vocabSize, targets: labels,
                blankId: tokenizer.blankId, rowDivisor: split)
        else {
            return AlignmentResult(
                wordTimings: [], tokenTimings: [], unalignedWords: unalignedWords(from: mappedWords),
                alignmentError: "Forced alignment rejected \(labels.count) labels on \(numFrames * split) frames.")
        }
        let merged = mergeTokens(frameLabels: aligned.labels, blankId: tokenizer.blankId)
        guard merged.count == labels.count else {
            return AlignmentResult(
                wordTimings: [], tokenTimings: [], unalignedWords: unalignedWords(from: mappedWords),
                alignmentError: "Forced alignment produced \(merged.count) spans for \(labels.count) CTC labels.")
        }

        let step = config.subsamplingFactor / split
        struct WordSpan {
            let word: String
            let unitIndex: Int
            let startFrame: Int
            let endFrame: Int
            let confidence: Float
        }
        var wordSpans: [WordSpan] = []
        wordSpans.reserveCapacity(mappedWords.count)
        var cursor = 0
        for (unitIndex, mapped) in mappedWords.enumerated() {
            guard !mapped.labels.isEmpty else { continue }
            let first = merged[cursor]
            let last = merged[cursor + mapped.labels.count - 1]
            var scoreSum: Float = 0
            var scoreCount = 0
            for span in merged[cursor..<(cursor + mapped.labels.count)] {
                for t in span.start..<span.end {
                    scoreSum += aligned.scores[t]
                    scoreCount += 1
                }
            }
            cursor += mapped.labels.count
            let confidence = scoreCount > 0 ? exp(scoreSum / Float(scoreCount)) : 0
            wordSpans.append(
                WordSpan(
                    word: mapped.word, unitIndex: unitIndex, startFrame: first.start * step,
                    endFrame: last.end * step, confidence: confidence))
        }

        // The head's last frame can pass the end of the audio, and with split frames a word can start there.
        var finalSpans: [(start: Double, end: Double)] = wordSpans.map { span in
            (
                Double(min(span.startFrame, validMelFrames)) * config.hopDuration,
                Double(min(span.endFrame, validMelFrames)) * config.hopDuration
            )
        }
        var alignmentError: String?

        if let boundaryLogits = wordBoundaryLogits {
            if boundaryLogits.count < validMelFrames * 2 {
                alignmentError =
                    "Insufficient word boundary logits: expected \(validMelFrames * 2) floats, got \(boundaryLogits.count); the words keep the word timestamp head's times."
            } else {
                // Log-sigmoid scores of a word starting / ending at each frame, plus a repeated last position
                // where the last word can end.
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
                    finalSpans = refined.map { (Double($0.0) * config.hopDuration, Double($0.1) * config.hopDuration) }
                } else {
                    alignmentError =
                        "Infeasible word boundary placement: \(wordSpans.count) words in \(validMelFrames) spectrogram frames with `word_boundary_min_duration_frames=\(config.wordBoundaryMinDurationFrames)` and `word_boundary_window_frames=\(config.wordBoundaryWindowFrames)`; the words keep the word timestamp head's times."
                }
            }
        }

        var wordTimings: [WordTiming] = []
        var tokenTimings: [TokenTiming] = []
        var timedUnitIndices: [Int] = []
        wordTimings.reserveCapacity(finalSpans.count)
        tokenTimings.reserveCapacity(finalSpans.count)
        timedUnitIndices.reserveCapacity(finalSpans.count)
        for (span, times) in zip(wordSpans, finalSpans) {
            // Times are whole 10 ms frames: rounding only removes float noise.
            let start = timeOffsetSeconds + roundTo10ms(times.start)
            let end = timeOffsetSeconds + roundTo10ms(times.end)
            wordTimings.append(WordTiming(word: span.word, startTime: start, endTime: end))
            tokenTimings.append(
                TokenTiming(
                    token: CohereAlignmentTokenizer.defaultWordStartToken + span.word,
                    tokenId: -1,
                    startTime: start,
                    endTime: end,
                    confidence: span.confidence
                ))
            timedUnitIndices.append(span.unitIndex)
        }

        return AlignmentResult(
            wordTimings: wordTimings,
            tokenTimings: tokenTimings,
            timedUnitIndices: timedUnitIndices,
            unalignedWords: [],
            alignmentError: alignmentError
        )
    }

    /// Log-probability of every label but the blank in a silent frame.
    private static let silentFrameLabelLogProb: Float = -1_000

    // MARK: - CTC forced alignment

    /// Per-row `log_softmax` over `[frames, vocabSize]` Float32 logits.
    /// The head may include padding rows. Only normalize the live prefix.
    /// Keep the full-vocabulary denominator, including for confidence scores.
    static func logSoftmaxRows(_ logits: consuming [Float], frames: Int, vocabSize: Int) -> [Float] {
        let count = frames * vocabSize
        precondition(count <= logits.count)
        guard count > 0 else { return [] }
        if count < logits.count { logits.removeLast(logits.count - count) }

        var scratch = [Float](repeating: 0, count: vocabSize)
        var n = Int32(vocabSize)
        let length = vDSP_Length(vocabSize)
        logits.withUnsafeMutableBufferPointer { buffer in
            scratch.withUnsafeMutableBufferPointer { scratchBuf in
                guard let base = buffer.baseAddress, let scratchBase = scratchBuf.baseAddress else { return }
                for t in 0..<frames {
                    let row = base.advanced(by: t * vocabSize)
                    var rowMax: Float = -.infinity
                    vDSP_maxv(row, 1, &rowMax, length)
                    var negMax = -rowMax
                    vDSP_vsadd(row, 1, &negMax, row, 1, length)
                    vvexpf(scratchBase, row, &n)
                    var sumExp: Float = 0
                    vDSP_sve(scratchBase, 1, &sumExp, length)
                    var negLogSumExp = -log(sumExp)
                    vDSP_vsadd(row, 1, &negLogSumExp, row, 1, length)
                }
            }
        }
        return logits
    }

    /// `torchaudio.functional.forced_align` (its CPU kernel, in Float32):
    /// Viterbi over the `2L + 1` blank/label states with torchaudio's
    /// reachable-state window, its comparison order on ties (skip only when
    /// strictly best, else step only when strictly best, else stay) and its
    /// end rule (the last label unless the final blank is strictly better).
    ///
    /// - Parameters:
    ///   - logProbs: Row-major `[rows, vocabSize]` log-probabilities.
    ///   - frames: Alignment steps `T`; step `t` reads row `t / rowDivisor`,
    ///     so `rowDivisor: 2` is upstream's `repeat_interleave(2)` for fast speech.
    ///   - targets: Non-blank labels, all below `vocabSize`.
    /// - Returns: The label on each step and the log-probability of that
    ///   label there, or nil when `frames < targets.count + repeats` or an id
    ///   is out of range (where torchaudio raises).
    static func forcedAlign(
        logProbs: [Float],
        frames: Int,
        vocabSize: Int,
        targets: [Int],
        blankId: Int,
        rowDivisor: Int = 1
    ) -> (labels: [Int], scores: [Float])? {
        let numTargets = targets.count
        guard frames > 0, numTargets > 0, rowDivisor > 0, blankId >= 0, blankId < vocabSize else { return nil }
        guard targets.allSatisfy({ $0 >= 0 && $0 < vocabSize && $0 != blankId }) else { return nil }
        var repeats = 0
        for i in 0..<(numTargets - 1) where targets[i] == targets[i + 1] { repeats += 1 }
        guard frames >= numTargets + repeats else { return nil }
        guard logProbs.count >= ((frames - 1) / rowDivisor + 1) * vocabSize else { return nil }

        let numStates = 2 * numTargets + 1
        var stateLabel = [Int](repeating: blankId, count: numStates)
        for i in 0..<numTargets { stateLabel[2 * i + 1] = targets[i] }

        let negInf: Float = -.infinity
        var prev = [Float](repeating: negInf, count: numStates)
        var curr = [Float](repeating: negInf, count: numStates)
        // Backpointer delta in {0, 1, 2}: the previous state was s - delta.
        var backpointers = [UInt8](repeating: 0, count: frames * numStates)

        // The reachable states shrink at both ends so the path can still complete.
        var start = frames - (numTargets + repeats) > 0 ? 0 : 1
        var end = numStates == 1 ? 1 : 2
        logProbs.withUnsafeBufferPointer { lp in
            @inline(__always) func logProb(_ t: Int, _ label: Int) -> Float {
                lp[(t / rowDivisor) * vocabSize + label]
            }
            for s in start..<end { prev[s] = logProb(0, stateLabel[s]) }
            for t in 1..<max(frames, 1) {
                if frames - t <= numTargets + repeats {
                    if start % 2 == 1, targets[start / 2] != targets[start / 2 + 1] { start += 1 }
                    start += 1
                }
                if t <= numTargets + repeats {
                    if end % 2 == 0, end < 2 * numTargets, targets[end / 2 - 1] != targets[end / 2] { end += 1 }
                    end += 1
                }
                for s in 0..<numStates { curr[s] = negInf }
                let bpOffset = t * numStates
                var startLoop = start
                if start == 0 {
                    curr[0] = prev[0] + logProb(t, blankId)
                    backpointers[bpOffset] = 0
                    startLoop = 1
                }
                for s in startLoop..<end {
                    let label = stateLabel[s]
                    let x0 = prev[s]
                    let x1 = prev[s - 1]
                    var x2 = negInf
                    if s % 2 != 0, s != 1, targets[s / 2] != targets[s / 2 - 1] { x2 = prev[s - 2] }
                    let best: Float
                    let delta: UInt8
                    if x2 > x1, x2 > x0 {
                        best = x2
                        delta = 2
                    } else if x1 > x0, x1 > x2 {
                        best = x1
                        delta = 1
                    } else {
                        best = x0
                        delta = 0
                    }
                    curr[s] = best + logProb(t, label)
                    backpointers[bpOffset + s] = delta
                }
                swap(&prev, &curr)
            }
        }

        var state = numStates - 1
        if numStates >= 2, !(prev[numStates - 1] > prev[numStates - 2]) { state = numStates - 2 }
        var path = [Int](repeating: blankId, count: frames)
        var scores = [Float](repeating: 0, count: frames)
        for t in stride(from: frames - 1, through: 0, by: -1) {
            let label = stateLabel[state]
            path[t] = label
            scores[t] = logProbs[(t / rowDivisor) * vocabSize + label]
            if t > 0 { state -= Int(backpointers[t * numStates + state]) }
        }
        return (path, scores)
    }

    /// `torchaudio.functional.merge_tokens`: consecutive identical non-blank
    /// labels become one `[start, end)` span.
    static func mergeTokens(frameLabels: [Int], blankId: Int) -> [LabelSpan] {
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
            while j < count && frameLabels[j] == label { j += 1 }
            spans.append(LabelSpan(label: label, start: i, end: j))
            i = j
        }
        return spans
    }

    // MARK: - 10 ms word boundary refinement

    /// Upstream `_place_word_boundaries`: places `start_0 < end_0 <= start_1 <
    /// end_1 <= ...`, every word at least `minDuration` frames long and every
    /// boundary within `window` frames of its anchor, maximising the sum of
    /// the boundary scores minus `penalty` per frame of distance. Among equal
    /// running maxima the latest position wins. Nil when no placement fits.
    static func placeWordBoundaries(
        startScores: [Double],
        endScores: [Double],
        anchors: [(Double, Double)],
        window: Double,
        penalty: Double,
        minDuration: Int
    ) -> [(Int, Int)]? {
        if anchors.isEmpty { return [] }
        let numPositions = startScores.count
        guard numPositions > 0, endScores.count == numPositions else { return nil }
        let unreachable = -1e18

        var previousStart = 0
        var previousValues: [Double] = []
        var previousBest: [Double] = []
        var previousBestIndex: [Int] = []
        var backpointers: [(start: Int, index: [Int])?] = []
        backpointers.reserveCapacity(2 * anchors.count)

        for boundary in 0..<(2 * anchors.count) {
            let anchorPair = anchors[boundary / 2]
            let anchor = boundary % 2 == 0 ? anchorPair.0 : anchorPair.1
            let low = Int(max(0, floor(anchor - window)))
            let high = Int(min(Double(numPositions - 1), ceil(anchor + window)))
            if low > high { return nil }
            let count = high - low + 1
            let scoreSource = boundary % 2 == 0 ? startScores : endScores
            var scores = [Double](repeating: 0, count: count)
            for k in 0..<count {
                let position = low + k
                scores[k] = scoreSource[position] - penalty * abs(Double(position) - anchor)
            }

            var values: [Double]
            if previousValues.isEmpty {
                values = scores
                backpointers.append(nil)
            } else {
                // An end comes at least `minDuration` frames after its start, a start no earlier than the previous end.
                let gap = boundary % 2 == 1 ? minDuration : 0
                values = [Double](repeating: unreachable, count: count)
                var index = [Int](repeating: 0, count: count)
                let previousCount = previousValues.count
                for k in 0..<count {
                    let position = low + k
                    var latest = min(position - gap, previousStart + previousCount - 1) - previousStart
                    let reachable = latest >= 0
                    latest = max(latest, 0)
                    let best = reachable ? previousBest[latest] : unreachable
                    if best > unreachable / 2 {
                        values[k] = scores[k] + best
                    }
                    index[k] = reachable ? previousBestIndex[latest] : 0
                }
                backpointers.append((previousStart, index))
            }
            guard let maxValue = values.max(), maxValue >= unreachable / 2 else { return nil }
            previousStart = low
            previousValues = values
            previousBest = [Double](repeating: 0, count: count)
            previousBestIndex = [Int](repeating: 0, count: count)
            var running = -Double.infinity
            var runningIndex = 0
            for k in 0..<count {
                if values[k] >= running {
                    running = values[k]
                    runningIndex = k
                }
                previousBest[k] = running
                previousBestIndex[k] = runningIndex
            }
        }

        var bestK = 0
        var bestValue = -Double.infinity
        for (k, value) in previousValues.enumerated() where value > bestValue {
            bestValue = value
            bestK = k
        }
        var position = previousStart + bestK
        var path = [position]
        var windowStart = previousStart
        for boundary in stride(from: 2 * anchors.count - 1, to: 0, by: -1) {
            guard let bp = backpointers[boundary] else { return nil }
            position = bp.start + bp.index[position - windowStart]
            windowStart = bp.start
            path.append(position)
        }
        path.reverse()
        return (0..<anchors.count).map { (path[2 * $0], path[2 * $0 + 1]) }
    }

    // MARK: - Helpers

    /// Numerically stable `log(sigmoid(x))`.
    static func logSigmoid(_ x: Double) -> Double {
        x >= 0 ? -log1p(exp(-x)) : x - log1p(exp(x))
    }

    /// Whether to time per token rather than per space-separated word:
    /// Japanese and Chinese, or, with the language detected, text whose
    /// letters are mostly Han or kana (upstream `_is_chinese_or_japanese_script`).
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

    /// Fallback word split when the caller has no decoder pieces: whitespace
    /// for spaced text; one unit per Han/kana character, Latin runs kept
    /// whole, for no-space text (upstream times the tokenizer's pieces, which
    /// `CoherePipeline.alignmentUnits` derives from the decoded tokens).
    static func splitWords(_ text: String, noSpace: Bool) -> [String] {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }
        if noSpace {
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
