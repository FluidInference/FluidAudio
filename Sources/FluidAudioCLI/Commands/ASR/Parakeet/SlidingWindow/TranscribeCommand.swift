#if os(macOS)
@preconcurrency import AVFoundation
import CoreML
import FluidAudio
import Foundation

/// Thread-safe tracker for transcription updates and audio position
actor TranscriptionTracker {
    private var volatileUpdates: [String] = []
    private var confirmedUpdates: [String] = []
    private var currentAudioPosition: Double = 0.0
    private let startTime: Date
    private var latestUpdate: SlidingWindowTranscriptionUpdate?
    private var latestConfirmedUpdate: SlidingWindowTranscriptionUpdate?
    private var tokenTimingMap: [TokenKey: TokenTiming] = [:]

    init() {
        self.startTime = Date()
    }

    func addVolatileUpdate(_ text: String) {
        volatileUpdates.append(text)
    }

    func addConfirmedUpdate(_ text: String) {
        confirmedUpdates.append(text)
    }

    func updateAudioPosition(_ position: Double) {
        currentAudioPosition = position
    }

    func getCurrentAudioPosition() -> Double {
        return currentAudioPosition
    }

    func getElapsedProcessingTime() -> Double {
        return Date().timeIntervalSince(startTime)
    }

    func getVolatileCount() -> Int {
        return volatileUpdates.count
    }

    func getConfirmedCount() -> Int {
        return confirmedUpdates.count
    }

    func record(update: SlidingWindowTranscriptionUpdate) {
        latestUpdate = update

        if update.isConfirmed {
            latestConfirmedUpdate = update

            for timing in update.tokenTimings {
                let key = TokenKey(
                    tokenId: timing.tokenId,
                    startMilliseconds: Int((timing.startTime * 1000).rounded())
                )
                tokenTimingMap[key] = timing
            }
        }
    }

    func metadataSnapshot() -> (timings: [TokenTiming], isConfirmed: Bool)? {
        if !tokenTimingMap.isEmpty {
            let timings = tokenTimingMap.values.sorted { lhs, rhs in
                if lhs.startTime == rhs.startTime {
                    return lhs.tokenId < rhs.tokenId
                }
                return lhs.startTime < rhs.startTime
            }
            return (timings, true)
        }

        if let update = latestConfirmedUpdate ?? latestUpdate, !update.tokenTimings.isEmpty {
            let timings = update.tokenTimings.sorted { lhs, rhs in
                if lhs.startTime == rhs.startTime {
                    return lhs.tokenId < rhs.tokenId
                }
                return lhs.startTime < rhs.startTime
            }
            return (timings, update.isConfirmed)
        }

        return nil
    }

    func latestUpdateSnapshot() -> SlidingWindowTranscriptionUpdate? {
        latestConfirmedUpdate ?? latestUpdate
    }

    private struct TokenKey: Hashable {
        let tokenId: Int
        let startMilliseconds: Int
    }
}

/// Word-level timing information
struct WordTiming: Codable, Sendable {
    let word: String
    let startTime: TimeInterval
    let endTime: TimeInterval
    let confidence: Float
}

/// JSON output model for transcription results
struct TranscriptionJSONOutput: Codable {
    let audioFile: String
    let mode: String
    let modelVersion: String
    let text: String
    let durationSeconds: TimeInterval?
    let processingTimeSeconds: TimeInterval?
    let rtfx: Float?
    let confidence: Float?
    let wordTimings: [WordTiming]
    let timingsConfirmed: Bool?
}

/// `--vocab-report`: every candidate the batch vocabulary rescorer weighed for one file, as
/// `VocabularyRescorer.ctcTokenEvaluateCandidates` returns it, to see why a word was or was not replaced (#1193).
struct VocabularyReport: Encodable {
    /// One `VocabularyRescorer.CandidateEvidence`, under its own field names.
    struct Candidate: Encodable {
        let candidateID: Int
        let origin: String
        let basePhrase: String
        let canonicalTerm: String
        let matchedAlias: String?
        let similarity: Float
        let rawVocabularyCTCScore: Float?
        let rawOriginalCTCScore: Float?
        let effectiveBoost: Float?
        let wordRange: Range<Int>
        let tokenRange: Range<Int>?
        let baseTextUTF8Range: Range<Int>?
        let startTime: TimeInterval?
        let endTime: TimeInterval?
        let comparisonPassed: Bool
        let legacyOutcome: String
        let reason: String
    }

    let audioFile: String
    /// The transcript before rescoring.
    let baseText: String
    /// The words every `wordRange` indexes.
    let baseWords: [String]
    let rescoredText: String
    let cbw: Float
    let minSimilarity: Float
    let marginSeconds: Double
    let candidates: [Candidate]

    init(
        audioFile: String, evidence: VocabularyRescorer.CandidateEvidenceOutput, rescoredText: String,
        cbw: Float, minSimilarity: Float, marginSeconds: Double
    ) {
        self.audioFile = audioFile
        baseText = evidence.baseText
        baseWords = evidence.baseWords
        self.rescoredText = rescoredText
        self.cbw = cbw
        self.minSimilarity = minSimilarity
        self.marginSeconds = marginSeconds
        candidates = evidence.candidates.map {
            Candidate(
                candidateID: $0.candidateID, origin: $0.origin.rawValue, basePhrase: $0.basePhrase,
                canonicalTerm: $0.canonicalTerm, matchedAlias: $0.matchedAlias, similarity: $0.similarity,
                rawVocabularyCTCScore: $0.rawVocabularyCTCScore, rawOriginalCTCScore: $0.rawOriginalCTCScore,
                effectiveBoost: $0.effectiveBoost, wordRange: $0.wordRange, tokenRange: $0.tokenRange,
                baseTextUTF8Range: $0.baseTextUTF8Range, startTime: $0.startTime, endTime: $0.endTime,
                comparisonPassed: $0.comparisonPassed, legacyOutcome: $0.legacyOutcome.rawValue, reason: $0.reason)
        }
    }
}

/// Helper to merge tokens into word-level timings
///
/// This merger assumes that the ASR tokenizer produces subword tokens where:
/// - Tokens starting with whitespace (space, newline, tab) indicate word boundaries
/// - Multiple consecutive tokens without leading whitespace form a single word
/// - This pattern is typical for BPE (Byte Pair Encoding) tokenizers like SentencePiece
enum WordTimingMerger {
    /// Merge token timings into word-level timings by detecting word boundaries
    ///
    /// - Parameter tokenTimings: Array of token-level timing information from the ASR model
    /// - Returns: Array of word-level timing information with merged tokens
    ///
    /// Example: Tokens `[" H", "ello", " wor", "ld"]` → Words `["Hello", "world"]`
    static func mergeTokensIntoWords(_ tokenTimings: [TokenTiming]) -> [WordTiming] {
        guard !tokenTimings.isEmpty else { return [] }

        var wordTimings: [WordTiming] = []
        var currentWord = ""
        var currentStartTime: TimeInterval?
        var currentEndTime: TimeInterval = 0
        var currentConfidences: [Float] = []

        for timing in tokenTimings {
            let token = timing.token

            // Check if token starts with whitespace (indicates new word boundary)
            if token.hasPrefix(" ") || token.hasPrefix("\n") || token.hasPrefix("\t") {
                // Finish previous word if exists
                if !currentWord.isEmpty, let startTime = currentStartTime {
                    wordTimings.append(
                        WordTiming(
                            word: currentWord,
                            startTime: startTime,
                            endTime: currentEndTime,
                            confidence: averageConfidence(currentConfidences)
                        ))
                }

                // Start new word (trim leading whitespace)
                currentWord = token.trimmingCharacters(in: .whitespacesAndNewlines)
                currentStartTime = timing.startTime
                currentEndTime = timing.endTime
                currentConfidences = [timing.confidence]
            } else {
                // Continue current word or start first word if no whitespace prefix
                if currentStartTime == nil {
                    currentStartTime = timing.startTime
                }
                currentWord += token
                currentEndTime = timing.endTime
                currentConfidences.append(timing.confidence)
            }
        }

        // Add final word
        if !currentWord.isEmpty, let startTime = currentStartTime {
            wordTimings.append(
                WordTiming(
                    word: currentWord,
                    startTime: startTime,
                    endTime: currentEndTime,
                    confidence: averageConfidence(currentConfidences)
                ))
        }

        return wordTimings
    }

    /// Calculate average confidence from an array of confidence scores
    /// - Parameter confidences: Array of confidence values
    /// - Returns: Average confidence, or 0.0 if array is empty
    private static func averageConfidence(_ confidences: [Float]) -> Float {
        confidences.isEmpty ? 0.0 : confidences.reduce(0, +) / Float(confidences.count)
    }
}

/// Command to transcribe audio files using batch, streaming, or parakeet-variant mode
enum TranscribeCommand {
    private static let logger = AppLogger(category: "Transcribe")

    // MARK: - Argument Parsing

    struct ParsedArgs {
        var showMetadata = false
        var wordTimestamps = false
        var outputJsonPath: String?
        var modelVersion: AsrModelVersion = .v3
        /// `--model-version unified`: Parakeet Unified 0.6B (English, punctuation and capitalization) through
        /// `UnifiedAsrManager`, which is not an `AsrModelVersion`.
        var unified = false
        /// `--model-version nemotron-unified`: nemotron-labs-unified-asr-0.6b (25 European languages) through the
        /// same `UnifiedAsrManager`, with the language prompt from `--unified-language` (default `auto`).
        var nemotronUnifiedLanguage: NemotronUnifiedLanguage?
        /// `--unified-precision`: Unified encoder precision. nemotron-unified defaults to fp16 (int8 lost accuracy on
        /// French in the conversion's FLEURS check); English unified keeps its int8 default.
        var unifiedPrecision: UnifiedEncoderPrecision?
        var modelDir: String?
        var localModelDir: String?
        var customVocabPath: String?
        /// `--files-from <path>`: one audio path per line, `#` comments and blanks skipped.
        var filesFromPath: String?
        /// `--concurrency <n>`: transcribe this many files at once, sharing one set of models.
        var concurrency: Int = 1
        var parakeetVariant: StreamingModelVariant?
        var language: Language?
        var encoderPrecision: ParakeetEncoderPrecision = .int8
        var encoderComputeUnits: MLComputeUnits?  // nil = library default (ANE)
        var melChunkContext: Bool? = nil
        var dualDecodeArbitration = false
        var seamGapRepair = true
        var seamGapRepairMinGapSeconds: Double? = nil
        var seamTimingRealignment = true
        var streamingMode = false

        // Streaming mode (SlidingWindowAsrConfig)
        var chunkSeconds: TimeInterval = 11.0
        var hypothesisChunkSeconds: TimeInterval = 1.0
        var leftContextSeconds: TimeInterval = 2.0
        var rightContextSeconds: TimeInterval = 2.0
        var minConfirmationContext: TimeInterval = 10.0
        var confirmationThreshold: Double = 0.80

        // Parakeet variant mode
        var variantChunkSeconds: TimeInterval = 1.0

        // Vocabulary boosting overrides (optional; nil = auto from vocab size)
        var vocabMinSimilarity: Float?
        var vocabCbw: Float?
        var vocabMargin: Double?
        // #702 opt-in short-term over-fire controls (nil = library default = disabled).
        var vocabShortTermTaperPivot: Int?
        var vocabSpotterMinSim: Float?
        var vocabSpotterMinSimMulti: Float?
        // #724: disable the acoustic spotter-rescue pass (pre-#634 behavior).
        var vocabDisableSpotterRescue: Bool = false
        /// `--vocab-report <path>`: write each file's rescoring candidates as a `VocabularyReport` (#1193).
        var vocabReportPath: String?

        func batchRescoreParameters(
            for vocabulary: CustomVocabularyContext
        ) -> (
            cbw: Float, minSimilarity: Float, marginSeconds: Double
        ) {
            VocabularyBoostingSession.rescoreParameters(
                .init(
                    cbw: vocabCbw, minSimilarity: vocabMinSimilarity,
                    marginSeconds: vocabMargin ?? ContextBiasingConstants.defaultMarginSeconds),
                sizeConfig: ContextBiasingConstants.rescorerConfig(forVocabSize: vocabulary.terms.count),
                vocabularyFloor: vocabulary.minSimilarity)
        }
    }

    private static func parseArguments(_ args: [String]) -> ParsedArgs? {
        var parsed = ParsedArgs()
        var i = 0

        while i < args.count {
            switch args[i] {
            case "--streaming":
                parsed.streamingMode = true
            case "--metadata":
                parsed.showMetadata = true
            case "--word-timestamps":
                parsed.wordTimestamps = true
            case "--encoder-compute-units":
                guard i + 1 < args.count else {
                    fputs("ERROR: --encoder-compute-units needs a value: 'ane', 'gpu', 'cpu', or 'all'\n", stderr)
                    fflush(stderr)
                    return nil
                }
                do {
                    switch args[i + 1].lowercased() {
                    case "ane", "cpuandneuralengine", "neural-engine":
                        parsed.encoderComputeUnits = .cpuAndNeuralEngine
                    case "gpu", "cpuandgpu":
                        parsed.encoderComputeUnits = .cpuAndGPU
                    case "cpu", "cpuonly":
                        parsed.encoderComputeUnits = .cpuOnly
                    case "all":
                        parsed.encoderComputeUnits = .all
                    default:
                        fputs(
                            "ERROR: Invalid --encoder-compute-units: \(args[i + 1]). Use 'ane', 'gpu', 'cpu', or 'all'\n",
                            stderr)
                        fflush(stderr)
                        return nil
                    }
                    i += 1
                }
            case "--output-json":
                if i + 1 < args.count {
                    parsed.outputJsonPath = args[i + 1]
                    i += 1
                }
            case "--model-version":
                if i + 1 < args.count {
                    switch args[i + 1].lowercased() {
                    case "v2", "2":
                        parsed.modelVersion = .v2
                    case "v3", "3":
                        parsed.modelVersion = .v3
                    case "redux":
                        parsed.modelVersion = .redux
                    case "ultra":
                        parsed.modelVersion = .ultra
                    case "phonon2", "phonon-2":
                        parsed.modelVersion = .phonon2
                    case "phonon25", "phonon-2.5":
                        parsed.modelVersion = .phonon25
                    case "bark3", "bark-3", "bark":
                        parsed.modelVersion = .bark3
                    case "bark3-clean", "bark-3-clean", "bark-clean":
                        parsed.modelVersion = .bark3Clean
                    case "tdt-ctc-110m", "110m":
                        parsed.modelVersion = .tdtCtc110m
                    case "tdt-ja", "ja":
                        parsed.modelVersion = .tdtJa
                    case "unified":
                        parsed.unified = true
                    case "nemotron-unified":
                        parsed.unified = true
                        if parsed.nemotronUnifiedLanguage == nil { parsed.nemotronUnifiedLanguage = .auto }
                    default:
                        fputs(
                            "ERROR: Invalid model version: \(args[i + 1]). Use 'v2', 'v3', 'redux', 'ultra', 'phonon2', 'phonon25', 'bark3', 'bark3-clean', 'tdt-ctc-110m', 'tdt-ja', 'unified' or 'nemotron-unified'\n",
                            stderr)
                        fflush(stderr)
                        return nil
                    }
                    i += 1
                }
            case "--unified-language":
                guard i + 1 < args.count, let lang = NemotronUnifiedLanguage(rawValue: args[i + 1].lowercased()) else {
                    let valid = NemotronUnifiedLanguage.allCases.map(\.rawValue).joined(separator: ", ")
                    fputs("ERROR: --unified-language must be one of: \(valid)\n", stderr)
                    return nil
                }
                parsed.nemotronUnifiedLanguage = lang
                i += 1
            case "--unified-precision":
                guard i + 1 < args.count, let precision = UnifiedEncoderPrecision(rawValue: args[i + 1].lowercased())
                else {
                    fputs("ERROR: --unified-precision must be int8 or fp16\n", stderr)
                    return nil
                }
                parsed.unifiedPrecision = precision
                i += 1
            case "--local-model-dir":
                guard i + 1 < args.count else {
                    fputs("ERROR: --local-model-dir requires a directory\n", stderr)
                    return nil
                }
                parsed.localModelDir = args[i + 1]
                i += 1
            case "--model-dir":
                if i + 1 < args.count {
                    parsed.modelDir = args[i + 1]
                    i += 1
                }
            case "--concurrency":
                if i + 1 < args.count, let n = Int(args[i + 1]), n > 0 {
                    parsed.concurrency = min(n, 32)
                    i += 1
                }
            case "--files-from":
                if i + 1 < args.count {
                    parsed.filesFromPath = args[i + 1]
                    i += 1
                }
            case "--custom-vocab":
                if i + 1 < args.count {
                    parsed.customVocabPath = args[i + 1]
                    i += 1
                }
            case "--parakeet-variant":
                if i + 1 < args.count {
                    guard let variant = StreamingModelVariant(rawValue: args[i + 1]) else {
                        let validVariants = StreamingModelVariant.allCases.map(\.rawValue).joined(separator: ", ")
                        fputs("ERROR: Unknown variant: \(args[i + 1]). Valid: \(validVariants)\n", stderr)
                        fflush(stderr)
                        return nil
                    }
                    parsed.parakeetVariant = variant
                    i += 1
                }
            case "--language":
                if i + 1 < args.count {
                    guard let lang = Language(rawValue: args[i + 1].lowercased()) else {
                        let valid = Language.allCases.map(\.rawValue).joined(separator: ", ")
                        fputs("ERROR: Unknown language: \(args[i + 1]). Valid: \(valid)\n", stderr)
                        fflush(stderr)
                        return nil
                    }
                    parsed.language = lang
                    i += 1
                }
            case "--encoder-precision":
                if i + 1 < args.count {
                    guard let precision = ParakeetEncoderPrecision(rawValue: args[i + 1].lowercased()) else {
                        let valid = ParakeetEncoderPrecision.allCases.map(\.rawValue).joined(separator: ", ")
                        fputs("ERROR: Unknown encoder precision: \(args[i + 1]). Valid: \(valid)\n", stderr)
                        fflush(stderr)
                        return nil
                    }
                    parsed.encoderPrecision = precision
                    i += 1
                }
            case "--no-mel-context":
                parsed.melChunkContext = false
            case "--mel-context":
                parsed.melChunkContext = true
            case "--dual-decode-arbitration":
                parsed.dualDecodeArbitration = true
            case "--no-seam-gap-repair":
                parsed.seamGapRepair = false
            case "--seam-gap-min":
                if i + 1 < args.count {
                    parsed.seamGapRepairMinGapSeconds = Double(args[i + 1])
                    i += 1
                }
            case "--no-seam-timing-realignment":
                parsed.seamTimingRealignment = false

            // Streaming mode config
            case "--chunk-seconds":
                if i + 1 < args.count {
                    parsed.chunkSeconds = TimeInterval(args[i + 1]) ?? 11.0
                    i += 1
                }
            case "--hypothesis-chunk-seconds":
                if i + 1 < args.count {
                    parsed.hypothesisChunkSeconds = TimeInterval(args[i + 1]) ?? 1.0
                    i += 1
                }
            case "--left-context-seconds":
                if i + 1 < args.count {
                    parsed.leftContextSeconds = TimeInterval(args[i + 1]) ?? 2.0
                    i += 1
                }
            case "--right-context-seconds":
                if i + 1 < args.count {
                    parsed.rightContextSeconds = TimeInterval(args[i + 1]) ?? 2.0
                    i += 1
                }
            case "--min-confirmation-context":
                if i + 1 < args.count {
                    parsed.minConfirmationContext = TimeInterval(args[i + 1]) ?? 10.0
                    i += 1
                }
            case "--confirmation-threshold":
                if i + 1 < args.count {
                    parsed.confirmationThreshold = Double(args[i + 1]) ?? 0.80
                    i += 1
                }

            // Parakeet variant mode config
            case "--variant-chunk-seconds":
                if i + 1 < args.count {
                    parsed.variantChunkSeconds = TimeInterval(args[i + 1]) ?? 1.0
                    i += 1
                }

            // Vocabulary boosting overrides
            case "--vocab-min-similarity":
                if i + 1 < args.count {
                    parsed.vocabMinSimilarity = Float(args[i + 1])
                    i += 1
                }
            case "--vocab-cbw":
                if i + 1 < args.count {
                    parsed.vocabCbw = Float(args[i + 1])
                    i += 1
                }
            case "--vocab-margin":
                if i + 1 < args.count {
                    parsed.vocabMargin = Double(args[i + 1])
                    i += 1
                }
            case "--vocab-short-term-taper-pivot":
                if i + 1 < args.count {
                    parsed.vocabShortTermTaperPivot = Int(args[i + 1])
                    i += 1
                }
            case "--vocab-spotter-min-sim":
                if i + 1 < args.count {
                    parsed.vocabSpotterMinSim = Float(args[i + 1])
                    i += 1
                }
            case "--vocab-spotter-min-sim-multi":
                if i + 1 < args.count {
                    parsed.vocabSpotterMinSimMulti = Float(args[i + 1])
                    i += 1
                }
            case "--vocab-disable-spotter-rescue":
                parsed.vocabDisableSpotterRescue = true
            case "--vocab-report":
                if i + 1 < args.count {
                    parsed.vocabReportPath = args[i + 1]
                    i += 1
                }

            default:
                fputs("WARNING: Unknown option: \(args[i])\n", stderr)
                fflush(stderr)
            }
            i += 1
        }

        guard parsed.localModelDir == nil || (parsed.modelDir == nil && parsed.parakeetVariant == nil) else {
            fputs("ERROR: --local-model-dir cannot be combined with --model-dir or --parakeet-variant\n", stderr)
            return nil
        }
        return parsed
    }

    // MARK: - Run Dispatcher

    static func run(arguments: [String]) async {
        if arguments.contains("--help") || arguments.contains("-h") {
            printUsage()
            exit(0)
        }

        guard let audioFile = arguments.first, !audioFile.isEmpty else {
            fputs("ERROR: No audio file specified\n", stderr)
            fflush(stderr)
            logger.error("No audio file specified")
            printUsage()
            exit(1)
        }

        guard let parsed = parseArguments(Array(arguments.dropFirst())) else {
            exit(1)
        }

        // One model load, many files. Transcribing a folder used to mean one process per file, and the
        // model load — a few hundred milliseconds against a voice note of one or two seconds — was most
        // of the work. `--files-from` keeps the manager alive across the list.
        let audioFiles: [String]
        do {
            audioFiles = try loadFileList(primary: audioFile, from: parsed.filesFromPath)
        } catch {
            fputs(
                "ERROR: cannot read --files-from \(parsed.filesFromPath ?? ""): \(error.localizedDescription)\n", stderr
            )
            exit(1)
        }

        if parsed.vocabReportPath != nil,
            parsed.customVocabPath == nil || parsed.unified || parsed.parakeetVariant != nil || parsed.streamingMode
        {
            logger.warning("--vocab-report needs --custom-vocab in batch mode; no report will be written")
        }

        if parsed.unified {
            logger.info("Using Parakeet Unified (batch) with token timings\n")
            await runUnified(audioFile: audioFile, args: parsed)
        } else if let variant = parsed.parakeetVariant {
            logger.info("Using \(variant.displayName) via StreamingAsrManager protocol.\n")
            await runWithVariant(audioFile: audioFile, args: parsed)
        } else if parsed.streamingMode {
            logger.info("Streaming mode enabled: simulating real-time audio with 1-second chunks.\n")
            await runStreaming(audioFile: audioFile, args: parsed)
        } else {
            logger.info("Using batch mode with direct processing\n")
            await runBatch(audioFiles: audioFiles, args: parsed)
        }
    }

    // MARK: - Unified Mode

    /// Batch transcription with Parakeet Unified, written through the same text, `--output-json`,
    /// `--word-timestamps` and `--metadata` paths as the TDT models, so word timings are available to callers
    /// that need them (aligning with diarization, seeking).
    private static func runUnified(audioFile: String, args: ParsedArgs) async {
        // UnifiedAsrManager loads and places its own models, so these options do not apply to it.
        var ignored: [String] = []
        if args.modelDir != nil { ignored.append("--model-dir") }
        if args.localModelDir != nil { ignored.append("--local-model-dir") }
        if args.customVocabPath != nil { ignored.append("--custom-vocab") }
        if args.parakeetVariant != nil { ignored.append("--parakeet-variant") }
        if args.language != nil { ignored.append("--language") }
        if args.encoderPrecision != .int8 { ignored.append("--encoder-precision (use --unified-precision)") }
        if args.encoderComputeUnits != nil { ignored.append("--encoder-compute-units") }
        if args.streamingMode { ignored.append("--streaming") }
        if !ignored.isEmpty {
            logger.warning("\(ignored.joined(separator: ", ")) not supported with --model-version unified; ignoring")
        }

        do {
            let samples = try AudioConverter().resampleAudioFile(path: audioFile)
            let duration = Double(samples.count) / 16000.0
            let manager: UnifiedAsrManager
            if let language = args.nemotronUnifiedLanguage {
                manager = UnifiedAsrManager(
                    config: UnifiedConfig(family: .nemotronMultilingual(language)),
                    encoderPrecision: args.unifiedPrecision ?? .fp16)
            } else {
                manager = UnifiedAsrManager(encoderPrecision: args.unifiedPrecision ?? .int8)
            }
            try await manager.loadModels()
            let start = Date()
            let result = try await manager.transcribeWithTimings(samples)
            let processingTime = Date().timeIntervalSince(start)
            let rtfx = processingTime > 0 ? Float(duration / processingTime) : 0
            let confidence =
                result.tokenTimings.isEmpty
                ? Float(0) : result.tokenTimings.map(\.confidence).reduce(0, +) / Float(result.tokenTimings.count)
            let wordTimings = WordTimingMerger.mergeTokensIntoWords(result.tokenTimings)

            logger.info(String(repeating: "=", count: 50))
            logger.info("UNIFIED TRANSCRIPTION RESULTS")
            logger.info(String(repeating: "=", count: 50))
            logger.info("Final transcription:")
            print(result.text)

            if let outputJsonPath = args.outputJsonPath {
                let output = TranscriptionJSONOutput(
                    audioFile: audioFile,
                    mode: "batch",
                    modelVersion: "unified",
                    text: result.text,
                    durationSeconds: duration,
                    processingTimeSeconds: processingTime,
                    rtfx: rtfx,
                    confidence: confidence,
                    wordTimings: wordTimings,
                    timingsConfirmed: nil
                )
                try writeJsonOutput(output, to: outputJsonPath)
                logger.info("💾 JSON results saved to: \(outputJsonPath)")
            }

            if args.wordTimestamps {
                logger.info("\nWord-level timestamps:")
                for (index, word) in wordTimings.enumerated() {
                    logger.info(
                        "  [\(index)] \(String(format: "%.3f", word.startTime))s - \(String(format: "%.3f", word.endTime))s: \"\(word.word)\" (conf: \(String(format: "%.3f", word.confidence)))"
                    )
                }
            }

            if args.showMetadata {
                logger.info("Metadata:")
                logger.info("  Confidence: \(String(format: "%.3f", confidence))")
                logger.info("  Duration: \(String(format: "%.3f", duration))s")
                logger.info(
                    "  Processing time: \(String(format: "%.3f", processingTime))s (\(String(format: "%.1f", rtfx))x)")
            }
        } catch {
            logger.error("Unified transcription failed: \(error)")
            fputs("ERROR: Unified transcription failed: \(error)\n", stderr)
            exit(1)
        }
    }

    // MARK: - Batch Mode

    /// One place for the local-dir / model-dir / download choice and the encoder options, shared by the batch
    /// and streaming paths.
    private static func loadModels(_ args: ParsedArgs) async throws -> AsrModels {
        if let localModelDir = args.localModelDir {
            return try AsrModels.loadLocal(
                from: URL(fileURLWithPath: localModelDir), version: args.modelVersion,
                encoderPrecision: args.encoderPrecision, encoderComputeUnits: args.encoderComputeUnits)
        }
        if let modelDir = args.modelDir {
            return try await AsrModels.load(
                from: URL(fileURLWithPath: modelDir), version: args.modelVersion,
                encoderPrecision: args.encoderPrecision, encoderComputeUnits: args.encoderComputeUnits)
        }
        return try await AsrModels.downloadAndLoad(
            version: args.modelVersion, encoderPrecision: args.encoderPrecision,
            encoderComputeUnits: args.encoderComputeUnits)
    }

    /// `--files-from` list plus the positional file, in that order, de-duplicated by absolute path.
    ///
    /// Throws when a manifest was asked for and cannot be read: a batch that quietly falls back to the
    /// single positional file looks like a successful run that transcribed one file.
    private static func loadFileList(primary: String, from manifest: String?) throws -> [String] {
        var files = [primary]
        if let manifest {
            let text = try String(contentsOfFile: manifest, encoding: .utf8)
            // `split(separator: "\n")` would treat CRLF as one character and return a single entry:
            // a manifest written on Windows would then name one absurd path. `isNewline` handles both.
            for raw in text.split(whereSeparator: \.isNewline) {
                let line = raw.trimmingCharacters(in: .whitespaces.union(.init(charactersIn: "\u{feff}")))
                if line.isEmpty || line.hasPrefix("#") { continue }
                files.append(line)
            }
        }
        var seen = Set<String>()
        return files.filter { seen.insert(URL(fileURLWithPath: $0).standardizedFileURL.path).inserted }
    }

    /// Where each result is written, decided up front so a collision is an error and not a silent overwrite.
    ///
    /// Two inputs with the same stem (`alice/meeting.wav`, `bob/meeting.wav`, or `meeting.wav` beside
    /// `meeting.mp3`) would otherwise write one file and keep whichever finished last.
    private static func outputTargets(for files: [String], base: String?, count: Int) throws -> [String]? {
        guard let base, count > 1 else { return nil }
        var seen = Set<String>()
        var targets: [String] = []
        for file in files {
            let name = URL(fileURLWithPath: file).deletingPathExtension().lastPathComponent
            var target = URL(fileURLWithPath: base, isDirectory: true)
                .appendingPathComponent(name).appendingPathExtension("json").path
            // Same stem, different file: keep both by disambiguating with the extension, then a counter.
            if !seen.insert(target.lowercased()).inserted {
                let ext = URL(fileURLWithPath: file).pathExtension
                target =
                    URL(fileURLWithPath: base, isDirectory: true)
                    .appendingPathComponent("\(name)-\(ext.isEmpty ? "audio" : ext)")
                    .appendingPathExtension("json").path
                var n = 2
                while !seen.insert(target.lowercased()).inserted {
                    target =
                        URL(fileURLWithPath: base, isDirectory: true)
                        .appendingPathComponent("\(name)-\(ext)-\(n)").appendingPathExtension("json").path
                    n += 1
                }
            }
            targets.append(target)
        }
        return targets
    }

    private static func runBatch(
        audioFiles: [String], args: ParsedArgs
    ) async {
        do {
            let models = try await loadModels(args)
            let tdtConfig = TdtConfig(blankId: args.modelVersion.blankId)
            let asrConfig = ASRConfig(
                tdtConfig: tdtConfig,
                encoderHiddenSize: args.modelVersion.encoderHiddenSize,
                melChunkContext: args.melChunkContext,
                dualDecodeArbitration: args.dualDecodeArbitration,
                seamGapRepair: args.seamGapRepair,
                seamGapRepairMinGapSeconds: args.seamGapRepairMinGapSeconds
                    ?? ASRConfig.default.seamGapRepairMinGapSeconds,
                seamTimingRealignment: args.seamTimingRealignment
            )
            // One `ASREncoder` load, N managers. The models are the expensive, shared part; a manager is a
            // decoder state and a few references, so a handful of them costs nothing and lets the files
            // in a list be transcribed at the same time.
            let workers = max(1, min(args.concurrency, audioFiles.count))
            var managers: [AsrManager] = []
            for _ in 0..<workers {
                let manager = AsrManager(config: asrConfig)
                try await manager.loadModels(models)
                managers.append(manager)
            }
            logger.info("ASR Manager initialized successfully (\(workers) concurrent)")
            let box = AsrModelsBox(models: models)
            // Decided before any work: a collision found halfway through a batch is a batch already half
            // overwritten.
            let targets = try outputTargets(for: audioFiles, base: args.outputJsonPath, count: audioFiles.count)
            if let targets, audioFiles.count > 1, let base = args.outputJsonPath {
                try? FileManager.default.createDirectory(
                    at: URL(fileURLWithPath: base, isDirectory: true), withIntermediateDirectories: true)
                for target in targets { logger.info("→ \(target)") }
            }
            let reportTargets = try outputTargets(
                for: audioFiles, base: args.vocabReportPath, count: audioFiles.count)
            if reportTargets != nil, let base = args.vocabReportPath {
                try? FileManager.default.createDirectory(
                    at: URL(fileURLWithPath: base, isDirectory: true), withIntermediateDirectories: true)
            }

            if workers == 1 {
                for (offset, audioFile) in audioFiles.enumerated() {
                    if audioFiles.count > 1 {
                        logger.info("[\(offset + 1)/\(audioFiles.count)] \(audioFile)")
                    }
                    await transcribeOne(
                        audioFile: audioFile, box: box, asrManager: managers[0], args: args,
                        of: audioFiles.count, jsonTarget: targets?[offset], reportTarget: reportTargets?[offset])
                }
            } else {
                // One task per manager, each with a fixed slice: no hand-off, no shared queue, so a
                // manager is never used by two tasks at once. Files are dealt round-robin so the slices
                // carry a similar mix of lengths — a slice of only long notes would set the wall time.
                var slices = Array(repeating: [(Int, String)](), count: workers)
                for (offset, file) in audioFiles.enumerated() {
                    slices[offset % workers].append((offset, file))
                }
                await withTaskGroup(of: Void.self) { group in
                    for (slot, slice) in slices.enumerated() where !slice.isEmpty {
                        let manager = managers[slot]
                        group.addTask {
                            for (offset, file) in slice {
                                await transcribeOne(
                                    audioFile: file, box: box, asrManager: manager, args: args,
                                    of: audioFiles.count, jsonTarget: targets?[offset],
                                    reportTarget: reportTargets?[offset])
                            }
                        }
                    }
                    await group.waitForAll()
                }
            }

            for manager in managers {
                await manager.cleanup()
            }

        } catch {
            logger.error("Batch transcription failed: \(error)")
        }
    }

    /// The loaded CoreML bundle, carried across task boundaries.
    ///
    /// `AsrModels` holds CoreML model handles that are read-only once loaded, so sharing them is safe even
    /// though the type does not say so; this box is the promise, made once, in one place.
    private struct AsrModelsBox: @unchecked Sendable {
        let models: AsrModels
    }

    /// One file, with the manager already loaded. Split out so a list costs one model load rather than N.
    private static func transcribeOne(
        audioFile: String, box: AsrModelsBox, asrManager: AsrManager, args: ParsedArgs, of total: Int,
        jsonTarget: String? = nil, reportTarget: String? = nil
    ) async {
        do {
            // Assigning the already-loaded models back onto the manager is a handful of references, not
            // a reload: the CoreML models stay in memory. Without it the second file fails
            // `notInitialized`, because the manager drops its references after a transcription.
            try await asrManager.loadModels(box.models)
            let audioFileURL = URL(fileURLWithPath: audioFile)
            logger.info("Transcribing file: \(audioFileURL) ...")
            var decoderState = TdtDecoderState.make(decoderLayers: await asrManager.decoderLayerCount)
            let startTime = Date()

            let customVocabularySamples: [Float]?
            var result: ASRResult
            if args.customVocabPath != nil {
                let samples = try AudioConverter().resampleAudioFile(audioFileURL)
                customVocabularySamples = samples
                result = try await asrManager.transcribe(
                    samples,
                    decoderState: &decoderState,
                    language: args.language
                )
            } else {
                customVocabularySamples = nil
                result = try await asrManager.transcribe(
                    audioFileURL, decoderState: &decoderState, language: args.language)
            }
            let processingTime = Date().timeIntervalSince(startTime)
            let duration = result.duration
            logger.info("Processed \(String(format: "%.2f", duration))s of audio\n")

            // Apply vocabulary rescoring if custom vocab is provided
            if let vocabPath = args.customVocabPath, let samples = customVocabularySamples {
                logger.info("Applying vocabulary boosting from: \(vocabPath)")

                let (customVocab, ctcModels) = try await CustomVocabularyContext.loadWithCtcTokens(from: vocabPath)
                logger.info("Loaded \(customVocab.terms.count) vocabulary terms")

                let blankId = ctcModels.vocabulary.count
                let spotter = CtcKeywordSpotter(models: ctcModels, blankId: blankId)

                let spotResult = try await spotter.spotKeywordsWithLogProbs(
                    audioSamples: samples,
                    customVocabulary: customVocab,
                    minScore: nil
                )

                let logProbs = spotResult.logProbs
                if let tokenTimings = result.tokenTimings, !tokenTimings.isEmpty, !logProbs.isEmpty {
                    let ctcModelDir = CtcModels.defaultCacheDirectory(for: ctcModels.variant)

                    let rescorerConfig = makeRescorerConfig(args)

                    let rescorer = try await VocabularyRescorer.create(
                        spotter: spotter,
                        vocabulary: customVocab,
                        config: rescorerConfig,
                        ctcModelDirectory: ctcModelDir
                    )

                    let (cbw, minSimilarity, marginSeconds) = args.batchRescoreParameters(for: customVocab)
                    let rescoreOutput = rescorer.ctcTokenRescore(
                        transcript: result.text,
                        tokenTimings: tokenTimings,
                        logProbs: logProbs,
                        frameDuration: spotResult.frameDuration,
                        cbw: cbw,
                        marginSeconds: marginSeconds,
                        minSimilarity: minSimilarity
                    )

                    if let reportPath = total > 1 ? reportTarget : args.vocabReportPath {
                        // The same inputs as the rescoring above, so the report explains its replacements.
                        let evidence = rescorer.ctcTokenEvaluateCandidates(
                            transcript: result.text,
                            tokenTimings: tokenTimings,
                            logProbs: logProbs,
                            frameDuration: spotResult.frameDuration,
                            cbw: cbw,
                            marginSeconds: marginSeconds,
                            minSimilarity: minSimilarity
                        )
                        // A debugging aid: failing to write it must not cost the transcript.
                        do {
                            try writeJsonOutput(
                                VocabularyReport(
                                    audioFile: audioFile, evidence: evidence, rescoredText: rescoreOutput.text,
                                    cbw: cbw, minSimilarity: minSimilarity, marginSeconds: marginSeconds),
                                to: reportPath)
                            let applied = evidence.candidates.filter { $0.legacyOutcome == .applied }.count
                            logger.info(
                                "Vocabulary report: \(evidence.candidates.count) candidate(s), \(applied) applied → \(reportPath)"
                            )
                        } catch {
                            logger.error("Could not write the vocabulary report to \(reportPath): \(error)")
                        }
                    }

                    if rescoreOutput.wasModified {
                        logger.info("Vocabulary boosting applied \(rescoreOutput.replacements.count) replacement(s)")
                        for replacement in rescoreOutput.replacements where replacement.shouldReplace {
                            logger.info(
                                "  '\(replacement.originalWord)' → '\(replacement.replacementWord ?? "")' (score: \(String(format: "%.2f", replacement.replacementScore ?? 0)))"
                            )
                        }
                        result = ASRResult(
                            text: rescoreOutput.text,
                            confidence: result.confidence,
                            duration: result.duration,
                            processingTime: result.processingTime,
                            tokenTimings: result.tokenTimings
                        )
                    } else {
                        logger.info("No vocabulary replacements made")
                    }
                }
            }

            logger.info("" + String(repeating: "=", count: 50))
            logger.info("BATCH TRANSCRIPTION RESULTS")
            logger.info(String(repeating: "=", count: 50))
            logger.info("Final transcription:")
            print(result.text)

            if let outputJsonPath = args.outputJsonPath {
                // A list names a directory; each result takes its input's name, decided up front so
                // two inputs with one stem cannot overwrite each other.
                let jsonTarget =
                    total > 1
                    ? (jsonTarget
                        ?? URL(fileURLWithPath: outputJsonPath, isDirectory: true)
                        .appendingPathComponent(audioFileURL.deletingPathExtension().lastPathComponent)
                        .appendingPathExtension("json").path)
                    : outputJsonPath
                if total > 1 {
                    try FileManager.default.createDirectory(
                        at: URL(fileURLWithPath: outputJsonPath, isDirectory: true),
                        withIntermediateDirectories: true)
                }
                let wordTimings = WordTimingMerger.mergeTokensIntoWords(result.tokenTimings ?? [])
                let modelVersionLabel: String
                switch args.modelVersion {
                case .v2: modelVersionLabel = "v2"
                case .v3: modelVersionLabel = "v3"
                case .redux: modelVersionLabel = "redux"
                case .ultra: modelVersionLabel = "ultra"
                case .phonon2: modelVersionLabel = "phonon2"
                case .phonon25: modelVersionLabel = "phonon25"
                case .bark3: modelVersionLabel = "bark3"
                case .bark3Clean: modelVersionLabel = "bark3-clean"
                case .tdtCtc110m: modelVersionLabel = "tdt-ctc-110m"
                case .tdtJa: modelVersionLabel = "tdt-ja"
                }
                let output = TranscriptionJSONOutput(
                    audioFile: audioFile,
                    mode: "batch",
                    modelVersion: modelVersionLabel,
                    text: result.text,
                    durationSeconds: result.duration,
                    processingTimeSeconds: result.processingTime,
                    rtfx: result.rtfx,
                    confidence: result.confidence,
                    wordTimings: wordTimings,
                    timingsConfirmed: nil
                )
                try writeJsonOutput(output, to: jsonTarget)
                logger.info("💾 JSON results saved to: \(jsonTarget)")
            }

            if args.wordTimestamps {
                if let tokenTimings = result.tokenTimings, !tokenTimings.isEmpty {
                    let wordTimings = WordTimingMerger.mergeTokensIntoWords(tokenTimings)
                    logger.info("\nWord-level timestamps:")
                    for (index, word) in wordTimings.enumerated() {
                        logger.info(
                            "  [\(index)] \(String(format: "%.3f", word.startTime))s - \(String(format: "%.3f", word.endTime))s: \"\(word.word)\" (conf: \(String(format: "%.3f", word.confidence)))"
                        )
                    }
                } else {
                    logger.info("\nWord-level timestamps: Not available (no token timings)")
                }
            }

            if args.showMetadata {
                logger.info("Metadata:")
                logger.info("  Confidence: \(String(format: "%.3f", result.confidence))")
                logger.info("  Duration: \(String(format: "%.3f", result.duration))s")
                if let tokenTimings = result.tokenTimings, !tokenTimings.isEmpty {
                    let startTime = tokenTimings.first?.startTime ?? 0.0
                    let endTime = tokenTimings.last?.endTime ?? result.duration
                    logger.info("  Start time: \(String(format: "%.3f", startTime))s")
                    logger.info("  End time: \(String(format: "%.3f", endTime))s")
                    logger.info("Token Timings:")
                    for (index, timing) in tokenTimings.enumerated() {
                        logger.info(
                            "    [\(index)] '\(timing.token)' (id: \(timing.tokenId), start: \(String(format: "%.3f", timing.startTime))s, end: \(String(format: "%.3f", timing.endTime))s, conf: \(String(format: "%.3f", timing.confidence)))"
                        )
                    }
                } else {
                    logger.info("  Start time: 0.000s")
                    logger.info("  End time: \(String(format: "%.3f", result.duration))s")
                    logger.info("  Token timings: Not available")
                }
            }

            let rtfx = duration / processingTime

            logger.info("Performance:")
            logger.info("  Audio duration: \(String(format: "%.2f", duration))s")
            logger.info("  Processing time: \(String(format: "%.2f", processingTime))s")
            logger.info("  RTFx: \(String(format: "%.2f", rtfx))x")
            if !args.showMetadata {
                logger.info("  Confidence: \(String(format: "%.3f", result.confidence))")
            }

            if let tokenTimings = result.tokenTimings, !tokenTimings.isEmpty {
                let debugDump = tokenTimings.enumerated().map { index, timing in
                    let start = String(format: "%.3f", timing.startTime)
                    let end = String(format: "%.3f", timing.endTime)
                    let confidence = String(format: "%.3f", timing.confidence)
                    return
                        "[\(index)] '\(timing.token)' (id: \(timing.tokenId), start: \(start)s, end: \(end)s, conf: \(confidence))"
                }.joined(separator: ", ")
                logger.debug("Token timings (count: \(tokenTimings.count)): \(debugDump)")
            }

            await asrManager.cleanup()

        } catch {
            logger.error("Batch transcription failed: \(error)")
        }
    }

    // MARK: - Streaming Mode

    /// #702/#724 opt-in over-fire controls, shared by batch and streaming. Each
    /// flag falls back to the library default when unset; the library/env default
    /// for the rescue pass is on unless `FLUID_SPOTTER_RESCUE` disables it.
    private static func makeRescorerConfig(_ args: ParsedArgs) -> VocabularyRescorer.Config {
        VocabularyRescorer.Config(
            shortTermCbwTaperPivot: args.vocabShortTermTaperPivot
                ?? ContextBiasingConstants.defaultShortTermCbwTaperPivot,
            spotterRescueMinSimilarity: args.vocabSpotterMinSim
                ?? ContextBiasingConstants.defaultSpotterRescueMinSimilarity,
            spotterRescueMultiWordMinSimilarity: args.vocabSpotterMinSimMulti
                ?? ContextBiasingConstants.defaultSpotterRescueMultiWordMinSimilarity,
            spotterRescueEnabled: args.vocabDisableSpotterRescue
                ? false : ContextBiasingConstants.defaultSpotterRescueEnabled
        )
    }

    /// `--vocab-cbw` / `--vocab-min-similarity` / `--vocab-margin` for the managers' sessions (#967); unset flags
    /// keep the session defaults.
    private static func makeSessionThresholds(_ args: ParsedArgs) -> VocabularyBoostingSession.Thresholds {
        VocabularyBoostingSession.Thresholds(
            cbw: args.vocabCbw, minSimilarity: args.vocabMinSimilarity,
            marginSeconds: args.vocabMargin ?? VocabularyBoostingSession.Thresholds.default.marginSeconds)
    }

    private static func runStreaming(
        audioFile: String, args: ParsedArgs
    ) async {
        let config = SlidingWindowAsrConfig(
            chunkSeconds: args.chunkSeconds,
            hypothesisChunkSeconds: args.hypothesisChunkSeconds,
            leftContextSeconds: args.leftContextSeconds,
            rightContextSeconds: args.rightContextSeconds,
            minContextForConfirmation: args.minConfirmationContext,
            confirmationThreshold: args.confirmationThreshold
        )

        let streamingAsr = SlidingWindowAsrManager(config: config)

        do {
            let models = try await loadModels(args)

            if let vocabPath = args.customVocabPath {
                logger.info("Configuring vocabulary boosting for streaming mode from: \(vocabPath)")

                let (customVocab, ctcModels) = try await CustomVocabularyContext.loadWithCtcTokens(from: vocabPath)
                logger.info("Loaded \(customVocab.terms.count) vocabulary terms for streaming")

                // Same #702/#724 over-fire flags as batch mode (#899: streaming
                // previously dropped them and always ran the library default).
                try await streamingAsr.configureVocabularyBoosting(
                    vocabulary: customVocab,
                    ctcModels: ctcModels,
                    config: makeRescorerConfig(args),
                    thresholds: makeSessionThresholds(args)
                )
            }

            try await streamingAsr.loadModels(models)
            try await streamingAsr.startStreaming()

            let audioFileURL = URL(fileURLWithPath: audioFile)
            let audioFileHandle = try AVAudioFile(forReading: audioFileURL)
            let format = audioFileHandle.processingFormat
            let frameCount = AVAudioFrameCount(audioFileHandle.length)

            guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount)
            else {
                logger.error("Failed to create audio buffer")
                return
            }

            try audioFileHandle.read(into: buffer)

            let chunkDuration = config.chunkSeconds
            let samplesPerChunk = Int(chunkDuration * format.sampleRate)
            let totalDuration = Double(audioFileHandle.length) / format.sampleRate

            let tracker = TranscriptionTracker()

            let updateTask = Task {
                let timestampFormatter: DateFormatter = {
                    let formatter = DateFormatter()
                    formatter.dateFormat = "HH:mm:ss.SSS"
                    return formatter
                }()

                for await update in await streamingAsr.transcriptionUpdates {
                    await tracker.record(update: update)

                    let updateType = update.isConfirmed ? "CONFIRMED" : "VOLATILE"
                    if args.showMetadata {
                        let timestampString = timestampFormatter.string(from: update.timestamp)
                        let timingSummary = streamingTimingSummary(for: update)
                        logger.info(
                            "[\(updateType)] '\(update.text)' (conf: \(String(format: "%.3f", update.confidence)), timestamp: \(timestampString))"
                        )
                        logger.info("  \(timingSummary)")
                        if !update.tokenTimings.isEmpty {
                            for (index, timing) in update.tokenTimings.enumerated() {
                                logger.info(
                                    "    [\(index)] '\(timing.token)' (id: \(timing.tokenId), start: \(String(format: "%.3f", timing.startTime))s, end: \(String(format: "%.3f", timing.endTime))s, conf: \(String(format: "%.3f", timing.confidence)))"
                                )
                            }
                        }
                    } else {
                        logger.info(
                            "[\(updateType)] '\(update.text)' (conf: \(String(format: "%.2f", update.confidence)))")
                    }

                    if update.isConfirmed {
                        await tracker.addConfirmedUpdate(update.text)
                    } else {
                        await tracker.addVolatileUpdate(update.text)
                    }
                }
            }

            var position = 0

            logger.info("Streaming audio continuously (no artificial delays)...")
            logger.info(
                "Using \(String(format: "%.1f", chunkDuration))s chunks with \(String(format: "%.1f", config.leftContextSeconds))s left context, \(String(format: "%.1f", config.rightContextSeconds))s right context"
            )
            logger.info("Watch for real-time hypothesis updates being replaced by confirmed text\n")

            while position < Int(buffer.frameLength) {
                let remainingSamples = Int(buffer.frameLength) - position
                let chunkSize = min(samplesPerChunk, remainingSamples)

                guard
                    let chunkBuffer = AVAudioPCMBuffer(
                        pcmFormat: format,
                        frameCapacity: AVAudioFrameCount(chunkSize)
                    )
                else {
                    break
                }

                for channel in 0..<Int(format.channelCount) {
                    if let sourceData = buffer.floatChannelData?[channel],
                        let destData = chunkBuffer.floatChannelData?[channel]
                    {
                        for i in 0..<chunkSize {
                            destData[i] = sourceData[position + i]
                        }
                    }
                }
                chunkBuffer.frameLength = AVAudioFrameCount(chunkSize)

                let audioTimePosition = Double(position) / format.sampleRate
                await tracker.updateAudioPosition(audioTimePosition)

                await streamingAsr.streamAudio(chunkBuffer)

                position += chunkSize

                await Task.yield()
            }

            try await Task.sleep(nanoseconds: 500_000_000)

            let finalText = try await streamingAsr.finish()

            updateTask.cancel()

            let processingTime = await tracker.getElapsedProcessingTime()
            let finalRtfx = processingTime > 0 ? totalDuration / processingTime : 0

            logger.info("" + String(repeating: "=", count: 50))
            logger.info("STREAMING TRANSCRIPTION RESULTS")
            logger.info(String(repeating: "=", count: 50))
            logger.info("Final transcription:")
            print(finalText)

            if let outputJsonPath = args.outputJsonPath {
                let snapshot = await tracker.metadataSnapshot()
                let wordTimings = WordTimingMerger.mergeTokensIntoWords(snapshot?.timings ?? [])
                let latestUpdate = await tracker.latestUpdateSnapshot()
                let modelVersionLabel: String
                switch args.modelVersion {
                case .v2: modelVersionLabel = "v2"
                case .v3: modelVersionLabel = "v3"
                case .redux: modelVersionLabel = "redux"
                case .ultra: modelVersionLabel = "ultra"
                case .phonon2: modelVersionLabel = "phonon2"
                case .phonon25: modelVersionLabel = "phonon25"
                case .bark3: modelVersionLabel = "bark3"
                case .bark3Clean: modelVersionLabel = "bark3-clean"
                case .tdtCtc110m: modelVersionLabel = "tdt-ctc-110m"
                case .tdtJa: modelVersionLabel = "tdt-ja"
                }
                let output = TranscriptionJSONOutput(
                    audioFile: audioFile,
                    mode: "streaming",
                    modelVersion: modelVersionLabel,
                    text: finalText,
                    durationSeconds: totalDuration,
                    processingTimeSeconds: processingTime,
                    rtfx: Float(finalRtfx),
                    confidence: latestUpdate?.confidence,
                    wordTimings: wordTimings,
                    timingsConfirmed: snapshot?.isConfirmed
                )
                try writeJsonOutput(output, to: outputJsonPath)
                logger.info("💾 JSON results saved to: \(outputJsonPath)")
            }

            if args.wordTimestamps {
                if let snapshot = await tracker.metadataSnapshot() {
                    let wordTimings = WordTimingMerger.mergeTokensIntoWords(snapshot.timings)
                    logger.info("\nWord-level timestamps:")
                    for (index, word) in wordTimings.enumerated() {
                        logger.info(
                            "  [\(index)] \(String(format: "%.3f", word.startTime))s - \(String(format: "%.3f", word.endTime))s: \"\(word.word)\" (conf: \(String(format: "%.3f", word.confidence)))"
                        )
                    }
                } else {
                    logger.info("\nWord-level timestamps: Not available (no token timings)")
                }
            }

            logger.info("Performance:")
            logger.info("  Audio duration: \(String(format: "%.2f", totalDuration))s")
            logger.info("  Processing time: \(String(format: "%.2f", processingTime))s")
            logger.info("  RTFx: \(String(format: "%.2f", finalRtfx))x")

            if args.showMetadata {
                if let snapshot = await tracker.metadataSnapshot() {
                    let summaryLabel =
                        snapshot.isConfirmed
                        ? "Confirmed token timings"
                        : "Latest token timings (volatile)"
                    logger.info(summaryLabel + ":")
                    let summary = streamingTimingSummary(timings: snapshot.timings)
                    logger.info("  \(summary)")
                    for (index, timing) in snapshot.timings.enumerated() {
                        logger.info(
                            "    [\(index)] '\(timing.token)' (id: \(timing.tokenId), start: \(String(format: "%.3f", timing.startTime))s, end: \(String(format: "%.3f", timing.endTime))s, conf: \(String(format: "%.3f", timing.confidence)))"
                        )
                    }
                } else {
                    logger.info("Token timings: not available for this session")
                }
            }

        } catch {
            logger.error("Streaming transcription failed: \(error)")
        }
    }

    // MARK: - Helpers

    private static func streamingTimingSummary(for update: SlidingWindowTranscriptionUpdate) -> String {
        streamingTimingSummary(timings: update.tokenTimings)
    }

    private static func streamingTimingSummary(timings: [TokenTiming]) -> String {
        guard !timings.isEmpty else {
            return "Token timings: none"
        }

        let start = timings.map(\.startTime).min() ?? 0
        let end = timings.map(\.endTime).max() ?? start
        let tokenCount = timings.count
        let startText = String(format: "%.3f", start)
        let endText = String(format: "%.3f", end)

        let preview = timings.map(\.token).prefix(6)
        let previewText =
            preview.isEmpty ? "n/a" : preview.joined(separator: " ").trimmingCharacters(in: .whitespaces)
        let ellipsis = timings.count > preview.count ? "…" : ""

        return
            "Token timings: count=\(tokenCount), start=\(startText)s, end=\(endText)s, preview='\(previewText)\(ellipsis)'"
    }

    // MARK: - Parakeet Variant Mode

    private static func runWithVariant(
        audioFile: String, args: ParsedArgs
    ) async {
        guard let variant = args.parakeetVariant else { return }
        do {
            let engine = variant.createManager()

            logger.info("Loading \(variant.displayName) models...")
            let loadStart = Date()
            try await engine.loadModels()
            let loadTime = Date().timeIntervalSince(loadStart)
            logger.info("Models loaded in \(String(format: "%.2f", loadTime))s")

            if let vocabPath = args.customVocabPath {
                let (customVocab, ctcModels) = try await CustomVocabularyContext.loadWithCtcTokens(from: vocabPath)
                if let unified = engine as? StreamingUnifiedAsrManager {
                    try await unified.configureVocabularyBoosting(
                        vocabulary: customVocab, ctcModels: ctcModels, thresholds: makeSessionThresholds(args))
                    logger.info("Vocabulary boosting enabled (\(customVocab.terms.count) terms)")
                } else if let unifiedBatch = engine as? UnifiedAsrManager {
                    try await unifiedBatch.configureVocabularyBoosting(
                        vocabulary: customVocab, ctcModels: ctcModels, thresholds: makeSessionThresholds(args))
                    logger.info("Vocabulary boosting enabled (\(customVocab.terms.count) terms)")
                } else {
                    logger.warning("--custom-vocab is not supported for \(variant.displayName); ignoring")
                }
            }

            let audioFileURL = URL(fileURLWithPath: audioFile)
            let audioFileHandle = try AVAudioFile(forReading: audioFileURL)
            let format = audioFileHandle.processingFormat
            let frameCount = AVAudioFrameCount(audioFileHandle.length)
            let totalDuration = Double(audioFileHandle.length) / format.sampleRate

            guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount)
            else {
                logger.error("Failed to create audio buffer")
                return
            }
            try audioFileHandle.read(into: buffer)

            await engine.setPartialTranscriptCallback { partial in
                if !partial.isEmpty {
                    logger.info("[PARTIAL] \(partial)")
                }
            }

            let samplesPerChunk = Int(Double(format.sampleRate) * args.variantChunkSeconds)
            let totalSamples = Int(buffer.frameLength)
            let processStart = Date()

            var offset = 0
            while offset < totalSamples {
                let remaining = totalSamples - offset
                let chunkSize = min(samplesPerChunk, remaining)
                let chunkFrameCount = AVAudioFrameCount(chunkSize)

                guard
                    let chunkBuffer = AVAudioPCMBuffer(
                        pcmFormat: format, frameCapacity: chunkFrameCount)
                else { break }

                chunkBuffer.frameLength = chunkFrameCount
                if let src = buffer.floatChannelData, let dst = chunkBuffer.floatChannelData {
                    for ch in 0..<Int(format.channelCount) {
                        dst[ch].update(from: src[ch].advanced(by: offset), count: chunkSize)
                    }
                }

                try await engine.appendAudio(chunkBuffer)
                try await engine.processBufferedAudio()
                offset += chunkSize
            }

            let transcript = try await engine.finish()
            let processingTime = Date().timeIntervalSince(processStart)
            let rtfx = totalDuration / processingTime

            logger.info("\n--- Transcription Result ---")
            logger.info("Model: \(variant.displayName)")
            logger.info("Audio: \(String(format: "%.2f", totalDuration))s")
            logger.info("Time:  \(String(format: "%.2f", processingTime))s")
            logger.info("RTFx:  \(String(format: "%.2f", rtfx))x")
            logger.info("Text:  \(transcript)")
        } catch {
            logger.error("Engine transcription failed: \(error.localizedDescription)")
        }
    }

    // MARK: - Usage

    private static func printUsage() {
        let usage = """
            Transcribe Command Usage:
                fluidaudio transcribe <audio_file> [options]

            COMMON OPTIONS:
                --help, -h                     Show this help message
                --streaming                    Use streaming mode with chunk simulation
                --metadata                     Show confidence, start time, and end time
                --word-timestamps              Show word-level timestamps in results
                --encoder-compute-units <u>    Encoder placement: ane (default), gpu, cpu, all
                --output-json <path>           Save full transcription to JSON; a directory when
                                               --files-from has more than one entry
                --model-version <name>         v2, v3, redux, ultra, phonon2, phonon25, bark3, bark3-clean, tdt-ctc-110m, tdt-ja, unified, nemotron-unified (default: v3)
                --unified-language <code>      nemotron-unified language prompt: auto (default), en, de, fr, es, it, pl, ...
                --unified-precision <p>        unified encoder precision: int8 or fp16 (nemotron-unified default fp16)
                --model-dir <path>             Repository model cache directory
                --local-model-dir <path>       Exact compiled model directory; never downloads
                --encoder-precision <int8|int8-v2|int4> Encoder quantization (default: int8;
                                               int8-v2 = int8-linear rebuild, avoids #760)
                --language <code>              Script hint (e.g., en, de, fr, es): keeps v3 to the language's
                                               script; Latin languages decode alike, except fr (#1063)
                --concurrency <n>              Transcribe n files at once over one set of models
                                               (default 1). Only meaningful with --files-from.
                --files-from <file>            Transcribe every path in <file>, one per line
                                               ('#' comments). One model load for the whole list,
                                               which is most of the cost for short voice notes.
                --custom-vocab <file>          Apply vocabulary boosting in batch mode
                --no-mel-context               Disable 80ms mel-context prepend for long-form batch ASR
                                               (default: disabled on v3 and tdt-ja, enabled otherwise)
                --mel-context                  Force-enable the mel-context prepend (v3/tdt-ja opt-in)
                --dual-decode-arbitration      Enable v3/no-mel long-form boundary arbitration
                --no-seam-gap-repair           Skip the post-merge re-decode of chunk-seam gaps (#758)
                --no-seam-timing-realignment   Keep the left window's timing for seam tokens (pre-fix timings)

            STREAMING MODE OPTIONS (--streaming, SlidingWindowAsrManager):
                --chunk-seconds <sec>                Audio chunk size (default: 11.0)
                --hypothesis-chunk-seconds <sec>     Hypothesis update interval (default: 1.0)
                --left-context-seconds <sec>         Left context per window (default: 2.0)
                --right-context-seconds <sec>        Right context lookahead (default: 2.0)
                --min-confirmation-context <sec>     Min audio before confirming text (default: 10.0)
                --confirmation-threshold <0-1>       Confidence to promote volatile→confirmed (default: 0.80)

            VOCABULARY BOOSTING OPTIONS (--custom-vocab):
                --custom-vocab <file>            Vocabulary terms file (one per line)
                --vocab-min-similarity <0-1>     Minimum string similarity for replacement (default: auto)
                --vocab-cbw <float>              Context-biasing weight boost (default: auto)
                --vocab-margin <sec>             CTC frame alignment margin (default: 0.5)
                --vocab-report <path>            Write every candidate the rescorer weighed (term, alias,
                                                 similarity, CTC scores, boost, outcome) to JSON; a
                                                 directory when --files-from has more than one entry

              Short-term over-fire controls (#702; these improve precision on
              SHORT keyword vocabularies at some recall cost on
              distinctive-name vocabularies):
                --vocab-short-term-taper-pivot <n>   Reduce boost for terms with < n tokens (e.g. 5; default off)
                --vocab-spotter-min-sim <0-1>        Min similarity for acoustic one-word rescue (default 0.30; 0 = off)
                --vocab-spotter-min-sim-multi <0-1>  Min similarity for multi-word rescue (default 0.50; 0 = off)
                --vocab-disable-spotter-rescue       Turn the acoustic rescue OFF entirely (#724; pre-#634
                                                     behavior — biggest over-fire reduction for short vocabs;
                                                     the rescue only runs for vocabularies of <= 10 terms)

            PARAKEET VARIANT MODE (--parakeet-variant):
                --parakeet-variant <variant>     Engine: parakeet-eou-160ms, nemotron-560ms, …
                --variant-chunk-seconds <sec>    Audio chunk size for variant engine (default: 1.0)

            Examples:
                fluidaudio transcribe audio.wav                          # Batch mode
                fluidaudio transcribe audio.wav --streaming              # Streaming mode
                fluidaudio transcribe audio.wav --streaming --chunk-seconds 5.0
                fluidaudio transcribe audio.wav --output-json out.json
                fluidaudio transcribe audio.wav --custom-vocab terms.txt
                fluidaudio transcribe audio.wav --custom-vocab terms.txt --vocab-min-similarity 0.6
                fluidaudio transcribe audio.wav --parakeet-variant parakeet-eou-320ms

            Modes:
                batch (default)       Direct AsrManager processing for fastest results
                streaming (--streaming) SlidingWindowAsrManager with real-time updates
                variant (--parakeet-variant)  StreamingAsrManager protocol engines
            """
        fputs(usage, stderr)
        fflush(stderr)
    }

    private static func writeJsonOutput(_ output: some Encodable, to path: String) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(output)
        let url = URL(fileURLWithPath: path)
        try data.write(to: url)
    }
}
#endif
