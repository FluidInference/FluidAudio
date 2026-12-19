#if os(macOS)
import CoreML
import FluidAudio
import Foundation

/// Transcribe audio using the corrected Cohere cache-external pipeline,
/// with optional mixed-precision model loading (e.g. INT8 encoder + FP16
/// decoder).
enum CohereTranscribeCommand {
    private static let logger = AppLogger(category: "CohereMixed")

    static func run(arguments: [String]) async {
        guard !arguments.isEmpty else {
            printUsage()
            exit(1)
        }

        let audioFile = arguments[0]
        var modelDir: String?
        var encoderDir: String?
        var decoderDir: String?
        var vocabDir: String?
        var language: CohereAsrConfig.Language? = .english
        var transcriptMode: CohereAsrConfig.TranscriptMode = .verbatim
        var model: CohereAsrConfig.Model = .transcribeMarch2026
        var maxTokens: Int?
        var repetitionPenalty: Float?
        var noRepeatNgram: Int?
        var computeUnits = CohereComputeUnitsOption()
        var decoderVariant: CoherePipeline.DecoderVariant?
        var repeatCount = 1
        var chunking: CoherePipeline.ChunkingMode = .automatic
        var skipSilentWindows = false
        var maxConcurrency = 1
        var printTimestamps = false
        var wordTimestamps = true

        var i = 1
        while i < arguments.count {
            let arg = arguments[i]
            if computeUnits.consume(arguments, at: &i, logger: logger) {
                i += 1
                continue
            }
            switch arg {
            case "--help", "-h":
                printUsage()
                exit(0)
            case "--model-dir":
                if i + 1 < arguments.count {
                    modelDir = arguments[i + 1]
                    i += 1
                }
            case "--encoder-dir":
                if i + 1 < arguments.count {
                    encoderDir = arguments[i + 1]
                    i += 1
                }
            case "--decoder-dir":
                if i + 1 < arguments.count {
                    decoderDir = arguments[i + 1]
                    i += 1
                }
            case "--vocab-dir":
                if i + 1 < arguments.count {
                    vocabDir = arguments[i + 1]
                    i += 1
                }
            case "--language", "-l":
                if i + 1 < arguments.count, arguments[i + 1].lowercased() == "auto" {
                    language = nil
                    i += 1
                } else if i + 1 < arguments.count,
                    let lang = CohereAsrConfig.Language(rawValue: arguments[i + 1].lowercased())
                {
                    language = lang
                    i += 1
                } else {
                    logger.error("Unknown language '\(arguments[safe: i + 1] ?? "<nil>")'")
                    exit(1)
                }
            case "--model":
                if i + 1 < arguments.count,
                    let m = CohereAsrConfig.Model(rawValue: arguments[i + 1].lowercased())
                {
                    model = m
                    i += 1
                } else {
                    logger.error(
                        "Unknown model '\(arguments[safe: i + 1] ?? "<nil>")' (expected "
                            + CohereAsrConfig.Model.allCases.map(\.rawValue).joined(separator: ", ") + ")")
                    exit(1)
                }
            case "--transcript-mode":
                if i + 1 < arguments.count,
                    let mode = CohereAsrConfig.TranscriptMode(rawValue: arguments[i + 1].lowercased())
                {
                    transcriptMode = mode
                    i += 1
                } else {
                    logger.error(
                        "Unknown transcript mode '\(arguments[safe: i + 1] ?? "<nil>")' (expected verbatim or clean)")
                    exit(1)
                }
            case "--max-tokens":
                if i + 1 < arguments.count, let v = Int(arguments[i + 1]) {
                    maxTokens = v
                    i += 1
                }
            case "--repetition-penalty":
                if i + 1 < arguments.count, let v = Float(arguments[i + 1]) {
                    repetitionPenalty = v
                    i += 1
                }
            case "--no-repeat-ngram":
                if i + 1 < arguments.count, let v = Int(arguments[i + 1]) {
                    noRepeatNgram = v
                    i += 1
                }
            case "--repeat":
                if i + 1 < arguments.count, let v = Int(arguments[i + 1]) {
                    repeatCount = max(1, v)
                    i += 1
                }
            case "--chunking":
                if i + 1 < arguments.count, let mode = parseChunking(arguments[i + 1]) {
                    chunking = mode
                    i += 1
                } else {
                    logger.error(
                        "Unknown chunking '\(arguments[safe: i + 1] ?? "<nil>")' "
                            + "(expected automatic, sliding, pause or pause:<maxSeconds>[:<searchSeconds>])")
                    exit(1)
                }
            case "--skip-silent":
                skipSilentWindows = true
            case "--timestamps", "-t":
                printTimestamps = true
            case "--no-word-timestamps":
                wordTimestamps = false
            case "--concurrency":
                if i + 1 < arguments.count, let v = Int(arguments[i + 1]) {
                    maxConcurrency = max(1, v)
                    i += 1
                }
            case "--decoder-variant":
                if i + 1 < arguments.count {
                    switch arguments[i + 1].lowercased() {
                    case "v5-int8", "v5int8": decoderVariant = .v5Int8
                    case "v5": decoderVariant = .v5
                    case "v4": decoderVariant = .v4
                    case "v3": decoderVariant = .v3
                    case "v2": decoderVariant = .v2
                    case "v1": decoderVariant = .v1
                    default:
                        logger.error(
                            "Unknown decoder variant '\(arguments[i + 1])' (expected v1, v2, v3, v4, v5 or v5-int8)")
                        exit(1)
                    }
                    i += 1
                }
            default:
                logger.warning("Ignoring unknown option: \(arg)")
            }
            i += 1
        }

        // Reject what the chosen checkpoint cannot do before the models load.
        if language == nil, !model.detectsLanguage {
            logger.error(
                "--language auto needs a 2.0 model (--model 2.0-nano or 2.0); Cohere Transcribe "
                    + "\(model.rawValue) does not detect the language.")
            exit(1)
        }
        if transcriptMode != .verbatim, !model.supportsTranscriptModes {
            logger.warning(
                "--transcript-mode \(transcriptMode.rawValue) is ignored by Cohere Transcribe "
                    + "\(model.rawValue); only the 2.0 models have transcript modes.")
        }

        // Resolve encoder/decoder/vocab directories: explicit flags win,
        // otherwise all default to --model-dir.
        let encDir = encoderDir ?? modelDir
        let decDir = decoderDir ?? modelDir
        let vocDir = vocabDir ?? modelDir ?? decoderDir ?? encoderDir
        guard let encDir = encDir, let decDir = decDir, let vocDir = vocDir else {
            logger.error(
                "Need --model-dir, or --encoder-dir + --decoder-dir (+ optional --vocab-dir)")
            printUsage()
            exit(1)
        }

        await transcribe(
            audioFile: audioFile,
            encoderDir: URL(fileURLWithPath: encDir),
            decoderDir: URL(fileURLWithPath: decDir),
            vocabDir: URL(fileURLWithPath: vocDir),
            model: model,
            language: language,
            transcriptMode: transcriptMode,
            maxTokens: maxTokens,
            repetitionPenalty: repetitionPenalty,
            noRepeatNgram: noRepeatNgram,
            computeUnits: computeUnits,
            decoderVariant: decoderVariant,
            repeatCount: repeatCount,
            chunking: chunking,
            skipSilentWindows: skipSilentWindows,
            maxConcurrency: maxConcurrency,
            wordTimestamps: wordTimestamps,
            printTimestamps: printTimestamps
        )
    }

    /// `automatic`, `sliding`, `pause`, `pause:<maxSeconds>` or `pause:<maxSeconds>:<searchSeconds>`.
    static func parseChunking(_ text: String) -> CoherePipeline.ChunkingMode? {
        let parts = text.lowercased().split(separator: ":").map(String.init)
        switch parts.first {
        case "automatic", "auto": return parts.count == 1 ? .automatic : nil
        case "sliding": return parts.count == 1 ? .sliding : nil
        case "pause":
            switch parts.count {
            case 1: return .pauseAligned()
            case 2:
                guard let maxSeconds = Float(parts[1]) else { return nil }
                return .pauseAligned(maxSeconds: maxSeconds)
            case 3:
                guard let maxSeconds = Float(parts[1]), let searchSeconds = Float(parts[2]) else { return nil }
                return .pauseAligned(maxSeconds: maxSeconds, searchSeconds: searchSeconds)
            default: return nil
            }
        default: return nil
        }
    }

    private static func transcribe(
        audioFile: String,
        encoderDir: URL,
        decoderDir: URL,
        vocabDir: URL,
        model: CohereAsrConfig.Model,
        language: CohereAsrConfig.Language?,
        transcriptMode: CohereAsrConfig.TranscriptMode,
        maxTokens: Int?,
        repetitionPenalty: Float?,
        noRepeatNgram: Int?,
        computeUnits: CohereComputeUnitsOption,
        decoderVariant: CoherePipeline.DecoderVariant?,
        repeatCount: Int,
        chunking: CoherePipeline.ChunkingMode,
        skipSilentWindows: Bool,
        maxConcurrency: Int,
        wordTimestamps: Bool,
        printTimestamps: Bool
    ) async {
        guard #available(macOS 14, iOS 17, *) else {
            logger.error("Cohere mixed pipeline requires macOS 14 or later")
            return
        }

        do {
            logger.info("Loading audio: \(audioFile)")
            let samples = try AudioConverter().resampleAudioFile(path: audioFile)
            let duration = Double(samples.count) / Double(CohereAsrConfig.sampleRate)
            logger.info(
                "Audio duration: \(String(format: "%.2f", duration))s (\(samples.count) samples)")

            logger.info("Encoder dir:  \(encoderDir.path)")
            logger.info("Decoder dir:  \(decoderDir.path)")
            logger.info("Vocab dir:    \(vocabDir.path)")
            logger.info("Model:        Cohere Transcribe \(model.rawValue)")
            if let language {
                logger.info("Language:     \(language.englishName) (\(language.rawValue))")
            } else {
                logger.info("Language:     auto (<|unklang|>)")
            }
            if model.supportsTranscriptModes {
                logger.info("Mode:         \(transcriptMode.rawValue)")
            }
            logger.info(
                "Penalties:    repetition \(repetitionPenalty ?? model.defaultRepetitionPenalty), "
                    + "no-repeat n-gram \(noRepeatNgram ?? model.defaultNoRepeatNgram)"
                    + (repetitionPenalty == nil && noRepeatNgram == nil ? " (model defaults)" : ""))

            logger.info(
                "Decoder:      \(decoderVariant.map { "\($0)" } ?? "model default (v5 for 2.0, v3 for 03-2026)")")
            logger.info(
                "Long-form:    chunking \(chunking), skip silent \(skipSilentWindows), "
                    + "concurrency \(maxConcurrency)")

            let loadStart = CFAbsoluteTimeGetCurrent()
            let models = try await CoherePipeline.loadModels(
                encoderDir: encoderDir,
                decoderDir: decoderDir,
                vocabDir: vocabDir,
                model: model,
                decoderVariant: decoderVariant,
                computeUnits: computeUnits.shared,
                encoderComputeUnits: computeUnits.encoder,
                decoderComputeUnits: computeUnits.decoder,
                wordTimestamps: wordTimestamps)
            let loadSecs = CFAbsoluteTimeGetCurrent() - loadStart
            logger.info("Models loaded in \(String(format: "%.2f", loadSecs))s")
            logger.info(
                "Encoder compute: \(CoherePipeline.describe(models.encoderComputeUnits)), "
                    + "decoder compute: \(CoherePipeline.describe(models.decoderComputeUnits)), "
                    + "decoder \(models.decoderVariant)")
            if let alignment = models.alignment {
                logger.info(
                    "Word timestamps: on (\(alignment.vocabSize) CTC classes, heads on "
                        + "\(CoherePipeline.describe(alignment.computeUnits)))")
            } else if printTimestamps {
                logger.warning(
                    "--timestamps: no word timestamp heads loaded (03-2026 has none; for 2.0 the model dir "
                        + "needs cohere_encoder_v3.mlmodelc, cohere_alignment_head.mlmodelc and "
                        + "alignment_tokenizer.json)")
            }
            logFootprint("after load")

            let pipeline = CoherePipeline()
            var result: CoherePipeline.TranscriptionResult?
            // `--repeat n` re-runs the same audio so warm per-call timings and
            // the steady-state footprint are visible after the first-call
            // compile (#1045). The report below covers the last run.
            for run in 1...repeatCount {
                let r = try await pipeline.transcribeLong(
                    audio: samples,
                    models: models,
                    language: language,
                    transcriptMode: transcriptMode,
                    maxNewTokens: maxTokens,
                    repetitionPenalty: repetitionPenalty,
                    noRepeatNgram: noRepeatNgram,
                    chunking: chunking,
                    skipSilentWindows: skipSilentWindows,
                    maxConcurrency: maxConcurrency)
                if repeatCount > 1 {
                    logger.info(
                        "Run \(run)/\(repeatCount): encoder \(String(format: "%.3f", r.encoderSeconds))s, "
                            + "decoder \(String(format: "%.3f", r.decoderSeconds))s")
                    logFootprint("after run \(run)")
                }
                result = r
            }
            guard let result else { return }

            let rtfx = duration / max(result.totalSeconds, 1e-9)

            logger.info(String(repeating: "=", count: 60))
            logger.info("COHERE TRANSCRIBE (fixed pipeline)")
            logger.info(String(repeating: "=", count: 60))
            print(result.text)
            if printTimestamps, let words = result.wordTimings {
                for word in words {
                    print(String(format: "[%8.2f - %8.2f] %@", word.startTime, word.endTime, word.word))
                }
            }
            logger.info("")
            logger.info("Tokens generated: \(result.tokenIds.count)")
            if let words = result.wordTimings {
                logger.info("Words timed:      \(words.count)")
                if let error = result.alignmentError {
                    logger.warning("Alignment:        \(error)")
                }
            }
            logger.info("Decoder cache:    \(models.cacheLength) slots")
            if result.cappedWindows > 0 {
                logger.warning(
                    "Windows that hit the decode cap: \(result.cappedWindows) (speech dropped)")
            }
            logger.info("Encoder time:  \(String(format: "%.3f", result.encoderSeconds))s")
            logger.info("Decoder time:  \(String(format: "%.3f", result.decoderSeconds))s")
            if models.alignment != nil {
                logger.info("Alignment time: \(String(format: "%.3f", result.alignmentSeconds))s")
            }
            logger.info("Total time:    \(String(format: "%.3f", result.totalSeconds))s")
            logger.info("RTFx:          \(String(format: "%.2f", rtfx))x")
            logFootprint("after transcribe")
        } catch {
            logger.error("cohere-transcribe failed: \(error)")
            exit(1)
        }
    }

    /// Physical footprint (what Xcode's memory gauge and Activity Monitor
    /// report), so the memory cost of a compute-unit choice is visible from
    /// the CLI (#1045).
    private static func logFootprint(_ stage: String) {
        guard let bytes = SystemInfo.currentPhysicalFootprintBytes(),
            let peak = SystemInfo.peakPhysicalFootprintBytes()
        else { return }
        logger.info("Footprint \(stage): \(bytes / 1_048_576) MB (peak \(peak / 1_048_576) MB)")
    }

    private static func printUsage() {
        logger.info(
            """

            Cohere Transcribe — fixed cache-external pipeline (mixed precision supported)

            Usage: fluidaudio cohere-transcribe <audio_file> [options]

            Model locations (choose one pattern):
                --model-dir <path>              Single dir with encoder + decoder + vocab.json
                --encoder-dir <path>            (mixed) INT8 or FP16 encoder .mlmodelc dir
                --decoder-dir <path>            (mixed) INT8 or FP16 decoder .mlmodelc dir
                --vocab-dir <path>              Directory containing vocab.json (defaults to decoder-dir)

            Expected files inside each dir:
                cohere_encoder.mlmodelc
                cohere_decoder_cache_external_v3.mlmodelc  (v3 — static shapes, 256-slot cache)
                cohere_decoder_cache_external_v2.mlmodelc  (v2 — static shapes, 108-slot cache)
                cohere_decoder_cache_external.mlmodelc     (v1 — FP16 dynamic RangeDim)
                vocab.json  (in --vocab-dir / --model-dir)
              2.0 word timestamps (loaded when present, next to the encoder / vocab):
                cohere_encoder_v2.mlmodelc, cohere_alignment_head.mlmodelc, alignment_tokenizer.json

            Decode options:
                --model <id>                    Checkpoint the models were exported from:
                                                 03-2026 (default), 2.0-nano, 2.0
                --language, -l <code>           en / fr / de / es / it / pt / nl / pl / el /
                                                 ar / ja / zh / ko / vi  (default: en), or
                                                 auto to let 2.0 detect the language
                --transcript-mode <mode>        2.0 only: verbatim (default) or clean
                --max-tokens <n>                Max decoded tokens per 35 s window
                                                (default: all the cache holds: 247 for 03-2026,
                                                 251 for 2.0 on the 256-slot v3 decoder; 99 / 103 on v2)
                --repetition-penalty <f>        CTRL-style penalty, 1.0 disables
                                                (default: 1.1 for 03-2026, off for 2.0)
                --no-repeat-ngram <n>           Forbid repeating n-grams, 0 disables
                                                (default: 3 for 03-2026, off for 2.0)
                --decoder-variant <v1..v5|v5-int8>
                                                Decoder to load (default: v5-int8 for 2.0 Nano,
                                                v5 for 2.0, v3 for 03-2026)
                --repeat <n>                    Transcribe the file n times in one process and
                                                log per-run timings + footprint (default: 1)

            Long-form (audio over 35 s):
                --chunking <mode>               automatic (default: pause chunks for a named ja/zh,
                                                 35 s / 5 s sliding windows otherwise), sliding,
                                                 pause, pause:<maxSeconds>[:<searchSeconds>]
                --skip-silent                   Skip windows whose peak stays below -60 dBFS
                --concurrency <n>               Windows decoded at once (default: 1)

            Word timestamps (Cohere Transcribe 2.0 / 2.0 Nano):
                --timestamps, -t                Print one "[start - end] word" line per timed word
                --no-word-timestamps            Do not load the word timestamp heads

            \(CohereComputeUnitsOption.usage)

            Example (INT8 encoder + FP16 decoder):
                fluidaudio cohere-transcribe audio.wav \\
                    --encoder-dir /path/to/q8 \\
                    --decoder-dir /path/to/f16 \\
                    --vocab-dir  /path/to/f16 \\
                    --language en

            Example (Cohere Transcribe 2.0 Nano, language detection, clean transcript):
                fluidaudio cohere-transcribe audio.wav \\
                    --model 2.0-nano --model-dir /path/to/nano/q8 \\
                    --language auto --transcript-mode clean
            """
        )
    }
}

extension Array {
    fileprivate subscript(safe index: Int) -> Element? {
        indices.contains(index) ? self[index] : nil
    }
}
#endif
