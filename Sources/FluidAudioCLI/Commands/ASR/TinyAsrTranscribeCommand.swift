#if os(macOS)
import FluidAudio
import Foundation

/// Options shared by the TinyASR commands.
struct TinyAsrOptions {
    var pack: TinyAsrPack?
    var precision = TinyAsrEncoderPrecision.fp16
    var beamWidth = TinyAsrConfig.maxBeamWidth
    var usesVad = true
    var isLive = false
    var vocabulary: [CustomVocabularyTerm] = []
    var modelDirectory: URL?
    var withParagraphs = false
    var paragraphDirectory: URL?

    /// Consumes the option at `index` if it is one of these, moving past its value.
    mutating func consume(_ arguments: [String], at index: inout Int) throws -> Bool {
        switch arguments[index] {
        case "--fp16": precision = .fp16
        case "--int4": precision = .int4
        case "--greedy": beamWidth = 1
        case "--no-vad": usesVad = false
        case "--live": isLive = true
        case "--vocabulary":
            index += 1
            guard index < arguments.count else { throw ASRError.processingFailed("--vocabulary needs words") }
            vocabulary = arguments[index].split(separator: ",").map {
                CustomVocabularyTerm(text: $0.trimmingCharacters(in: .whitespaces))
            }
        case "--pack":
            index += 1
            pack = index < arguments.count ? TinyAsrPack(rawValue: arguments[index]) : nil
            guard pack != nil else { throw ASRError.processingFailed("--pack needs one of: \(Self.packs)") }
        case "--paragraphs": withParagraphs = true
        case "--paragraph-dir":
            index += 1
            guard index < arguments.count else { throw ASRError.processingFailed("--paragraph-dir needs a path") }
            withParagraphs = true
            paragraphDirectory = URL(fileURLWithPath: arguments[index])
        case "--model-dir":
            guard index + 1 < arguments.count else {
                throw ASRError.processingFailed("--model-dir needs a path")
            }
            index += 1
            modelDirectory = URL(fileURLWithPath: arguments[index])
        default: return false
        }
        return true
    }

    /// Transcribes recordings, or plays them to the live engine in short pieces.
    func makeTranscriber(language: TinyAsrLanguage) async throws -> TinyAsrTranscriber {
        let models: TinyAsrModels
        if let modelDirectory {
            models = try TinyAsrModels.load(from: modelDirectory, precision: precision)
        } else {
            guard let pack else { throw ASRError.processingFailed("--pack is required: \(Self.packs)") }
            models = try await TinyAsrModels.downloadAndLoad(pack: pack, precision: precision)
        }
        var paragraphs: TinyAsrParagraphs?
        if withParagraphs {
            if let paragraphDirectory {
                paragraphs = try TinyAsrParagraphs(directory: paragraphDirectory)
            } else {
                paragraphs = try await TinyAsrParagraphs.load()
            }
        }
        guard isLive else {
            let manager = try TinyAsrManager(
                models: models, vad: usesVad ? await VadManager() : nil, paragraphs: paragraphs)
            await manager.setCustomVocabulary(vocabulary)
            return .recording(manager, language: language, beamWidth: beamWidth)
        }
        guard let livePack = pack ?? modelDirectory.flatMap({ TinyAsrPack(rawValue: $0.lastPathComponent) }) else {
            throw ASRError.processingFailed("--live needs --pack: \(Self.packs)")
        }
        let manager = StreamingTinyAsrManager(pack: livePack, language: language, beamWidth: beamWidth)
        try await manager.loadModels(models, vad: await VadManager(), paragraphs: paragraphs)
        await manager.setCustomVocabulary(vocabulary)
        return .live(manager)
    }

    private static let packs = TinyAsrPack.allCases.map(\.rawValue).joined(separator: ", ")

    static let usage = """
          --pack NAME       Language pack: \(packs)
          --fp16            fp16 encoder on the Neural Engine (default)
          --int4            Exact INT4 encoder on the GPU, a third of the size (macOS 15+)
          --greedy          Greedy search instead of a beam of 4
          --no-vad          Do not look for speech first
          --live            Transcribe as if the audio came from a microphone
          --vocabulary A,B  Names and rare words to listen for
          --paragraphs      Lay a long transcript out in paragraphs
          --paragraph-dir PATH  Load the paragraph model from a local directory instead of downloading
          --model-dir PATH  Load models from a local directory instead of downloading
        """
}

/// One of the two TinyASR engines, ready to transcribe.
enum TinyAsrTranscriber {
    case recording(TinyAsrManager, language: TinyAsrLanguage, beamWidth: Int)
    case live(StreamingTinyAsrManager)

    /// 0.1 s, as a microphone delivers it.
    private static let livePieceSamples = TinyAsrConfig.sampleRate / 10

    func transcribe(_ samples: [Float]) async throws -> (text: String, wordLines: [String]) {
        switch self {
        case .recording(let manager, let language, let beamWidth):
            let result = try await manager.transcribeDetailed(
                audio: samples, language: language, beamWidth: beamWidth)
            return (result.text, result.wordTimings.map { Self.line($0.startTime, $0.endTime, $0.word) })
        case .live(let manager):
            await manager.reset()
            for start in stride(from: 0, to: samples.count, by: Self.livePieceSamples) {
                let end = min(start + Self.livePieceSamples, samples.count)
                await manager.appendSamples(Array(samples[start..<end]))
                try await manager.processBufferedAudio()
            }
            let text = try await manager.finish()
            return (text, await manager.getWordTimings().map { Self.line($0.startTime, $0.endTime, $0.word) })
        }
    }

    func endOfTurnProbability(_ samples: [Float], language: TinyAsrLanguage) async throws -> Float {
        guard case .recording(let manager, _, _) = self else {
            throw ASRError.processingFailed("--end-of-turn does not work with --live")
        }
        return try await manager.endOfTurnProbability(audio: samples, language: language)
    }

    private static func line(_ start: TimeInterval, _ end: TimeInterval, _ word: String) -> String {
        String(format: "%7.2f %7.2f  ", start, end) + word
    }
}

/// `tinyasr-language <audio>...`
enum TinyAsrLanguageCommand {
    private static let logger = AppLogger(category: "TinyAsrLanguage")

    static func run(arguments: [String]) async {
        var paths: [String] = []
        var candidates: [String] = []
        var directory: URL?
        var usesVad = true
        var index = 0
        while index < arguments.count {
            switch arguments[index] {
            case "--candidates" where index + 1 < arguments.count:
                index += 1
                candidates = arguments[index].split(separator: ",").map(String.init)
            case "--model-dir" where index + 1 < arguments.count:
                index += 1
                directory = URL(fileURLWithPath: arguments[index])
            case "--no-vad": usesVad = false
            default: paths.append(arguments[index])
            }
            index += 1
        }
        guard !paths.isEmpty, !paths.contains(where: { $0.hasPrefix("-") }) else {
            print(
                """
                Usage: fluidaudio tinyasr-language <audio-file>... [options]

                Tell which language is spoken.

                Options:
                  --candidates A,B  Choose among these codes only
                  --no-vad          Do not look for speech first
                  --model-dir PATH  Load the model from a local directory instead of downloading
                """)
            return
        }
        do {
            let detector: TinyAsrLanguageDetector
            if let directory {
                detector = try TinyAsrLanguageDetector(
                    directory: directory, vad: usesVad ? await VadManager() : nil)
            } else {
                detector = try await TinyAsrLanguageDetector.load()
            }
            let converter = AudioConverter(sampleRate: Double(TinyAsrConfig.sampleRate))
            for path in paths {
                let samples = try converter.resampleAudioFile(URL(fileURLWithPath: path))
                let answer = try await detector.detect(audio: samples, candidates: candidates)
                print(answer.map { "\($0.code) \(String(format: "%.3f", $0.probability))  \(path)" } ?? "-  \(path)")
            }
        } catch {
            logger.error("Language detection failed: \(error.localizedDescription)")
        }
    }
}

/// `tinyasr-transcribe <audio> --pack NAME --language CODE`
enum TinyAsrTranscribeCommand {
    private static let logger = AppLogger(category: "TinyAsrTranscribe")

    static func run(arguments: [String]) async {
        var options = TinyAsrOptions()
        var audioPath: String?
        var language: TinyAsrLanguage?
        var showWords = false
        var showEndOfTurn = false
        do {
            var index = 0
            while index < arguments.count {
                defer { index += 1 }
                if try options.consume(arguments, at: &index) { continue }
                switch arguments[index] {
                case "--language", "-l":
                    index += 1
                    language = index < arguments.count ? TinyAsrLanguage(rawValue: arguments[index]) : nil
                case "--words": showWords = true
                case "--end-of-turn": showEndOfTurn = true
                case "--help", "-h":
                    printUsage()
                    return
                default: audioPath = audioPath ?? arguments[index]
                }
            }
            guard let audioPath, let language else {
                logger.error("An audio file and --language are required")
                printUsage()
                return
            }
            let transcriber = try await options.makeTranscriber(language: language)
            let samples = try AudioConverter(sampleRate: Double(TinyAsrConfig.sampleRate))
                .resampleAudioFile(URL(fileURLWithPath: audioPath))
            if showEndOfTurn {
                let probability = try await transcriber.endOfTurnProbability(samples, language: language)
                print("Speaker has finished: \(String(format: "%.3f", probability))")
            }
            let start = Date()
            let (text, wordLines) = try await transcriber.transcribe(samples)
            let elapsed = Date().timeIntervalSince(start)
            let duration = Double(samples.count) / Double(TinyAsrConfig.sampleRate)
            logger.info(
                "Transcribed \(String(format: "%.1f", duration))s in \(String(format: "%.2f", elapsed))s (RTFx \(String(format: "%.0f", duration / elapsed)))"
            )
            print(text)
            guard showWords else { return }
            wordLines.forEach { print($0) }
        } catch {
            logger.error("Transcription failed: \(error.localizedDescription)")
        }
    }

    private static func printUsage() {
        print(
            """
            Usage: fluidaudio tinyasr-transcribe <audio-file> --pack <name> --language <code> [options]

            Transcribe with a TinyASR language pack.

            Options:
              --language CODE   \(TinyAsrLanguage.allCases.map(\.rawValue).joined(separator: ", "))
              --words           Print word times
              --end-of-turn     Print how likely the speaker has finished (en-ru-uk and en-es-it-pt)
            \(TinyAsrOptions.usage)
            """)
    }
}
#endif
