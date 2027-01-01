#if os(macOS)
import FluidAudio
import Foundation

/// Options shared by the TinyASR commands.
struct TinyAsrOptions {
    var precision = TinyAsrEncoderPrecision.fp16
    var beamWidth = TinyAsrConfig.maxBeamWidth
    var usesVad = true
    var modelDirectory: URL?

    /// Consumes the option at `index` if it is one of these, moving past its value.
    mutating func consume(_ arguments: [String], at index: inout Int) throws -> Bool {
        switch arguments[index] {
        case "--fp16": precision = .fp16
        case "--int4": precision = .int4
        case "--greedy": beamWidth = 1
        case "--no-vad": usesVad = false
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

    func makeManager() async throws -> TinyAsrManager {
        let models: TinyAsrModels
        if let modelDirectory {
            models = try TinyAsrModels.load(from: modelDirectory, precision: precision)
        } else {
            models = try await TinyAsrModels.downloadAndLoad(precision: precision)
        }
        return try TinyAsrManager(models: models, vad: usesVad ? await VadManager() : nil)
    }

    static let usage = """
          --fp16            fp16 encoder on the Neural Engine (default)
          --int4            Exact INT4 encoder on the GPU, a third of the size (macOS 15+)
          --greedy          Greedy search instead of a beam of 4
          --no-vad          Do not look for speech first
          --model-dir PATH  Load models from a local directory instead of downloading
        """
}

/// `tinyasr-transcribe <audio> --language hi|hi-Deva|mr|mr-Deva|ur`
enum TinyAsrTranscribeCommand {
    private static let logger = AppLogger(category: "TinyAsrTranscribe")

    static func run(arguments: [String]) async {
        var options = TinyAsrOptions()
        var audioPath: String?
        var language: TinyAsrLanguage?
        var showWords = false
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
            let manager = try await options.makeManager()
            let samples = try AudioConverter(sampleRate: Double(TinyAsrConfig.sampleRate))
                .resampleAudioFile(URL(fileURLWithPath: audioPath))
            let start = Date()
            let result = try await manager.transcribeDetailed(
                audio: samples, language: language, beamWidth: options.beamWidth)
            let elapsed = Date().timeIntervalSince(start)
            let duration = Double(samples.count) / Double(TinyAsrConfig.sampleRate)
            logger.info(
                "Transcribed \(String(format: "%.1f", duration))s in \(String(format: "%.2f", elapsed))s (RTFx \(String(format: "%.0f", duration / elapsed)))"
            )
            print(result.text)
            guard showWords else { return }
            for word in result.wordTimings {
                print(String(format: "%7.2f %7.2f  ", word.startTime, word.endTime) + word.word)
            }
        } catch {
            logger.error("Transcription failed: \(error.localizedDescription)")
        }
    }

    private static func printUsage() {
        print(
            """
            Usage: fluidaudio tinyasr-transcribe <audio-file> --language <code> [options]

            Transcribe Hindi, Marathi or Urdu with TinyASR.

            Options:
              --language CODE   \(TinyAsrLanguage.allCases.map(\.rawValue).joined(separator: ", "))
              --words           Print word times
            \(TinyAsrOptions.usage)
            """)
    }
}
#endif
