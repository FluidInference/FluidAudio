#if os(macOS)
import FluidAudio
import Foundation

/// `tinyasr-benchmark --audio-dir DIR --language CODE`
///
/// WER and CER over a directory of `name.wav` files with human transcripts in `name.txt`.
enum TinyAsrBenchmark {
    private static let logger = AppLogger(category: "TinyAsrBenchmark")

    static func run(arguments: [String]) async {
        var options = TinyAsrOptions()
        var directory: URL?
        var language: TinyAsrLanguage?
        var prefix = ""
        var outputPath: String?
        do {
            var index = 0
            while index < arguments.count {
                defer { index += 1 }
                if try options.consume(arguments, at: &index) { continue }
                let value = index + 1 < arguments.count ? arguments[index + 1] : nil
                switch arguments[index] {
                case "--language", "-l": language = value.flatMap(TinyAsrLanguage.init)
                case "--audio-dir": directory = value.map { URL(fileURLWithPath: $0) }
                case "--prefix": prefix = value ?? ""
                case "--output": outputPath = value
                default:
                    printUsage()
                    return
                }
                index += 1
            }
            guard let directory, let language else {
                printUsage()
                return
            }
            let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
                .filter { $0.pathExtension == "wav" && $0.lastPathComponent.hasPrefix(prefix) }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
            let manager = try await options.makeManager()
            try await score(files, manager: manager, language: language, options: options, outputPath: outputPath)
        } catch {
            logger.error("Benchmark failed: \(error.localizedDescription)")
        }
    }

    private static func score(
        _ files: [URL], manager: TinyAsrManager, language: TinyAsrLanguage, options: TinyAsrOptions,
        outputPath: String?
    ) async throws {
        let converter = AudioConverter(sampleRate: Double(TinyAsrConfig.sampleRate))
        var wordErrors = 0
        var words = 0
        var characterErrors = 0.0
        var characters = 0
        var audioSeconds = 0.0
        var processingSeconds = 0.0
        var lines: [String] = []
        for file in files {
            let reference = try String(
                contentsOf: file.deletingPathExtension().appendingPathExtension("txt"), encoding: .utf8)
            let samples = try converter.resampleAudioFile(file)
            let start = Date()
            let result = try await manager.transcribeDetailed(
                audio: samples, language: language, beamWidth: options.beamWidth)
            processingSeconds += Date().timeIntervalSince(start)
            audioSeconds += Double(samples.count) / Double(TinyAsrConfig.sampleRate)
            let metrics = WERCalculator.calculateBasicWERAndCER(hypothesis: result.text, reference: reference)
            wordErrors += metrics.insertions + metrics.deletions + metrics.substitutions
            words += metrics.totalWords
            characterErrors += metrics.cer * Double(metrics.totalCharacters)
            characters += metrics.totalCharacters
            lines.append("\(file.deletingPathExtension().lastPathComponent)\t\(result.text)")
        }
        if let outputPath {
            try (lines.joined(separator: "\n") + "\n").write(toFile: outputPath, atomically: true, encoding: .utf8)
        }
        guard words > 0, characters > 0, processingSeconds > 0 else {
            logger.warning("No scored audio")
            return
        }
        print(
            String(
                format: "[%@] n=%d WER=%.2f%% CER=%.2f%% RTFx=%.0f", language.rawValue, files.count,
                100 * Double(wordErrors) / Double(words), 100 * characterErrors / Double(characters),
                audioSeconds / processingSeconds))
    }

    private static func printUsage() {
        print(
            """
            Usage: fluidaudio tinyasr-benchmark --audio-dir DIR --language CODE [options]

            Score TinyASR on a directory of WAV files with matching .txt transcripts.

            Options:
              --prefix TEXT     Only files whose names start with TEXT
              --output PATH     Write each transcript to a tab-separated file
            \(TinyAsrOptions.usage)
            """)
    }
}
#endif
