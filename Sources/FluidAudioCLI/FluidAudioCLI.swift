#if os(macOS)
import AVFoundation
import FluidAudio
import Foundation
#if canImport(MachTaskSelfWrapper)
import MachTaskSelfWrapper
#endif

// Using @main instead of main.swift for Swift 6 compatibility.
// This provides an explicit async context and clear isolation semantics.
@main
struct FluidAudioCLI {
    static let cliLogger = AppLogger(category: "Main")

    static func main() async {
        let arguments = CommandLine.arguments

        guard arguments.count > 1 else {
            printUsage()
            exitWithPeakMemory(1)
        }

        // Log system information once at application startup
        await SystemInfo.logOnce(using: cliLogger)

        let command = arguments[1]

        defer {
            logPeakMemoryUsage()
        }

        switch command {
        case "vad-benchmark":
            await VadBenchmark.runVadBenchmark(arguments: Array(arguments.dropFirst(2)))
        case "vad-analyze":
            await VadAnalyzeCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "enhance":
            await EnhanceCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "enhance-benchmark":
            await EnhanceBenchmarkCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "asr-benchmark":
            await ASRBenchmark.runASRBenchmark(arguments: Array(arguments.dropFirst(2)))
        case "unified-benchmark":
            await UnifiedBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "fleurs-benchmark":
            await FLEURSBenchmark.runCLI(arguments: Array(arguments.dropFirst(2)))
        case "transcribe":
            await TranscribeCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "multi-stream":
            await MultiStreamCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "tts":
            await TTS.run(arguments: Array(arguments.dropFirst(2)))
        case "tts-asr-verify":
            await TTSAsrVerifyCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "luxtts-g2p-dump":
            await LuxTtsG2pDumpCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "tts-benchmark":
            await TtsBenchmarkCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "minimax-corpus":
            await MinimaxCorpusCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "diarization-benchmark":
            await StreamDiarizationBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "process":
            await ProcessCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "download":
            await DownloadCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "parakeet-eou":
            await ParakeetEouCommand.main(Array(arguments.dropFirst(2)))
        case "ctc-earnings-benchmark":
            await CtcEarningsBenchmark.runCLI(arguments: Array(arguments.dropFirst(2)))
        case "emission-delay-benchmark":
            await EmissionDelayBenchmark.runCLI(arguments: Array(arguments.dropFirst(2)))
        case "sortformer":
            await SortformerCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "nemotron3-diarize":
            await Nemotron3DiarizeCommand.runDiarize(arguments: Array(arguments.dropFirst(2)))
        case "nemotron3-benchmark":
            await Nemotron3DiarizeCommand.runBenchmark(arguments: Array(arguments.dropFirst(2)))
        case "nemotron3-batch":
            await Nemotron3DiarizeCommand.runBatch(arguments: Array(arguments.dropFirst(2)))
        case "sortformer-benchmark":
            await SortformerBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "lseend":
            await LSEENDCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "lseend-benchmark":
            await LSEENDBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "g2p-benchmark":
            await G2PBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "nemotron-benchmark":
            await NemotronBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "nemotron-transcribe":
            await NemotronTranscribe.run(arguments: Array(arguments.dropFirst(2)))
        case "nemotron-multilingual-transcribe":
            await NemotronMultilingualTranscribe.run(arguments: Array(arguments.dropFirst(2)))
        case "nemotron-multilingual-benchmark":
            await NemotronMultilingualFleursBenchmark.runCLI(arguments: Array(arguments.dropFirst(2)))
        case "nemotron-vocab-benchmark":
            await NemotronVocabBenchmark.runCLI(arguments: Array(arguments.dropFirst(2)))
        case "nemotron-multilingual-multi-stream-bench":
            await NemotronMultilingualMultiStreamBench.run(arguments: Array(arguments.dropFirst(2)))
        case "nemotron35-transcribe":
            await Nemotron35TranscribeCommand.run(arguments: Array(arguments.dropFirst(2)))
        #if arch(arm64)
        case "lfm3-audio":
            await LFM3AudioCommand.run(arguments: Array(arguments.dropFirst(2)))
        #endif
        case "sensevoice-transcribe":
            await SenseVoiceTranscribeCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "campplus-embed":
            await CampPlusEmbedCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "fsmn-vad-segment":
            await FsmnVadSegmentCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "tinyasr-language":
            await TinyAsrLanguageCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "tinyasr-transcribe":
            await TinyAsrTranscribeCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "tinyasr-benchmark":
            await TinyAsrBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "sensevoice-benchmark":
            await SenseVoiceBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "paraformer-transcribe":
            await ParaformerTranscribeCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "ja-benchmark":
            await JapaneseAsrBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "cohere-transcribe":
            await CohereTranscribeCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "cohere-benchmark":
            await CohereBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "canary-transcribe":
            await CanaryTranscribeCommand.run(arguments: Array(arguments.dropFirst(2)))
        case "canary-earnings-benchmark":
            await CanaryEarningsBenchmark.run(arguments: Array(arguments.dropFirst(2)))
        case "help", "--help", "-h":
            printUsage()
        default:
            cliLogger.error("Unknown command: \(command)")
            printUsage()
            exit(1)
        }
    }

    static func printUsage() {
        cliLogger.info(
            """
            FluidAudio CLI

            Usage: fluidaudio <command> [options]

            Commands:
                process                 Process a single audio file for diarization
                diarization-benchmark   Run diarization benchmark
                vad-benchmark           Run VAD-specific benchmark
                vad-analyze             Inspect VAD segmentation and streaming events
                fsmn-vad-segment        Detect speech segments with FSMN-VAD (beta)
                enhance                 LocalVQE echo cancellation + noise suppression on a mic (+ reference) file (beta)
                enhance-benchmark       Near-end word recall / far-end leakage of LocalVQE on the AEC-Challenge synthetic set
                asr-benchmark           Run ASR benchmark on LibriSpeech
                fleurs-benchmark        Run multilingual ASR benchmark on FLEURS dataset
                transcribe              Transcribe audio file using streaming ASR
                multi-stream            Transcribe multiple audio files in parallel
                tts                     Synthesize speech (KokoroAne / PocketTTS / StyleTTS2 / NeuTTS / Inflect beta)
                tts-asr-verify          Batch TTS→ASR roundtrip WER verification
                tts-benchmark           Quantitative TTS benchmark (latency, quality, compute-unit sweep)
                minimax-corpus          Fetch MiniMax TTS Multilingual Test Set into Benchmarks/tts/corpus/minimax
                parakeet-eou            Run Parakeet EOU Streaming ASR on a single file
                ctc-earnings-benchmark  Run CTC keyword spotting benchmark on Earnings22
                emission-delay-benchmark Measure TDT-vs-CTC timestamp offset on Earnings22
                sortformer              Run Sortformer streaming diarization
                sortformer-benchmark    Run Sortformer benchmark on AMI dataset
                lseend                  Run LS-EEND diarization on a single file
                lseend-benchmark        Run LS-EEND benchmark on AMI dataset
                campplus-embed          CAM++ speaker embedding / cosine similarity (beta)
                g2p-benchmark           Run multilingual G2P benchmark
                nemotron-benchmark      Run Nemotron 0.6B streaming ASR benchmark
                nemotron-transcribe     Transcribe custom audio files with Nemotron
                nemotron-multilingual-transcribe   Transcribe audio with Nemotron multilingual (local model path)
                nemotron-multilingual-benchmark    Run Nemotron multilingual benchmark on FLEURS / MCV-17 / MLS (local model path)
                nemotron-vocab-benchmark  Paired baseline-vs-biased custom vocabulary benchmark (earnings22-kws)
                nemotron-multilingual-multi-stream-bench  Parallel multi-stream benchmark (N concurrent managers)
                ja-benchmark            Run Japanese ASR benchmark on JSUT/Common Voice
                nemotron35-transcribe   Nemotron 3.5 Transcribe Lite: words + speakers (encoder + CTC head, no LLM)
                lfm3-audio              LFM3-Audio-2B: transcribe | live | tts | benchmark (Core ML / Core AI)
                cohere-transcribe       Transcribe using Cohere Transcribe (cache-external pipeline, 14 languages)
                cohere-benchmark        Run Cohere Transcribe FLEURS benchmark
                tinyasr-transcribe      Transcribe with a TinyASR language pack
                tinyasr-language        Tell which language is spoken
                tinyasr-benchmark       Score TinyASR on a directory of recordings with transcripts
                canary-transcribe       Transcribe using Canary-1B-v2 (beta model conversion)
                canary-earnings-benchmark  Run Canary-1B-v2 earnings custom-vocab benchmark (beta)
                download                Download evaluation datasets
                help                    Show this help message

            Run 'fluidaudio <command> --help' for command-specific options.

            Examples:
                fluidaudio process audio.wav --output results.json

                fluidaudio diarization-benchmark --single-file ES2004a

                fluidaudio asr-benchmark --subset test-clean --max-files 100

                fluidaudio fleurs-benchmark --languages en_us,fr_fr --samples 10

                fluidaudio transcribe audio.wav --low-latency

                fluidaudio multi-stream audio1.wav audio2.wav

                fluidaudio tts "Hello world" --output hello.wav

                fluidaudio vad-analyze audio.wav --streaming

                fluidaudio download --dataset ami-sdm

                fluidaudio ja-benchmark --dataset jsut --samples 100

                fluidaudio cohere-transcribe audio.wav --language ja

                fluidaudio cohere-benchmark --languages en_us,ja_jp,fr_fr --max-files 100

                fluidaudio ja-benchmark --dataset cv-test --samples 500 --auto-download
            """
        )
    }

    static func fetchPeakMemoryUsageBytes() -> UInt64? {
        var info = task_vm_info_data_t()
        var count =
            mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size)
            / mach_msg_type_number_t(MemoryLayout<natural_t>.size)

        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(
                    get_current_task_port(),
                    task_flavor_t(TASK_VM_INFO),
                    $0,
                    &count)
            }
        }

        guard result == KERN_SUCCESS else {
            return nil
        }

        return info.resident_size_peak
    }

    static func logPeakMemoryUsage() {
        guard let peakBytes = fetchPeakMemoryUsageBytes() else {
            cliLogger.error("Unable to determine peak memory usage")
            return
        }

        let peakGigabytes = Double(peakBytes) / 1024.0 / 1024.0 / 1024.0
        let formatted = String(format: "%.3f", peakGigabytes)
        cliLogger.info(
            "Peak memory usage (process-wide): \(formatted) GB"
        )
    }

    static func exitWithPeakMemory(_ code: Int32) -> Never {
        logPeakMemoryUsage()
        exit(code)
    }
}
#else
#error("FluidAudioCLI is only supported on macOS")
#endif
