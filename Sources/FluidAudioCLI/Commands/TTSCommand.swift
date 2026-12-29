import CoreML
import FluidAudio
import Foundation

public struct TTS {

    private static let logger = AppLogger(category: "TTSCommand")
    private static let artifactsDirectoryName = "fluidaudio_cli"

    private static func ensureArtifactsRoot() throws -> URL {
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        let root = cwd.appendingPathComponent(artifactsDirectoryName, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    private static func resolveOutputURL(
        _ suppliedPath: String,
        artifactsRoot: URL,
        expectsDirectory: Bool
    ) -> URL {
        let expanded = (suppliedPath as NSString).expandingTildeInPath
        if expanded.hasPrefix("/") {
            return URL(fileURLWithPath: expanded, isDirectory: expectsDirectory)
        }
        return artifactsRoot.appendingPathComponent(expanded, isDirectory: expectsDirectory)
    }

    private static func resolveInputURL(_ suppliedPath: String) -> URL {
        let expanded = (suppliedPath as NSString).expandingTildeInPath
        if expanded.hasPrefix("/") {
            return URL(fileURLWithPath: expanded)
        }
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        return cwd.appendingPathComponent(expanded)
    }

    /// Mandarin lexicon loader for KokoroAne `--variant zh`. See
    /// ``MandarinCustomLexicon/parse(_:)`` for the line spec.
    private static func loadMandarinLexicon(from path: String?) throws -> MandarinCustomLexicon? {
        guard let path = path else { return nil }
        let url = resolveLexiconURL(path)
        let lexicon = try MandarinCustomLexicon.load(from: url)
        logger.info(
            "Loaded Mandarin custom lexicon with \(lexicon.count) entries from \(url.path)")
        return lexicon
    }

    private static func resolveLexiconURL(_ path: String) -> URL {
        let expanded = (path as NSString).expandingTildeInPath
        if expanded.hasPrefix("/") {
            return URL(fileURLWithPath: expanded)
        }
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        return cwd.appendingPathComponent(expanded)
    }

    public static func run(arguments: [String]) async {
        var output = "output.wav"
        var voice = TtsConstants.recommendedVoice
        var metricsPath: String? = nil
        // KokoroAne language variant — only consulted when backend == .kokoroAne.
        // Parsed from the `--variant` flag (en/english/zh/mandarin).
        var kokoroAneVariant: KokoroAneVariant = .english
        var kokoroVersion: KokoroAneVersion = .legacy
        // `--pause MARK=MS`, repeatable — KokoroAne punctuation pauses.
        var kokoroPauses: [Character: Duration] = [:]
        // Inflect model size — only consulted when backend == .inflect.
        // Parsed from `--variant` (micro/nano) or the backend token
        // (inflect-micro / inflect-nano).
        var inflectVariant: InflectVariant = .micro
        // Paradee weight precision and release — only consulted when backend == .paradee.
        var paradeeVariant: ParadeeVariant = .int8
        var paradeeVersion: ParadeeVersion = .v13
        var paradeeSpeed: Float = ParadeeConstants.defaultSpeed
        var paradeeSeed: UInt64 = 0
        var lexiconPath: String? = nil
        var text: String? = nil
        // KokoroAne: treat the positional/`--text` value as a pre-computed
        // phoneme string (IPA for en/ja, Bopomofo+tone for zh) and bypass
        // G2P via synthesizeFromPhonemes.
        var treatAsPhonemes = false
        var deEss = true
        var backend: TtsBackend = .kokoroAne
        var cloneVoicePath: String? = nil
        var voiceFilePath: String? = nil
        var saveVoicePath: String? = nil
        var pocketLanguage: PocketTtsLanguage = .english
        var pocketPlacement: PocketTtsModelPlacement = .gpu
        var pocketComputeUnits: PocketTtsComputeUnits = .default
        var pocketTemperature: Float?
        // PocketTTS deterministic-seed mode (uses session API for fixed RNG).
        var pocketSeed: UInt64? = nil
        // PocketTTS small models (`--backend pocket-small --model 7m`).
        var pocketSmallModel: PocketTtsSmallModel = .english7m
        var pocketSmallMimi: PocketTtsSmallMimiPrecision = .fp32
        // StyleTTS2 zero-shot args.
        var styletts2ReferencePath: String? = nil
        var styletts2Seed: UInt64 = 42
        var cpuOnly: Bool = false
        var styletts2Alpha: Float = StyleTTS2Constants.defaultAlpha
        var styletts2Beta: Float = StyleTTS2Constants.defaultBeta
        // Optional pre-computed IPA passed via `--ipa "…"`. Bypasses
        // CharsiuG2P entirely (the espeak-parity escape hatch).
        var styletts2Ipa: String? = nil
        // Supertonic-3 args.
        var supertonicLanguage: String = "en"
        var supertonicVoiceStylePath: String? = nil
        var supertonicTotalSteps: Int = Supertonic3Constants.defaultTotalSteps
        var supertonicSpeed: Float = Supertonic3Constants.defaultSpeed
        var supertonicSilence: Float = Supertonic3Constants.defaultSilenceDuration
        var supertonicMaxChunkLength: Int? = nil
        // VectorEstimator build: fp16 | int8/int6/int4 (ANE-bucketed) |
        // dyn-int8/dyn-int6/dyn-int4 (dynamic CPU/GPU). Default int6 (ANE-bucketed).
        var supertonicVE: Supertonic3VectorEstimator = .default
        #if LuxTTS
        // LuxTTS zero-shot voice-cloning args.
        var luxttsPromptAudioPath: String? = nil
        var luxttsPromptText: String? = nil
        var luxttsSpeed: Float = LuxTtsConstants.defaultSpeed
        var luxttsSeed: UInt64 = LuxTtsConstants.defaultSeed
        var luxttsRedraws: Int = LuxTtsConstants.spuriousPauseRetries
        #endif
        var neuttsSeed: UInt64 = 1234
        var neuttsEmotion = NeuTtsConstants.defaultEmotion
        var chatterboxSeed: UInt64 = 42
        var nanoCapacity: ChatterboxNanoOutputCapacity = .standard

        var i = 0
        while i < arguments.count {
            let argument = arguments[i]
            switch argument {
            case "--help", "-h":
                printUsage()
                return
            case "--output", "-o":
                if i + 1 < arguments.count {
                    output = arguments[i + 1]
                    i += 1
                }
            case "--voice", "-v":
                if i + 1 < arguments.count {
                    voice = arguments[i + 1]
                    i += 1
                }
            case "--metrics":
                if i + 1 < arguments.count {
                    metricsPath = arguments[i + 1]
                    i += 1
                }
            case "--kokoro-version":
                guard i + 1 < arguments.count, let version = KokoroAneVersion(rawValue: arguments[i + 1]) else {
                    print("--kokoro-version expects legacy or v3")
                    exit(1)
                }
                kokoroVersion = version
                i += 1
            case "--phonemes":
                treatAsPhonemes = true
            case "--pause":
                guard i + 1 < arguments.count, let separator = arguments[i + 1].lastIndex(of: "="),
                    arguments[i + 1][..<separator].count == 1, let mark = arguments[i + 1].first,
                    let milliseconds = Int(arguments[i + 1][arguments[i + 1].index(after: separator)...]),
                    milliseconds >= 0
                else {
                    print("--pause expects MARK=MILLISECONDS, e.g. --pause 、=300")
                    exit(1)
                }
                kokoroPauses[mark] = .milliseconds(milliseconds)
                i += 1
            case "--variant", "--model-variant":
                if i + 1 < arguments.count {
                    let value = arguments[i + 1].lowercased()
                    switch value {
                    case "en", "english":
                        kokoroAneVariant = .english
                    case "zh", "mandarin", "zh-cn", "zh_cn":
                        kokoroAneVariant = .mandarin
                    case "ja", "japanese", "jp":
                        kokoroAneVariant = .japanese
                    case "es", "spanish":
                        kokoroAneVariant = .spanish
                    case "fr", "french":
                        kokoroAneVariant = .french
                    case "micro", "inflect-micro":
                        inflectVariant = .micro
                    case "nano", "inflect-nano":
                        inflectVariant = .nano
                    case "int8":
                        paradeeVariant = .int8
                    case "fp32":
                        paradeeVariant = .fp32
                    default:
                        logger.warning("Unknown variant preference '\(arguments[i + 1])'; ignoring")
                    }
                    i += 1
                }
            case "--lexicon", "-l":
                if i + 1 < arguments.count {
                    lexiconPath = arguments[i + 1]
                    i += 1
                }
            case "--backend":
                if i + 1 < arguments.count {
                    let value = arguments[i + 1].lowercased()
                    switch value {
                    case "pocket", "pockettts":
                        backend = .pocketTts
                    case "pocket-small", "pocketsmall", "pocket-tts-small", "pockettts-small":
                        backend = .pocketTtsSmall
                    case "kokoro-ane", "kokoroane", "kokoro", "lai":
                        backend = .kokoroAne
                    case "styletts2", "style-tts2", "stts2":
                        backend = .styletts2
                    case "supertonic3", "supertonic-3", "sup3":
                        backend = .supertonic3
                    case "luxtts", "lux-tts", "lux", "zipvoice":
                        #if LuxTTS
                        backend = .luxtts
                        #else
                        failWithoutLuxTts("--backend \(value)")
                        #endif
                    case "neutts", "neutts-2e", "neutts2e":
                        backend = .neuTts
                    case "inflect", "inflect-v2":
                        backend = .inflect
                    case "inflect-micro":
                        backend = .inflect
                        inflectVariant = .micro
                    case "inflect-nano":
                        backend = .inflect
                        inflectVariant = .nano
                    case "chatterbox", "chatterbox-mtl", "chatterbox-multilingual":
                        backend = .chatterbox
                    case "chatterbox-nano":
                        backend = .chatterboxNano
                    case "paradee", "paradee-8m":
                        backend = .paradee
                    default:
                        logger.warning("Unknown backend '\(arguments[i + 1])'; using kokoro-ane")
                    }
                    i += 1
                }
            case "--lang":
                if i + 1 < arguments.count {
                    supertonicLanguage = arguments[i + 1].lowercased()
                    i += 1
                }
            case "--voice-style":
                if i + 1 < arguments.count {
                    supertonicVoiceStylePath = arguments[i + 1]
                    i += 1
                }
            case "--ve-variant", "--vector-estimator":
                if i + 1 < arguments.count {
                    let raw = arguments[i + 1].lowercased()
                    if let v = Self.parseSupertonicVE(raw) {
                        supertonicVE = v
                    } else {
                        logger.warning(
                            "Unknown --ve-variant '\(raw)'; using fp16. "
                                + "Valid: fp16, int8/int6/int4 (ANE), dyn-int8/dyn-int6/dyn-int4.")
                    }
                    i += 1
                }
            case "--paradee-version":
                if i + 1 < arguments.count {
                    let raw = arguments[i + 1].lowercased()
                    if let v = ParadeeVersion(rawValue: raw.hasPrefix("v") ? String(raw.dropFirst()) : raw) {
                        paradeeVersion = v
                    } else {
                        logger.warning(
                            "Unknown --paradee-version '\(arguments[i + 1])'; using 1.3. Valid: 1.0, 1.2, 1.3.")
                    }
                    i += 1
                }
            case "--total-steps":
                if i + 1 < arguments.count, let v = Int(arguments[i + 1]) {
                    supertonicTotalSteps = v
                    i += 1
                }
            case "--speed":
                if i + 1 < arguments.count, let v = Float(arguments[i + 1]) {
                    supertonicSpeed = v
                    #if LuxTTS
                    luxttsSpeed = v
                    #endif
                    paradeeSpeed = v
                    i += 1
                }
            #if LuxTTS
            case "--prompt-audio":
                if i + 1 < arguments.count {
                    luxttsPromptAudioPath = arguments[i + 1]
                    i += 1
                }
            case "--prompt-text":
                if i + 1 < arguments.count {
                    luxttsPromptText = arguments[i + 1]
                    i += 1
                }
            case "--redraws":
                if i + 1 < arguments.count, let v = Int(arguments[i + 1]), v >= 0 {
                    luxttsRedraws = v
                    i += 1
                }
            #else
            case "--prompt-audio", "--prompt-text", "--redraws":
                failWithoutLuxTts(argument)
            #endif
            case "--temperature":
                if i + 1 < arguments.count, let v = Float(arguments[i + 1]) {
                    pocketTemperature = v
                    i += 1
                }
            case "--silence":
                if i + 1 < arguments.count, let v = Float(arguments[i + 1]) {
                    supertonicSilence = v
                    i += 1
                }
            case "--max-chunk-length":
                if i + 1 < arguments.count, let v = Int(arguments[i + 1]), v > 0 {
                    supertonicMaxChunkLength = v
                    i += 1
                }
            case "--alpha":
                if i + 1 < arguments.count, let v = Float(arguments[i + 1]) {
                    styletts2Alpha = v
                    i += 1
                }
            case "--beta":
                if i + 1 < arguments.count, let v = Float(arguments[i + 1]) {
                    styletts2Beta = v
                    i += 1
                }
            case "--ipa":
                if i + 1 < arguments.count {
                    styletts2Ipa = arguments[i + 1]
                    i += 1
                }
            case "--reference":
                if i + 1 < arguments.count {
                    styletts2ReferencePath = arguments[i + 1]
                    i += 1
                }
            case "--seed":
                if i + 1 < arguments.count, let parsed = UInt64(arguments[i + 1]) {
                    styletts2Seed = parsed
                    pocketSeed = parsed
                    #if LuxTTS
                    luxttsSeed = parsed
                    #endif
                    neuttsSeed = parsed
                    chatterboxSeed = parsed
                    paradeeSeed = parsed
                    i += 1
                }
            case "--emotion":
                if i + 1 < arguments.count {
                    neuttsEmotion = arguments[i + 1].lowercased()
                    i += 1
                }
            case "--cpu-only":
                cpuOnly = true
            case "--extended-output":
                // chatterbox-nano: N1000/T2000 S3Gen bucket (~30 s per call).
                nanoCapacity = .extended
            case "--text":
                if i + 1 < arguments.count {
                    text = arguments[i + 1]
                    i += 1
                }
            case "--auto-download":
                // No-op: downloads are always ensured by the CLI. Accepted
                // for backward compatibility with documented examples.
                ()
            case "--no-deess":
                deEss = false
            case "--clone-voice":
                if i + 1 < arguments.count {
                    cloneVoicePath = arguments[i + 1]
                    i += 1
                }
            case "--voice-file":
                if i + 1 < arguments.count {
                    voiceFilePath = arguments[i + 1]
                    i += 1
                }
            case "--save-voice":
                if i + 1 < arguments.count {
                    saveVoicePath = arguments[i + 1]
                    i += 1
                }
            case "--compute-units":
                if i + 1 < arguments.count {
                    switch arguments[i + 1].lowercased() {
                    case "default": pocketComputeUnits = .default
                    case "no-ane", "avoid-ane": pocketComputeUnits = .avoidNeuralEngine
                    case "all": pocketComputeUnits = .uniform(.all)
                    case "cpu-gpu", "gpu": pocketComputeUnits = .uniform(.cpuAndGPU)
                    case "cpu-ane", "ane": pocketComputeUnits = .uniform(.cpuAndNeuralEngine)
                    case "cpu-only", "cpu": pocketComputeUnits = .uniform(.cpuOnly)
                    default:
                        logger.error(
                            "Unknown --compute-units '\(arguments[i + 1])'. Supported: default, no-ane, all, cpu-gpu, cpu-ane, cpu-only"
                        )
                        return
                    }
                    i += 1
                }
            case "--placement":
                if i + 1 < arguments.count {
                    let raw = arguments[i + 1].lowercased()
                    if let parsed = PocketTtsModelPlacement(rawValue: raw) {
                        pocketPlacement = parsed
                    } else {
                        logger.error(
                            "Unknown PocketTTS placement '\(arguments[i + 1])'. Supported: gpu, ane, ane-state"
                        )
                        return
                    }
                    i += 1
                }
            case "--model":
                if i + 1 < arguments.count {
                    guard let parsed = PocketTtsSmallModel(name: arguments[i + 1]) else {
                        logger.error(
                            "Unknown small Pocket TTS model '\(arguments[i + 1])'. Supported: "
                                + PocketTtsSmallModel.allCases.map(\.rawValue).joined(separator: ", ")
                                + " (aliases 18m, 7m, 2m, 18m-refl, 7m-refl, 2m-refl, phonon)")
                        return
                    }
                    pocketSmallModel = parsed
                    i += 1
                }
            case "--mimi":
                if i + 1 < arguments.count {
                    let raw = arguments[i + 1].lowercased()
                    if let parsed = PocketTtsSmallMimiPrecision(rawValue: raw) {
                        pocketSmallMimi = parsed
                    } else if raw == "fp16" || raw == "fused" {
                        pocketSmallMimi = .fp16Fused
                    } else {
                        logger.error(
                            "Unknown --mimi '\(arguments[i + 1])'. Supported: "
                                + PocketTtsSmallMimiPrecision.allCases.map(\.rawValue).joined(separator: ", "))
                        return
                    }
                    i += 1
                }
            case "--language":
                if i + 1 < arguments.count {
                    let raw = arguments[i + 1].lowercased()
                    if let parsed = PocketTtsLanguage(rawValue: raw) {
                        pocketLanguage = parsed
                    } else {
                        let supported = PocketTtsLanguage.allCases
                            .map { $0.rawValue }
                            .joined(separator: ", ")
                        logger.error(
                            "Unknown PocketTTS language '\(arguments[i + 1])'. Supported: \(supported)"
                        )
                        return
                    }
                    i += 1
                }
            default:
                if text == nil {
                    text = argument
                } else {
                    logger.warning("Ignoring unexpected argument '\(argument)'")
                }
            }
            i += 1
        }

        guard let text = text else {
            printUsage()
            return
        }

        switch backend {
        case .pocketTtsSmall:
            await runPocketTtsSmall(
                text: text, output: output, voice: voice, deEss: deEss,
                model: pocketSmallModel, seed: pocketSeed,
                temperature: arguments.contains("--temperature") ? pocketTemperature : nil,
                computeUnits: pocketComputeUnits, mimiPrecision: pocketSmallMimi)
        case .pocketTts:
            await runPocketTts(
                text: text, output: output, voice: voice, deEss: deEss,
                metricsPath: metricsPath, cloneVoicePath: cloneVoicePath,
                voiceFilePath: voiceFilePath, saveVoicePath: saveVoicePath,
                language: pocketLanguage, seed: pocketSeed,
                placement: pocketPlacement, computeUnits: pocketComputeUnits,
                temperature: pocketTemperature)
        case .kokoroAne:
            await runKokoroAne(
                text: text, output: output, voice: voice, metricsPath: metricsPath,
                variant: kokoroAneVariant, version: kokoroVersion, lexiconPath: lexiconPath,
                treatAsPhonemes: treatAsPhonemes, pauses: kokoroPauses)
        case .styletts2:
            await runStyleTTS2(
                text: text, ipa: styletts2Ipa,
                referencePath: styletts2ReferencePath,
                output: output,
                alpha: styletts2Alpha, beta: styletts2Beta,
                seed: styletts2Seed,
                metricsPath: metricsPath,
                cpuOnly: cpuOnly)
        case .supertonic3:
            await runSupertonic3(
                text: text, output: output, language: supertonicLanguage,
                voiceStylePath: supertonicVoiceStylePath, voiceName: voice,
                totalSteps: supertonicTotalSteps, speed: supertonicSpeed,
                silenceDuration: supertonicSilence,
                maxChunkLength: supertonicMaxChunkLength,
                vectorEstimator: supertonicVE,
                metricsPath: metricsPath, cpuOnly: cpuOnly)
        #if LuxTTS
        case .luxtts:
            await runLuxTts(
                text: text, output: output,
                promptAudioPath: luxttsPromptAudioPath,
                promptText: luxttsPromptText,
                treatAsPhonemes: treatAsPhonemes,
                speed: luxttsSpeed, seed: luxttsSeed, redraws: luxttsRedraws,
                metricsPath: metricsPath)
        #endif
        case .neuTts:
            await runNeuTts(
                text: text, output: output, voice: voice,
                emotion: neuttsEmotion, seed: neuttsSeed,
                metricsPath: metricsPath)
        case .inflect:
            await runInflect(
                text: text, output: output,
                variant: inflectVariant, treatAsPhonemes: treatAsPhonemes,
                seed: pocketSeed ?? 0,
                metricsPath: metricsPath, cpuOnly: cpuOnly)
        case .chatterbox:
            await runChatterbox(
                text: text, output: output, language: supertonicLanguage,
                seed: chatterboxSeed, metricsPath: metricsPath)
        case .chatterboxNano:
            await runChatterboxNano(
                text: text, output: output, capacity: nanoCapacity,
                seed: chatterboxSeed, metricsPath: metricsPath)
        case .paradee:
            await runParadee(
                text: text, output: output, version: paradeeVersion, variant: paradeeVariant,
                voice: voice, treatAsPhonemes: treatAsPhonemes, speed: paradeeSpeed, seed: paradeeSeed,
                metricsPath: metricsPath)
        }
    }

    /// Run Paradee-8M TTS. With `--phonemes` the positional text is treated as
    /// a phoneme string and bypasses the text frontend.
    private static func runParadee(
        text: String, output: String,
        version: ParadeeVersion, variant: ParadeeVariant,
        voice voiceName: String, treatAsPhonemes: Bool,
        speed: Float, seed: UInt64,
        metricsPath: String?
    ) async {
        do {
            guard let voice = ParadeeVoice(rawValue: voiceName), version.voices.contains(voice) else {
                print(
                    "Paradee \(version.rawValue) has no voice '\(voiceName)'. Voices: "
                        + version.voices.map(\.rawValue).joined(separator: ", "))
                exit(1)
            }
            let tStart = Date()
            let manager = ParadeeManager(version: version, variant: variant)

            let tLoad0 = Date()
            try await manager.initialize(voices: [voice])
            let tLoad1 = Date()

            logger.info(
                "Paradee \(version.rawValue) \(variant.rawValue) \(voice.rawValue) "
                    + "\(treatAsPhonemes ? "phoneme" : "text") synthesis")
            let tSynth0 = Date()
            let samples =
                treatAsPhonemes
                ? try await manager.synthesize(phonemes: text, voice: voice, speed: speed, noiseSeed: seed)
                : try await manager.synthesize(text: text, voice: voice, speed: speed, noiseSeed: seed)
            let tSynth1 = Date()

            let outURL = resolveInputURL(output)
            try FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            let wav = try AudioWAV.data(
                from: samples, sampleRate: Double(ParadeeConstants.sampleRate), normalize: false)
            try wav.write(to: outURL)

            let loadS = tLoad1.timeIntervalSince(tLoad0)
            let synthS = tSynth1.timeIntervalSince(tSynth0)
            let totalS = tSynth1.timeIntervalSince(tStart)
            let audioSecs = Double(samples.count) / Double(ParadeeConstants.sampleRate)
            let rtfx = synthS > 0 ? audioSecs / synthS : 0

            logger.info("Paradee synthesis complete")
            logger.info("  Load: \(String(format: "%.3f", loadS))s")
            logger.info("  Synthesis: \(String(format: "%.3f", synthS))s")
            logger.info("  Audio: \(String(format: "%.3f", audioSecs))s")
            logger.info("  RTFx: \(String(format: "%.2f", rtfx))x")
            logger.info("  Total: \(String(format: "%.3f", totalS))s")
            logger.info("  Output: \(outURL.path)")

            if let metricsPath {
                let metricsDict: [String: Any] = [
                    "backend": "paradee-\(version.rawValue)-\(variant.rawValue)",
                    "voice": voice.rawValue,
                    "text": text,
                    "phonemes_mode": treatAsPhonemes,
                    "speed": Double(speed),
                    "seed": seed,
                    "output": outURL.path,
                    "model_load_time_s": loadS,
                    "inference_time_s": synthS,
                    "audio_duration_s": audioSecs,
                    "realtime_speed": rtfx,
                    "total_time_s": totalS,
                ]
                let artifactsRoot = try ensureArtifactsRoot()
                let mURL = resolveOutputURL(
                    metricsPath, artifactsRoot: artifactsRoot, expectsDirectory: false)
                try FileManager.default.createDirectory(
                    at: mURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                let json = try JSONSerialization.data(
                    withJSONObject: metricsDict, options: [.prettyPrinted])
                try json.write(to: mURL)
                logger.info("Metrics saved: \(mURL.path)")
            }
        } catch {
            logger.error("Paradee Error: \(error)")
            print("Paradee failed: \(error)")
            exit(1)
        }
    }

    /// Run Inflect v2 (Micro / Nano) TTS. With `--phonemes` the positional
    /// text is treated as an espeak-style IPA string and fed straight to the
    /// synthesizer (bypassing the Misaki + BART G2P frontend).
    private static func runInflect(
        text: String, output: String,
        variant: InflectVariant, treatAsPhonemes: Bool,
        seed: UInt64,
        metricsPath: String?, cpuOnly: Bool
    ) async {
        do {
            let tStart = Date()
            let computeUnits: MLComputeUnits = cpuOnly ? .cpuOnly : .cpuAndGPU
            let manager = InflectManager(variant: variant, computeUnits: computeUnits)

            let tLoad0 = Date()
            try await manager.initialize()
            let tLoad1 = Date()

            logger.info("Inflect \(variant.rawValue) \(treatAsPhonemes ? "IPA" : "text") synthesis")
            let tSynth0 = Date()
            let samples =
                treatAsPhonemes
                ? try await manager.synthesize(ipa: text, noiseSeed: seed)
                : try await manager.synthesize(text: text, noiseSeed: seed)
            let tSynth1 = Date()

            let outURL = resolveInputURL(output)
            try FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            let wav = try AudioWAV.data(
                from: samples, sampleRate: Double(InflectConstants.sampleRate))
            try wav.write(to: outURL)

            let loadS = tLoad1.timeIntervalSince(tLoad0)
            let synthS = tSynth1.timeIntervalSince(tSynth0)
            let totalS = tSynth1.timeIntervalSince(tStart)
            let audioSecs = Double(samples.count) / Double(InflectConstants.sampleRate)
            let rtfx = synthS > 0 ? audioSecs / synthS : 0

            logger.info("Inflect synthesis complete")
            logger.info("  Load: \(String(format: "%.3f", loadS))s")
            logger.info("  Synthesis: \(String(format: "%.3f", synthS))s")
            logger.info("  Audio: \(String(format: "%.3f", audioSecs))s")
            logger.info("  RTFx: \(String(format: "%.2f", rtfx))x")
            logger.info("  Total: \(String(format: "%.3f", totalS))s")
            logger.info("  Output: \(outURL.path)")

            if let metricsPath {
                let metricsDict: [String: Any] = [
                    "backend": "inflect-\(variant.rawValue)",
                    "text": text,
                    "phonemes_mode": treatAsPhonemes,
                    "seed": seed,
                    "output": outURL.path,
                    "model_load_time_s": loadS,
                    "inference_time_s": synthS,
                    "audio_duration_s": audioSecs,
                    "realtime_speed": rtfx,
                    "total_time_s": totalS,
                ]
                let artifactsRoot = try ensureArtifactsRoot()
                let mURL = resolveOutputURL(
                    metricsPath, artifactsRoot: artifactsRoot, expectsDirectory: false)
                try FileManager.default.createDirectory(
                    at: mURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                let json = try JSONSerialization.data(
                    withJSONObject: metricsDict, options: [.prettyPrinted])
                try json.write(to: mURL)
                logger.info("Metrics saved: \(mURL.path)")
            }
        } catch {
            logger.error("Inflect Error: \(error)")
            print("Inflect failed: \(error)")
            exit(1)
        }
    }

    #if LuxTTS
    /// Run LuxTTS zero-shot voice cloning. Requires `--prompt-audio`.
    /// Text mode (default): the positional text and `--prompt-text` are
    /// raw English, phonemized in-process (`LuxTtsG2p`). If `--prompt-text`
    /// is omitted the prompt clip is transcribed with Parakeet ASR (models
    /// download on first use). With `--phonemes`, both the text and
    /// `--prompt-text` are espeak IPA (en-us) from the `tokens.txt` set.
    private static func runLuxTts(
        text: String, output: String,
        promptAudioPath: String?, promptText: String?,
        treatAsPhonemes: Bool,
        speed: Float, seed: UInt64, redraws: Int,
        metricsPath: String?
    ) async {
        guard let promptAudioPath else {
            logger.error("luxtts backend requires --prompt-audio <clip.wav>")
            exit(1)
        }
        if treatAsPhonemes && promptText == nil {
            logger.error(
                "luxtts --phonemes requires --prompt-text (espeak IPA of the prompt "
                    + "clip); ASR prompt transcription is only available in text mode")
            exit(1)
        }
        do {
            let tStart = Date()
            let manager = LuxTtsManager()

            let promptURL = resolveInputURL(promptAudioPath)
            logger.info("LuxTTS prompt audio: \(promptURL.path)")
            logger.info(
                "LuxTTS speed=\(String(format: "%.2f", speed)) seed=\(seed)")

            // Prompt transcription (ASR) is independent of the TTS models and
            // only needs the prompt URL, so resolve it before loading the
            // synthesis stages. On failure, point the user at --prompt-text so
            // they can skip ASR entirely.
            let resolvedPromptText: String
            if let promptText {
                resolvedPromptText = promptText
            } else {
                do {
                    resolvedPromptText = try await transcribeLuxTtsPrompt(promptURL)
                } catch {
                    logger.error(
                        "Prompt transcription failed; pass --prompt-text to skip ASR: \(error)")
                    throw error
                }
            }

            let tLoad0 = Date()
            try await manager.initialize()
            let tLoad1 = Date()

            let tSynth0 = Date()
            let result: LuxTtsSynthesisResult
            if treatAsPhonemes {
                result = try await manager.synthesize(
                    phonemes: text,
                    promptAudio: promptURL,
                    promptPhonemes: resolvedPromptText,
                    speed: speed,
                    seed: seed,
                    maxRedraws: redraws)
            } else {
                result = try await manager.synthesize(
                    text: text,
                    promptAudio: promptURL,
                    promptText: resolvedPromptText,
                    speed: speed,
                    seed: seed,
                    maxRedraws: redraws)
            }
            let tSynth1 = Date()

            let outURL = resolveInputURL(output)
            try FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(),
                withIntermediateDirectories: true)
            // No peak normalization: the output level carries the
            // prompt-matched loudness (upstream rms_norm contract).
            let wav = try AudioWAV.data(
                from: result.samples,
                sampleRate: Double(result.sampleRate),
                normalize: false)
            try wav.write(to: outURL)

            let loadS = tLoad1.timeIntervalSince(tLoad0)
            let synthS = tSynth1.timeIntervalSince(tSynth0)
            let totalS = tSynth1.timeIntervalSince(tStart)
            let audioSecs = Double(result.samples.count) / Double(result.sampleRate)
            let rtfx = synthS > 0 ? audioSecs / synthS : 0
            let sumSquares = result.samples.reduce(Double(0)) { $0 + Double($1) * Double($1) }
            let rms = result.samples.isEmpty ? 0 : (sumSquares / Double(result.samples.count)).squareRoot()

            logger.info("LuxTTS synthesis complete")
            logger.info("  Load: \(String(format: "%.3f", loadS))s")
            logger.info("  Synthesis: \(String(format: "%.3f", synthS))s")
            logger.info(
                "  Audio: \(String(format: "%.3f", audioSecs))s "
                    + "(\(result.samples.count) samples @ \(result.sampleRate) Hz)")
            logger.info(
                "  Frames: prompt=\(result.promptFrames) "
                    + "generated=\(result.generatedFrames) total=\(result.featuresLength)")
            logger.info("  Re-draws: \(result.redraws), residual pauses: \(result.residualPauses)")
            logger.info("  RMS: \(String(format: "%.5f", rms))")
            logger.info("  RTFx: \(String(format: "%.2f", rtfx))x")
            logger.info("  Total: \(String(format: "%.3f", totalS))s")
            logger.info("  Output: \(outURL.path)")

            if let metricsPath {
                let metricsDict: [String: Any] = [
                    "backend": "luxtts",
                    "text": text,
                    "prompt_audio": promptURL.path,
                    "speed": Double(speed),
                    "seed": seed,
                    "output": outURL.path,
                    "model_load_time_s": loadS,
                    "inference_time_s": synthS,
                    "audio_duration_s": audioSecs,
                    "audio_samples": result.samples.count,
                    "audio_rms": rms,
                    "prompt_frames": result.promptFrames,
                    "generated_frames": result.generatedFrames,
                    "realtime_speed": rtfx,
                    "total_time_s": totalS,
                ]
                let artifactsRoot = try ensureArtifactsRoot()
                let mURL = resolveOutputURL(
                    metricsPath, artifactsRoot: artifactsRoot, expectsDirectory: false)
                try FileManager.default.createDirectory(
                    at: mURL.deletingLastPathComponent(),
                    withIntermediateDirectories: true)
                let json = try JSONSerialization.data(
                    withJSONObject: metricsDict, options: [.prettyPrinted])
                try json.write(to: mURL)
                logger.info("Metrics saved: \(mURL.path)")
            }
        } catch {
            logger.error("LuxTTS Error: \(error)")
            print("LuxTTS failed: \(error)")
            exit(1)
        }
    }

    /// Transcribe the LuxTTS prompt clip with Parakeet ASR (only invoked
    /// when `--prompt-text` is omitted, so TTS-only users never pay the
    /// ASR model download).
    private static func transcribeLuxTtsPrompt(_ promptURL: URL) async throws -> String {
        logger.info("--prompt-text not provided; transcribing prompt with Parakeet ASR…")
        let models = try await AsrModels.downloadAndLoad()
        let asrManager = AsrManager(config: .default)
        try await asrManager.loadModels(models)
        var decoderState = TdtDecoderState.make(
            decoderLayers: await asrManager.decoderLayerCount)
        let result = try await asrManager.transcribe(promptURL, decoderState: &decoderState)
        let transcript = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !transcript.isEmpty else {
            throw LuxTtsError.invalidPromptAudio(
                "ASR produced an empty transcript for \(promptURL.path); "
                    + "pass --prompt-text explicitly")
        }
        logger.info("Prompt transcript: \(transcript)")
        return transcript
    }
    #else
    static func failWithoutLuxTts(_ option: String) -> Never {
        // Write before exiting. Debug builds mirror AppLogger messages asynchronously.
        let message = "Error: \(option) requires the LuxTTS package trait.\n"
        try? FileHandle.standardError.write(contentsOf: Data(message.utf8))
        exit(1)
    }
    #endif

    /// Run PocketTTS in deterministic-seed mode through the session API,
    /// applying the same de-essing post-processing as the non-seed path.
    private static func runPocketSeededSynthesis(
        manager: PocketTtsManager,
        text: String,
        voice: String,
        voiceData: PocketTtsVoiceData?,
        seed: UInt64,
        deEss: Bool,
        temperature: Float?
    ) async throws -> Data {
        logger.info("PocketTTS deterministic mode: seed=\(seed)")
        let session = try await makePocketSeededSession(
            manager: manager, voice: voice, voiceData: voiceData, seed: seed,
            temperature: temperature)
        session.enqueue(text)
        session.finish()
        var allSamples: [Float] = []
        for try await frame in session.frames {
            allSamples.append(contentsOf: frame.samples)
        }
        if deEss {
            AudioPostProcessor.applyTtsPostProcessing(
                &allSamples,
                sampleRate: Float(PocketTtsConstants.audioSampleRate),
                deEssAmount: -3.0,
                smoothing: false)
        }
        return try AudioWAV.data(
            from: allSamples,
            sampleRate: Double(PocketTtsConstants.audioSampleRate))
    }

    /// Pick the right `makeSession` overload based on whether a custom
    /// `PocketTtsVoiceData` was supplied (cloned/loaded voice) or we should
    /// fall back to a named voice from the language pack.
    private static func makePocketSeededSession(
        manager: PocketTtsManager,
        voice: String,
        voiceData: PocketTtsVoiceData?,
        seed: UInt64,
        temperature: Float?
    ) async throws -> PocketTtsSession {
        if let voiceData = voiceData {
            return try await manager.makeSession(
                voiceData: voiceData,
                temperature: temperature,
                seed: seed)
        }
        return try await manager.makeSession(
            voice: voice,
            temperature: temperature,
            seed: seed)
    }

    /// `--backend pocket-small`: the 18m / 7m / 2m models through the MLState
    /// MLState package. Shipped voices only (no cloning yet).
    private static func runPocketTtsSmall(
        text: String, output: String, voice: String, deEss: Bool,
        model: PocketTtsSmallModel, seed: UInt64?, temperature: Float?,
        computeUnits: PocketTtsComputeUnits, mimiPrecision: PocketTtsSmallMimiPrecision
    ) async {
        guard #available(macOS 15.0, iOS 18.0, tvOS 18.0, *) else {
            logger.error("PocketTTS small models need macOS 15+/iOS 18+ (MLState)")
            return
        }
        do {
            let tStart = Date()
            let pocketVoice = voice == TtsConstants.recommendedVoice ? model.defaultVoice : voice
            // --compute-units steers the MLState functions (prefill / generate / generate_decode);
            // the fp32 Mimi decoder of the default mode is always CPU.
            let units: MLComputeUnits = computeUnits.flowLM ?? .cpuAndNeuralEngine
            let manager = PocketTtsSmallManager(
                model: model, defaultVoice: pocketVoice, computeUnits: units, mimiPrecision: mimiPrecision)
            logger.info("PocketTTS small model: \(model.rawValue), mimi \(mimiPrecision.rawValue)")
            let tLoad0 = Date()
            try await manager.initialize()
            let tLoad1 = Date()
            if let arch = await manager.arch {
                logger.info(
                    "  arch: d_model \(arch.dModel), \(arch.numLayers) layers, \(arch.numHeads)/\(arch.numKvHeads) heads, "
                        + "flow \(arch.flowType), eos threshold \(arch.eosThreshold), temperature \(temperature ?? arch.temperature)"
                )
            }
            let tSynth0 = Date()
            let wav = try await manager.synthesize(
                text: text, voice: pocketVoice, temperature: temperature, seed: seed, deEss: deEss)
            let tSynth1 = Date()

            let outURL = resolveInputURL(output)
            try FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try wav.write(to: outURL)

            let synthS = tSynth1.timeIntervalSince(tSynth0)
            let audioSecs = Double(max(0, wav.count - 44)) / (Double(PocketTtsConstants.audioSampleRate) * 2.0)
            logger.info("PocketTTS small synthesis complete")
            logger.info("  Load: \(String(format: "%.3f", tLoad1.timeIntervalSince(tLoad0)))s")
            logger.info("  Synthesis: \(String(format: "%.3f", synthS))s")
            logger.info("  Audio: \(String(format: "%.3f", audioSecs))s")
            logger.info("  RTFx: \(String(format: "%.2f", synthS > 0 ? audioSecs / synthS : 0))x")
            logger.info("  Total: \(String(format: "%.3f", tSynth1.timeIntervalSince(tStart)))s")
            logger.info("  Output: \(outURL.path)")
        } catch {
            logger.error("PocketTTS small synthesis failed: \(error)")
        }
    }

    private static func runPocketTts(
        text: String, output: String, voice: String, deEss: Bool,
        metricsPath: String?, cloneVoicePath: String?,
        voiceFilePath: String?, saveVoicePath: String?,
        language: PocketTtsLanguage,
        seed: UInt64? = nil,
        placement: PocketTtsModelPlacement = .gpu,
        computeUnits: PocketTtsComputeUnits = .default,
        temperature: Float? = nil
    ) async {
        do {
            let tStart = Date()
            let pocketVoice =
                voice == TtsConstants.recommendedVoice
                ? PocketTtsConstants.defaultVoice : voice
            let manager = PocketTtsManager(
                defaultVoice: pocketVoice, language: language, placement: placement,
                computeUnits: computeUnits)
            logger.info(
                "PocketTTS language: \(language.rawValue), placement: \(placement.rawValue)")

            let tLoad0 = Date()
            try await manager.initialize()
            let tLoad1 = Date()

            // Handle voice cloning options
            var voiceData: PocketTtsVoiceData? = nil

            if let cloneVoicePath = cloneVoicePath {
                let cloneURL = resolveInputURL(cloneVoicePath)
                logger.info("Cloning voice from: \(cloneURL.path)")
                voiceData = try await manager.cloneVoice(from: cloneURL)
                logger.info("Voice cloned successfully")

                if let saveVoicePath = saveVoicePath {
                    let saveURL = resolveInputURL(saveVoicePath)
                    try manager.saveClonedVoice(voiceData!, to: saveURL)
                    logger.info("Saved cloned voice to: \(saveURL.path)")
                }
            } else if let voiceFilePath = voiceFilePath {
                let voiceURL = resolveInputURL(voiceFilePath)
                logger.info("Loading voice from: \(voiceURL.path)")
                voiceData = try manager.loadClonedVoice(from: voiceURL)
                logger.info("Voice loaded successfully")
            }

            let tSynth0 = Date()
            let wav: Data
            if let seed = seed {
                wav = try await runPocketSeededSynthesis(
                    manager: manager,
                    text: text,
                    voice: pocketVoice,
                    voiceData: voiceData,
                    seed: seed,
                    deEss: deEss,
                    temperature: temperature)
            } else if let voiceData = voiceData {
                wav = try await manager.synthesize(
                    text: text, voiceData: voiceData, temperature: temperature, deEss: deEss)
            } else {
                wav = try await manager.synthesize(
                    text: text, voice: pocketVoice, temperature: temperature, deEss: deEss)
            }
            let tSynth1 = Date()

            let outURL = resolveInputURL(output)
            try FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(),
                withIntermediateDirectories: true)
            try wav.write(to: outURL)

            let loadS = tLoad1.timeIntervalSince(tLoad0)
            let synthS = tSynth1.timeIntervalSince(tSynth0)
            let totalS = tSynth1.timeIntervalSince(tStart)
            let sampleRate = Double(PocketTtsConstants.audioSampleRate)
            let payload = max(0, wav.count - 44)
            let audioSecs = Double(payload) / (sampleRate * 2.0)
            let rtfx = synthS > 0 ? audioSecs / synthS : 0

            logger.info("PocketTTS synthesis complete")
            logger.info("  Load: \(String(format: "%.3f", loadS))s")
            logger.info("  Synthesis: \(String(format: "%.3f", synthS))s")
            logger.info("  Audio: \(String(format: "%.3f", audioSecs))s")
            logger.info("  RTFx: \(String(format: "%.2f", rtfx))x")
            logger.info("  Total: \(String(format: "%.3f", totalS))s")
            logger.info("  Output: \(outURL.path)")

            // ASR round-trip evaluation
            if metricsPath != nil {
                logger.info("--- Running ASR for TTS→STT evaluation ---")
                var asrHypothesis: String? = nil
                var werValue: Double? = nil

                do {
                    let asrModels = try await AsrModels.downloadAndLoad()
                    let asr = AsrManager()
                    try await asr.loadModels(asrModels)

                    var decoderState = TdtDecoderState.make(decoderLayers: await asr.decoderLayerCount)
                    let transcription = try await asr.transcribe(outURL, decoderState: &decoderState)
                    asrHypothesis = transcription.text

                    let werMetrics = WERCalculator.calculateWERMetrics(
                        hypothesis: transcription.text, reference: text)
                    werValue = werMetrics.wer

                    logger.info("Reference:  \(text)")
                    logger.info("Hypothesis: \(transcription.text)")
                    logger.info(String(format: "WER: %.1f%%", werValue! * 100))

                    await asr.cleanup()
                } catch {
                    logger.warning("ASR evaluation failed: \(error.localizedDescription)")
                }

                if let metricsPath {
                    var metricsDict: [String: Any] = [
                        "backend": "pockettts",
                        "text": text,
                        "voice": pocketVoice,
                        "output": outURL.path,
                        "model_load_time_s": loadS,
                        "inference_time_s": synthS,
                        "audio_duration_s": audioSecs,
                        "realtime_speed": rtfx,
                        "total_time_s": totalS,
                    ]
                    if let asrHypothesis {
                        metricsDict["asr_hypothesis"] = asrHypothesis
                    }
                    if let werValue {
                        metricsDict["wer"] = werValue
                    }

                    let artifactsRoot = try ensureArtifactsRoot()
                    let mURL = resolveOutputURL(
                        metricsPath, artifactsRoot: artifactsRoot, expectsDirectory: false)
                    try FileManager.default.createDirectory(
                        at: mURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                    let json = try JSONSerialization.data(
                        withJSONObject: metricsDict, options: [.prettyPrinted])
                    try json.write(to: mURL)
                    logger.info("Metrics saved: \(mURL.path)")
                }
            }
        } catch {
            logger.error("PocketTTS Error: \(error)")
            print("PocketTTS failed: \(error)")
            exit(1)
        }
    }

    private static func runKokoroAne(
        text: String, output: String, voice: String, metricsPath: String?,
        variant: KokoroAneVariant, version: KokoroAneVersion, lexiconPath: String?, treatAsPhonemes: Bool,
        pauses: [Character: Duration]
    ) async {
        do {
            let tStart = Date()
            // When the caller didn't pass `--voice`, pick the variant default
            // (af_heart for English, zf_001 for Mandarin) instead of the
            // shared TtsConstants.recommendedVoice (which is af_heart and
            // wouldn't exist in the Mandarin bundle).
            let resolvedVoice =
                voice == TtsConstants.recommendedVoice
                ? variant.defaultVoice : voice
            let manager = KokoroAneManager(
                variant: variant, defaultVoice: resolvedVoice, version: version)

            // --lexicon is Mandarin-only. For English, log + ignore so users
            // aren't silently surprised by a flag with no effect.
            if let lexiconPath {
                switch variant {
                case .mandarin:
                    if let lex = try loadMandarinLexicon(from: lexiconPath) {
                        await manager.setMandarinCustomLexicon(lex)
                    }
                case .english, .japanese, .spanish, .french:
                    logger.warning(
                        "--lexicon ignored: only the KokoroAne Mandarin variant "
                            + "supports a custom lexicon.")
                }
            }

            await manager.setPunctuationPauses(pauses)

            let tLoad0 = Date()
            try await manager.initialize()
            let tLoad1 = Date()

            let tSynth0 = Date()
            // synthesizeDetailed handles every variant's text frontend. With
            // --phonemes, bypass G2P and feed a pre-computed phoneme string.
            let detailed: KokoroAneSynthesisResult
            if treatAsPhonemes {
                detailed = try await manager.synthesizeFromPhonemesDetailed(
                    text, voice: resolvedVoice, speed: 1.0)
            } else {
                detailed = try await manager.synthesizeDetailed(
                    text: text, voice: resolvedVoice, speed: 1.0)
            }
            // Native level for all variants — matches the PyTorch reference
            // now that KokoroTail_v2 carries the COLA-corrected iSTFT (#852).
            let wav = try AudioWAV.data(
                from: detailed.samples,
                sampleRate: Double(detailed.sampleRate),
                normalize: false)
            let tSynth1 = Date()

            let outURL = resolveInputURL(output)
            try FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(),
                withIntermediateDirectories: true)
            try wav.write(to: outURL)

            let loadS = tLoad1.timeIntervalSince(tLoad0)
            let synthS = tSynth1.timeIntervalSince(tSynth0)
            let totalS = tSynth1.timeIntervalSince(tStart)
            let audioSecs = Double(detailed.samples.count) / Double(detailed.sampleRate)
            let rtfx = synthS > 0 ? audioSecs / synthS : 0

            logger.info("KokoroAne synthesis complete")
            logger.info("  Load: \(String(format: "%.3f", loadS))s")
            logger.info("  Synthesis: \(String(format: "%.3f", synthS))s")
            logger.info("  Audio: \(String(format: "%.3f", audioSecs))s")
            logger.info("  RTFx: \(String(format: "%.2f", rtfx))x")
            logger.info("  Total: \(String(format: "%.3f", totalS))s")
            logger.info("  Output: \(outURL.path)")
            if !treatAsPhonemes {
                if let normalizedText = detailed.normalizedText {
                    logger.info("  Normalized: \(normalizedText)")
                }
                logger.info("  Phonemes: \(detailed.phonemes)")
            }
            logger.info(
                "  Stages (ms): albert=\(String(format: "%.1f", detailed.timings.albert))"
                    + " postAlbert=\(String(format: "%.1f", detailed.timings.postAlbert))"
                    + " alignment=\(String(format: "%.1f", detailed.timings.alignment))"
                    + " prosody=\(String(format: "%.1f", detailed.timings.prosody))"
                    + " noise=\(String(format: "%.1f", detailed.timings.noise))"
                    + " vocoder=\(String(format: "%.1f", detailed.timings.vocoder))"
                    + " tail=\(String(format: "%.1f", detailed.timings.tail))"
                    + " nativeSource=\(String(format: "%.1f", detailed.timings.nativeSource))"
                    + " decoder=\(String(format: "%.1f", detailed.timings.decoder))"
                    + " generator=\(String(format: "%.1f", detailed.timings.generator))"
                    + " fastVocoder=\(detailed.usedFastVocoder)"
                    + " total=\(String(format: "%.1f", detailed.timings.totalMs))"
            )

            // ASR round-trip evaluation (only when metrics requested).
            guard let metricsPath else { return }

            logger.info("--- Running ASR for TTS→STT evaluation ---")
            var asrHypothesis: String? = nil
            var werValue: Double? = nil

            do {
                let asrModels = try await AsrModels.downloadAndLoad()
                let asr = AsrManager()
                try await asr.loadModels(asrModels)

                var decoderState = TdtDecoderState.make(
                    decoderLayers: await asr.decoderLayerCount)
                let transcription = try await asr.transcribe(
                    outURL, decoderState: &decoderState)
                asrHypothesis = transcription.text

                let werMetrics = WERCalculator.calculateWERMetrics(
                    hypothesis: transcription.text, reference: text)
                werValue = werMetrics.wer

                logger.info("Reference:  \(text)")
                logger.info("Hypothesis: \(transcription.text)")
                logger.info(String(format: "WER: %.1f%%", werValue! * 100))

                await asr.cleanup()
            } catch {
                logger.warning("ASR evaluation failed: \(error.localizedDescription)")
            }

            var metricsDict: [String: Any] = [
                "backend": "kokoro-ane",
                "text": text,
                "voice": resolvedVoice,
                "output": outURL.path,
                "model_load_time_s": loadS,
                "inference_time_s": synthS,
                "audio_duration_s": audioSecs,
                "realtime_speed": rtfx,
                "total_time_s": totalS,
                "encoder_tokens": detailed.encoderTokens,
                "acoustic_frames": detailed.acousticFrames,
                "stage_timings_ms": [
                    "albert": detailed.timings.albert,
                    "post_albert": detailed.timings.postAlbert,
                    "alignment": detailed.timings.alignment,
                    "prosody": detailed.timings.prosody,
                    "noise": detailed.timings.noise,
                    "vocoder": detailed.timings.vocoder,
                    "tail": detailed.timings.tail,
                    "total": detailed.timings.totalMs,
                ],
            ]
            if let asrHypothesis {
                metricsDict["asr_hypothesis"] = asrHypothesis
            }
            if let werValue {
                metricsDict["wer"] = werValue
            }

            let artifactsRoot = try ensureArtifactsRoot()
            let mURL = resolveOutputURL(
                metricsPath, artifactsRoot: artifactsRoot, expectsDirectory: false)
            try FileManager.default.createDirectory(
                at: mURL.deletingLastPathComponent(),
                withIntermediateDirectories: true)
            let json = try JSONSerialization.data(
                withJSONObject: metricsDict, options: [.prettyPrinted])
            try json.write(to: mURL)
            logger.info("Metrics saved: \(mURL.path)")
        } catch {
            logger.error("KokoroAne Error: \(error)")
            print("KokoroAne failed: \(error)")
            exit(1)
        }
    }

    /// Run StyleTTS2 LibriTTS zero-shot TTS. Requires a reference audio
    /// file (any sample rate / channel layout — resampled to 24 kHz mono
    /// internally) and either a text prompt or a pre-computed IPA string.
    private static func runStyleTTS2(
        text: String, ipa: String?,
        referencePath: String?,
        output: String,
        alpha: Float, beta: Float, seed: UInt64,
        metricsPath: String?, cpuOnly: Bool
    ) async {
        guard let referencePath else {
            logger.error(
                "styletts2 backend requires --reference <speaker-audio-file>")
            return
        }
        do {
            let tStart = Date()
            let computeUnits: MLComputeUnits = cpuOnly ? .cpuOnly : .cpuAndNeuralEngine
            let manager = StyleTTS2Manager(computeUnits: computeUnits)

            let tLoad0 = Date()
            try await manager.initialize()
            let tLoad1 = Date()

            let referenceURL = resolveInputURL(referencePath)
            logger.info("StyleTTS2 reference audio: \(referenceURL.path)")
            logger.info(
                "StyleTTS2 alpha=\(String(format: "%.2f", alpha)) "
                    + "beta=\(String(format: "%.2f", beta)) seed=\(seed)")

            let tSynth0 = Date()
            let samples: [Float]
            if let ipa, !ipa.isEmpty {
                logger.info("StyleTTS2 IPA override: \(ipa.prefix(60))…")
                samples = try await manager.synthesize(
                    ipa: ipa, referenceAudioURL: referenceURL,
                    alpha: alpha, beta: beta, noiseSeed: seed)
            } else {
                samples = try await manager.synthesize(
                    text: text, referenceAudioURL: referenceURL,
                    alpha: alpha, beta: beta, noiseSeed: seed)
            }
            let tSynth1 = Date()

            let outURL = resolveInputURL(output)
            try FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(),
                withIntermediateDirectories: true)
            let wav = try AudioWAV.data(
                from: samples,
                sampleRate: Double(StyleTTS2Constants.sampleRate))
            try wav.write(to: outURL)

            let loadS = tLoad1.timeIntervalSince(tLoad0)
            let synthS = tSynth1.timeIntervalSince(tSynth0)
            let totalS = tSynth1.timeIntervalSince(tStart)
            let audioSecs = Double(samples.count) / Double(StyleTTS2Constants.sampleRate)
            let rtfx = synthS > 0 ? audioSecs / synthS : 0

            logger.info("StyleTTS2 synthesis complete")
            logger.info("  Load: \(String(format: "%.3f", loadS))s")
            logger.info("  Synthesis: \(String(format: "%.3f", synthS))s")
            logger.info("  Audio: \(String(format: "%.3f", audioSecs))s")
            logger.info("  RTFx: \(String(format: "%.2f", rtfx))x")
            logger.info("  Total: \(String(format: "%.3f", totalS))s")
            logger.info("  Output: \(outURL.path)")

            if let metricsPath {
                let metricsDict: [String: Any] = [
                    "backend": "styletts2",
                    "text": text,
                    "reference": referenceURL.path,
                    "alpha": Double(alpha),
                    "beta": Double(beta),
                    "seed": seed,
                    "output": outURL.path,
                    "model_load_time_s": loadS,
                    "inference_time_s": synthS,
                    "audio_duration_s": audioSecs,
                    "realtime_speed": rtfx,
                    "total_time_s": totalS,
                ]
                let artifactsRoot = try ensureArtifactsRoot()
                let mURL = resolveOutputURL(
                    metricsPath, artifactsRoot: artifactsRoot, expectsDirectory: false)
                try FileManager.default.createDirectory(
                    at: mURL.deletingLastPathComponent(),
                    withIntermediateDirectories: true)
                let json = try JSONSerialization.data(
                    withJSONObject: metricsDict, options: [.prettyPrinted])
                try json.write(to: mURL)
                logger.info("Metrics saved: \(mURL.path)")
            }
        } catch {
            logger.error("StyleTTS2 Error: \(error)")
            print("StyleTTS2 failed: \(error)")
            exit(1)
        }
    }

    /// Run Supertonic-3 multilingual TTS. Voice comes from a built-in style
    /// (`--voice F1`..`M5`, downloaded on demand, default `M1`) or an explicit
    /// `--voice-style <file.json>`, which overrides `--voice`.
    /// Map a `--ve-variant` token to a `Supertonic3VectorEstimator`.
    private static func parseSupertonicVE(_ raw: String) -> Supertonic3VectorEstimator? {
        func q(_ s: String) -> Supertonic3Quantization? { Supertonic3Quantization(rawValue: s) }
        switch raw {
        case "fp16", "fp16dynamic": return .fp16Dynamic
        case "default", "": return .default
        case "int8", "int6", "int4", "ane-int8", "ane-int6", "ane-int4":
            return q(String(raw.split(separator: "-").last!)).map { .aneBucketed($0) }
        case "dyn-int8", "dyn-int6", "dyn-int4", "dynamic-int8", "dynamic-int6", "dynamic-int4":
            return q("int" + String(raw.suffix(1))).map { .dynamic($0) }
        default: return nil
        }
    }

    private static func runSupertonic3(
        text: String, output: String, language: String,
        voiceStylePath: String?, voiceName: String,
        totalSteps: Int, speed: Float,
        silenceDuration: Float,
        maxChunkLength: Int?,
        vectorEstimator: Supertonic3VectorEstimator,
        metricsPath: String?, cpuOnly: Bool
    ) async {
        do {
            let tStart = Date()
            let computeUnits: MLComputeUnits = cpuOnly ? .cpuOnly : .cpuAndNeuralEngine
            let manager = Supertonic3Manager(
                computeUnits: computeUnits, vectorEstimator: vectorEstimator)

            let tLoad0 = Date()
            try await manager.initialize()
            let tLoad1 = Date()

            // Voice resolution: an explicit --voice-style <path> wins; otherwise
            // --voice names a built-in (F1-F5, M1-M5), defaulting to M1.
            let style: Supertonic3VoiceStyle
            if let voiceStylePath {
                let voiceStyleURL = resolveInputURL(voiceStylePath)
                style = try Supertonic3VoiceStyle.load(from: voiceStyleURL)
                logger.info("Supertonic-3 voice style (file): \(voiceStyleURL.path)")
            } else {
                let selected = Supertonic3Voice(name: voiceName) ?? .default
                if Supertonic3Voice(name: voiceName) == nil
                    && voiceName != TtsConstants.recommendedVoice
                {
                    logger.warning(
                        "Unknown Supertonic-3 voice '\(voiceName)'; using "
                            + "\(Supertonic3Voice.default.rawValue). Valid voices: "
                            + Supertonic3Voice.allCases.map(\.rawValue).joined(separator: ", ")
                            + ".")
                }
                style = try await Supertonic3ResourceDownloader.loadVoiceStyle(selected)
                logger.info("Supertonic-3 voice: \(selected.rawValue) (built-in)")
            }
            logger.info(
                "Supertonic-3 lang=\(language) totalSteps=\(totalSteps) "
                    + "speed=\(String(format: "%.2f", speed))")

            let tSynth0 = Date()
            let result = try await manager.synthesize(
                text: text, language: language, style: style,
                totalSteps: totalSteps, speed: speed,
                silenceDuration: silenceDuration, maxChunkLength: maxChunkLength)
            let tSynth1 = Date()

            let outURL = resolveInputURL(output)
            try FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(),
                withIntermediateDirectories: true)
            let wav = try AudioWAV.data(
                from: result.samples,
                sampleRate: Double(Supertonic3Constants.sampleRate))
            try wav.write(to: outURL)

            let loadS = tLoad1.timeIntervalSince(tLoad0)
            let synthS = tSynth1.timeIntervalSince(tSynth0)
            let totalS = tSynth1.timeIntervalSince(tStart)
            let audioSecs =
                Double(result.samples.count) / Double(Supertonic3Constants.sampleRate)
            let rtfx = synthS > 0 ? audioSecs / synthS : 0

            logger.info("Supertonic-3 synthesis complete")
            logger.info("  Load: \(String(format: "%.3f", loadS))s")
            logger.info("  Synthesis: \(String(format: "%.3f", synthS))s")
            logger.info("  Audio: \(String(format: "%.3f", audioSecs))s")
            logger.info("  RTFx: \(String(format: "%.2f", rtfx))x")
            logger.info("  Total: \(String(format: "%.3f", totalS))s")
            logger.info("  Output: \(outURL.path)")

            if let metricsPath {
                let metricsDict: [String: Any] = [
                    "backend": "supertonic3",
                    "text": text,
                    "language": language,
                    "voice_style": style.name,
                    "total_steps": totalSteps,
                    "speed": Double(speed),
                    "output": outURL.path,
                    "model_load_time_s": loadS,
                    "inference_time_s": synthS,
                    "audio_duration_s": audioSecs,
                    "realtime_speed": rtfx,
                    "total_time_s": totalS,
                ]
                let artifactsRoot = try ensureArtifactsRoot()
                let mURL = resolveOutputURL(
                    metricsPath, artifactsRoot: artifactsRoot, expectsDirectory: false)
                try FileManager.default.createDirectory(
                    at: mURL.deletingLastPathComponent(),
                    withIntermediateDirectories: true)
                let json = try JSONSerialization.data(
                    withJSONObject: metricsDict, options: [.prettyPrinted])
                try json.write(to: mURL)
                logger.info("Metrics saved: \(mURL.path)")
            }
        } catch {
            logger.error("Supertonic-3 Error: \(error)")
            print("Supertonic-3 failed: \(error)")
            exit(1)
        }
    }

    /// Run NeuTTS-2E emotional synthesis. `--voice` selects one of the four
    /// fixed speakers (emily/paul/sophie/steven); `--emotion` one of the
    /// seven emotions. Requires macOS 15+ (MLState KV cache).
    private static func runNeuTts(
        text: String, output: String, voice: String,
        emotion: String, seed: UInt64,
        metricsPath: String?
    ) async {
        guard #available(macOS 15.0, *) else {
            logger.error("NeuTTS-2E requires macOS 15+ (MLState KV cache)")
            exit(1)
        }
        do {
            let tStart = Date()
            let speaker: String
            if NeuTtsConstants.speakers.contains(voice) {
                speaker = voice
            } else {
                if voice != TtsConstants.recommendedVoice {
                    logger.warning(
                        "Unknown NeuTTS speaker '\(voice)'; using "
                            + "\(NeuTtsConstants.defaultSpeaker). Valid speakers: "
                            + NeuTtsConstants.speakers.joined(separator: ", ") + ".")
                }
                speaker = NeuTtsConstants.defaultSpeaker
            }

            let manager = NeuTtsManager()
            let tLoad0 = Date()
            try await manager.initialize()
            let tLoad1 = Date()
            logger.info("NeuTTS-2E speaker=\(speaker) emotion=\(emotion) seed=\(seed)")

            let tSynth0 = Date()
            let audio = try await manager.synthesize(
                text: text, speaker: speaker, emotion: emotion, seed: seed)
            let tSynth1 = Date()

            let outURL = resolveInputURL(output)
            try FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(),
                withIntermediateDirectories: true)
            let wav = try AudioWAV.data(
                from: audio.samples, sampleRate: Double(audio.sampleRate))
            try wav.write(to: outURL)

            let loadS = tLoad1.timeIntervalSince(tLoad0)
            let synthS = tSynth1.timeIntervalSince(tSynth0)
            let totalS = tSynth1.timeIntervalSince(tStart)
            let audioSecs = Double(audio.samples.count) / Double(audio.sampleRate)
            let rtfx = synthS > 0 ? audioSecs / synthS : 0

            logger.info("NeuTTS-2E synthesis complete")
            logger.info("  Load: \(String(format: "%.3f", loadS))s")
            logger.info("  Synthesis: \(String(format: "%.3f", synthS))s")
            logger.info("  Audio: \(String(format: "%.3f", audioSecs))s")
            logger.info("  RTFx: \(String(format: "%.2f", rtfx))x")
            logger.info("  Output: \(outURL.path)")

            if let metricsPath {
                let metricsDict: [String: Any] = [
                    "backend": "neutts",
                    "text": text,
                    "speaker": speaker,
                    "emotion": emotion,
                    "seed": seed,
                    "output": outURL.path,
                    "model_load_time_s": loadS,
                    "inference_time_s": synthS,
                    "audio_duration_s": audioSecs,
                    "realtime_speed": rtfx,
                    "total_time_s": totalS,
                ]
                let artifactsRoot = try ensureArtifactsRoot()
                let mURL = resolveOutputURL(
                    metricsPath, artifactsRoot: artifactsRoot, expectsDirectory: false)
                try FileManager.default.createDirectory(
                    at: mURL.deletingLastPathComponent(),
                    withIntermediateDirectories: true)
                let json = try JSONSerialization.data(
                    withJSONObject: metricsDict, options: [.prettyPrinted])
                try json.write(to: mURL)
                logger.info("Metrics saved: \(mURL.path)")
            }
        } catch {
            logger.error("NeuTTS-2E Error: \(error)")
            print("NeuTTS-2E failed: \(error)")
            exit(1)
        }
    }

    /// Run Chatterbox Multilingual TTS (built-in voice; `--lang` picks the
    /// language, `--seed` the sampling seed).
    private static func runChatterbox(
        text: String, output: String, language: String,
        seed: UInt64, metricsPath: String?
    ) async {
        guard #available(macOS 15.0, *) else {
            logger.error("Chatterbox requires macOS 15+ (MLState KV cache)")
            exit(1)
        }
        do {
            let tStart = Date()
            let manager = ChatterboxManager()
            let tLoad0 = Date()
            try await manager.initialize()
            let tLoad1 = Date()
            logger.info("Chatterbox language=\(language) seed=\(seed)")

            let tSynth0 = Date()
            let audio = try await manager.synthesize(
                text: text, language: language, seed: seed)
            let tSynth1 = Date()

            let outURL = resolveInputURL(output)
            try FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(),
                withIntermediateDirectories: true)
            let wav = try AudioWAV.data(
                from: audio.samples, sampleRate: Double(audio.sampleRate))
            try wav.write(to: outURL)

            let loadS = tLoad1.timeIntervalSince(tLoad0)
            let synthS = tSynth1.timeIntervalSince(tSynth0)
            let totalS = tSynth1.timeIntervalSince(tStart)
            let audioSecs = Double(audio.samples.count) / Double(audio.sampleRate)
            let rtfx = synthS > 0 ? audioSecs / synthS : 0

            logger.info("Chatterbox synthesis complete")
            logger.info("  Load: \(String(format: "%.3f", loadS))s")
            logger.info("  Synthesis: \(String(format: "%.3f", synthS))s")
            logger.info("  Audio: \(String(format: "%.3f", audioSecs))s")
            logger.info("  RTFx: \(String(format: "%.2f", rtfx))x")
            logger.info("  Output: \(outURL.path)")

            if let metricsPath {
                let metricsDict: [String: Any] = [
                    "backend": "chatterbox",
                    "text": text,
                    "language": language,
                    "seed": seed,
                    "output": outURL.path,
                    "model_load_time_s": loadS,
                    "inference_time_s": synthS,
                    "audio_duration_s": audioSecs,
                    "realtime_speed": rtfx,
                    "total_time_s": totalS,
                ]
                let artifactsRoot = try ensureArtifactsRoot()
                let mURL = resolveOutputURL(
                    metricsPath, artifactsRoot: artifactsRoot, expectsDirectory: false)
                try FileManager.default.createDirectory(
                    at: mURL.deletingLastPathComponent(),
                    withIntermediateDirectories: true)
                let json = try JSONSerialization.data(
                    withJSONObject: metricsDict, options: [.prettyPrinted])
                try json.write(to: mURL)
                logger.info("Metrics saved: \(mURL.path)")
            }
        } catch {
            logger.error("Chatterbox Error: \(error)")
            print("Chatterbox failed: \(error)")
            exit(1)
        }
    }

    /// Run Chatterbox Nano TTS (English, built-in voice, paralinguistic tags
    /// inline in the text; `--seed` picks the sampling seed,
    /// `--extended-output` loads the ~30 s N1000/T2000 bucket pair).
    private static func runChatterboxNano(
        text: String, output: String,
        capacity: ChatterboxNanoOutputCapacity,
        seed: UInt64, metricsPath: String?
    ) async {
        guard #available(macOS 15.0, *) else {
            logger.error("Chatterbox Nano requires macOS 15+ (MLState KV cache)")
            exit(1)
        }
        do {
            let tStart = Date()
            let manager = ChatterboxNanoManager(outputCapacity: capacity)
            let tLoad0 = Date()
            try await manager.initialize()
            let tLoad1 = Date()
            logger.info("Chatterbox Nano seed=\(seed)")

            let tSynth0 = Date()
            let audio = try await manager.synthesize(text: text, seed: seed)
            let tSynth1 = Date()

            let outURL = resolveInputURL(output)
            try FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(),
                withIntermediateDirectories: true)
            let wav = try AudioWAV.data(
                from: audio.samples, sampleRate: Double(audio.sampleRate))
            try wav.write(to: outURL)

            let loadS = tLoad1.timeIntervalSince(tLoad0)
            let synthS = tSynth1.timeIntervalSince(tSynth0)
            let totalS = tSynth1.timeIntervalSince(tStart)
            let audioSecs = Double(audio.samples.count) / Double(audio.sampleRate)
            let rtfx = synthS > 0 ? audioSecs / synthS : 0

            logger.info("Chatterbox Nano synthesis complete")
            logger.info("  Load: \(String(format: "%.3f", loadS))s")
            logger.info("  Synthesis: \(String(format: "%.3f", synthS))s")
            logger.info("  Audio: \(String(format: "%.3f", audioSecs))s")
            logger.info("  RTFx: \(String(format: "%.2f", rtfx))x")
            logger.info("  Output: \(outURL.path)")

            if let metricsPath {
                let metricsDict: [String: Any] = [
                    "backend": "chatterbox-nano",
                    "text": text,
                    "seed": seed,
                    "output": outURL.path,
                    "model_load_time_s": loadS,
                    "inference_time_s": synthS,
                    "audio_duration_s": audioSecs,
                    "realtime_speed": rtfx,
                    "total_time_s": totalS,
                ]
                let artifactsRoot = try ensureArtifactsRoot()
                let mURL = resolveOutputURL(
                    metricsPath, artifactsRoot: artifactsRoot, expectsDirectory: false)
                try FileManager.default.createDirectory(
                    at: mURL.deletingLastPathComponent(),
                    withIntermediateDirectories: true)
                let json = try JSONSerialization.data(
                    withJSONObject: metricsDict, options: [.prettyPrinted])
                try json.write(to: mURL)
                logger.info("Metrics saved: \(mURL.path)")
            }
        } catch {
            logger.error("Chatterbox Nano Error: \(error)")
            print("Chatterbox Nano failed: \(error)")
            exit(1)
        }
    }

    private static func printUsage() {
        #if LuxTTS
        let luxBackend = "luxtts, "
        let luxOptions = """

                                   LuxTTS (zero-shot voice cloning, 48 kHz):
                                     --prompt-audio <clip.wav>  required — voice prompt (<= 5 s used)
                                     --prompt-text "…"          prompt transcript (English text); if
                                                                omitted, the clip is transcribed with
                                                                Parakeet ASR (downloads ASR models)
                                     --phonemes                 bypass the built-in G2P: text and
                                                                --prompt-text are espeak IPA (en-us)
                                     --speed 1.0                speech-rate divisor (default 1.0)
                                     --seed N                   flow-matching noise seed (default 42)
                                     --redraws N                re-draw budget per span for the
                                                                mid-phrase pause detector (default 3;
                                                                0 = raw pass for the given seed)
            """
        #else
        let luxBackend = ""
        let luxOptions = ""
        #endif

        print(
            """
            Usage: fluidaudio tts "text" [--output file.wav] [--voice af_heart] [--metrics metrics.json]

            Options:
              --output, -o         Output WAV path (default: output.wav)
              --voice, -v          Voice name (default: af_heart for KokoroAne, alba for PocketTTS)
              --backend            TTS backend: kokoro-ane (default), pocket, pocket-small, styletts2,
                                   supertonic3, \(luxBackend)neutts (beta), inflect (beta),
                                   chatterbox (beta, multilingual, macOS 15+),
                                   chatterbox-nano (beta, English + [laugh]/[chuckle] tags, macOS 15+),
                                   paradee (beta, 8M; v1.3 voices af_heart, bf_isabella,
                                     am_puck, bm_fable, hf_alpha, hm_omega (Hindi),
                                     ff_siwis (French), em_alex (Spanish))
                                   Paradee:
                                     --voice af_heart           voice; its language reads the text
                                     --paradee-version 1.3      release: 1.3 (default), 1.2 (English) or
                                                                1.0 (af_heart only)
                                     --variant int8|fp32        weights (default int8)
                                     --speed 1.0                speech rate (default 1.0)
                                     --seed N                   source-noise seed (default 0)
                                     --phonemes                 treat input as phonemes
                                   Chatterbox (built-in voice, 18 languages):
                                     --lang de                  language code (default en)
                                     --seed N                   sampling seed (default 42)
                                   Chatterbox Nano (built-in voice, English):
                                     --seed N                   sampling seed (default 42)
                                     --extended-output          ~30 s output bucket (default ~10 s;
                                                                extra ~280 MB download)
                                   StyleTTS2 (zero-shot, English):
                                     --reference <speaker.wav>  required
                                     --alpha 0.3                ref-side blend (default 0.3)
                                     --beta 0.7                 prosody-side blend (default 0.7)
                                     --seed N                   RNG seed for fused sampler
                                     --ipa "…"                  bypass G2P, feed raw IPA
                                   Supertonic-3 (multilingual, 31 langs, 44.1 kHz):
                                     --voice F3                 built-in voice F1-F5/M1-M5 (default M1)
                                     --voice-style <file.json>  custom style file (overrides --voice)
                                     --lang en                  ISO-639-1 language code (default en)
                                     --total-steps 8            denoising step count (default 8)
                                     --speed 1.05               duration multiplier (default 1.05)
                                     --silence 0.05             inter-chunk silence seconds (default 0.05)
                                     --ve-variant int6          VectorEstimator: int6 (default), int8, int4, fp16, dyn-int8…
                                     --max-chunk-length <n>     characters per chunk (default 110; 70 with int4; 57 ko, ja)
                                     --cpu-only                 disable Neural Engine\(luxOptions)
              --lexicon, -l        Custom pronunciation lexicon file (KokoroAne --variant zh only):
                                     word  pinyin1 pinyin2   (e.g. zi4 jie2)
                                     word  @bopomofo1        (escape: @-prefixed,
                                                              bypasses tone sandhi)
                                   Ignored for KokoroAne English (no lexicon support yet).
              --kokoro-version     Kokoro architecture: legacy (default) or v3 (en/es/fr/ja/zh, macOS 15 / iOS 18+).
              --pause MARK=MS      KokoroAne pause at a punctuation mark, in milliseconds
                                   (repeatable, e.g. --pause 、=300 --pause ，=400).
              --variant            KokoroAne language (values: en,zh,ja,es,fr).
                                   For --backend kokoro-ane --variant zh, Hanzi
                                   input is auto-phonemized through the bundled
                                   Mandarin G2P pipeline (FMM segmentation +
                                   diacritic→digit + 3+3 / 不 / 一 sandhi +
                                   bopomofo encoding). Pre-computed bopomofo
                                   (no Hanzi present) is also accepted and
                                   passes through unchanged.
              --metrics            Write timing metrics to a JSON file (also runs ASR for evaluation)
              --no-deess           Disable de-essing (sibilance reduction, enabled by default)
              (models/dictionary auto-download is always on in CLI)
              --help, -h           Show this help

            Voice Cloning (PocketTTS only):
              --clone-voice FILE   Clone voice from audio file (WAV, MP3, M4A, etc.)
              --voice-file FILE    Load previously saved voice .bin file
              --save-voice FILE    Save cloned voice to .bin file for later use

            PocketTTS small models (--backend pocket-small, macOS 15+/iOS 18+, FlowLM on the Neural Engine):
              --model ID           english_18m_2026-10 | english_7m_2026-10 (default) | english_2m_2026-10
                                   or their *_refl_2026-10 twins; aliases 18m, 7m, 2m, 18m-refl, 7m-refl, 2m-refl
                                   phonon-31m-en (alias phonon): Gradium Phonon 31m, 103 voices (default, en_us_Easton, ...)
              --mimi MODE          fp32 (default: Mimi decoder fp32 on the CPU, clean noise floor) or
                                   fp16-fused (one ANE dispatch per frame, faster, -72 dBFS hiss in pauses)
              --voice, --seed, --temperature, --compute-units apply; voice cloning not yet supported

            PocketTTS Language Packs:
              --language ID        Language pack (default: english)
                                   Supported: english, french_24l,
                                   german, german_24l, italian, italian_24l,
                                   portuguese, portuguese_24l, spanish, spanish_24l
                                   Note: French is 24-layer only (no 6-layer pack upstream)
              --seed N             Deterministic-mode seed (uses session API for fixed RNG)
              --temperature T      Generation temperature (default: the pack's, 0.7; 0.3 for english_2026-10)
              --compute-units U    PocketTTS per-stage routing: default, no-ane (keep every
                                   stage off the Neural Engine, #881), all, cpu-gpu, cpu-ane, cpu-only
              --placement P        Model placement: gpu (default), ane (rank-4 ANE models),
                                   ane-state (Trial 23 MLState multifunction pipeline;
                                   macOS 15+/iOS 18+, requires pocket_state.mlmodelc)

            Voice Cloning examples:
              # Clone and synthesize in one step
              fluidaudio tts "Hello world" --backend pocket --clone-voice speaker.wav

              # Clone, save, and synthesize
              fluidaudio tts "Hello world" --backend pocket --clone-voice speaker.wav --save-voice my_voice.bin

              # Use previously saved voice
              fluidaudio tts "Hello world" --backend pocket --voice-file my_voice.bin
            """
        )
    }
}
