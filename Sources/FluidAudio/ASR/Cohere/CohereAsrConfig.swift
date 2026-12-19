import Foundation

/// Configuration for Cohere Transcribe CoreML ASR model.
public enum CohereAsrConfig {
    /// Sample rate expected by the model (16kHz).
    public static let sampleRate: Int = 16000

    /// Maximum audio duration in seconds (35s).
    ///
    /// Matches the encoder mel input `[1, 128, 3500]` (3500 frames * 160 hop
    /// / 16000 sr = 35s).
    public static let maxAudioSeconds: Float = 35.0

    /// Maximum number of audio samples (560,000 at 16kHz = 35 seconds).
    public static let maxSamples: Int = 560_000

    /// Sliding-window overlap (seconds) when chunking audio > `maxAudioSeconds`.
    ///
    /// Matches upstream `cohere-pytorch/config.json` `overlap_chunk_second: 5`.
    public static let chunkOverlapSeconds: Float = 5.0

    /// Sliding-window hop (seconds) for long-form audio: 35 − 5 = 30 s.
    public static var chunkHopSeconds: Float { maxAudioSeconds - chunkOverlapSeconds }

    /// Longest chunk `transcribeLong` decodes for a language written without
    /// spaces (Japanese, Chinese). There the 35 s sliding window loses whole
    /// sentences: a window that starts a few seconds into an utterance makes
    /// the model skip ahead and end early, and windows holding several
    /// sentences drop some. Such audio is cut into non-overlapping chunks that
    /// start and end at pauses instead (#1140).
    public static let pauseChunkSeconds: Float = 20.0

    /// How far before each chunk limit `transcribeLong` looks for the pause to
    /// cut at, so pause chunks run 10–20 s. Upstream `split_audio_chunks_energy`
    /// searches only the last 5 s of a 35 s chunk.
    public static let pauseSearchSeconds: Float = 10.0

    /// Window over which the pause search compares energy (100 ms), upstream
    /// `min_energy_window_samples: 1600`.
    public static let pauseEnergyWindowSamples: Int = 1_600

    /// Vocabulary size.
    public static let vocabSize: Int = 16_384

    /// Encoder hidden size (Conformer blocks).
    public static let encoderHiddenSize: Int = 1280

    /// Decoder hidden size.
    public static let decoderHiddenSize: Int = 1024

    /// Number of encoder layers.
    public static let numEncoderLayers: Int = 48

    /// Number of decoder layers.
    public static let numDecoderLayers: Int = 8

    /// Number of attention heads in decoder.
    public static let numDecoderHeads: Int = 8

    /// Head dimension (1024 / 8).
    public static let headDim: Int = 128

    /// KV-cache length of the 108-slot decoder exports (v1 dynamic, v2 static).
    ///
    /// The runtime reads the real cache length from the loaded decoder's
    /// `k_cache_0` input shape (`CoherePipeline.LoadedModels.cacheLength`);
    /// this constant only documents the legacy exports. The default v3
    /// decoder ships a 256-slot cache — the 108-slot cache was shared by the
    /// 10-token prompt and the output, so a dense 35 s window (up to ~225
    /// tokens) hit the cap and silently dropped the rest of the window.
    public static let maxSeqLen: Int = 108

    /// Number of mel bins.
    public static let numMelBins: Int = 128

    /// Mel spectrogram parameters.
    public enum MelSpec {
        /// FFT size used by `CohereMelSpectrogram`: `nextPowerOfTwo(winLength=400) = 512`.
        public static let nFFT: Int = 512
        public static let hopLength: Int = 160
        public static let nMels: Int = 128
        public static let fMin: Float = 0.0
        public static let fMax: Float = 8000.0
        public static let preemphasis: Float = 0.97
    }

    /// Special tokens.
    public enum SpecialTokens {
        /// Unknown token.
        public static let unkToken: Int = 0
        /// No speech token.
        public static let noSpeechToken: Int = 1
        /// Padding token.
        public static let padToken: Int = 2
        /// End of text / End of sequence token.
        public static let eosToken: Int = 3
        /// Start of transcript token.
        public static let startToken: Int = 4
        /// Start of context token.
        public static let startOfContext: Int = 7
        /// Emotion undefined token.
        public static let emoUndefined: Int = 16
        /// Punctuation token.
        public static let pnc: Int = 5
        /// No inverse text normalization.
        public static let noitn: Int = 9
        /// No timestamp token.
        public static let notimestamp: Int = 11
        /// No diarization token.
        public static let nodiarize: Int = 13
        /// Word boundary marker.
        public static let wordBoundary: Int = 13764
        /// `<|unklang|>`: Cohere Transcribe 2.0 detects the language itself.
        public static let unknownLanguage: Int = 21
        /// `<|verbatim|>`: 2.0 transcript mode that keeps fillers and repetitions.
        public static let verbatim: Int = 221
        /// `<|clean|>`: 2.0 transcript mode that drops fillers and repetitions.
        public static let clean: Int = 222
    }

    /// How Cohere Transcribe 2.0 writes the transcript. Ignored by 03-2026,
    /// whose prompt has no mode slot.
    public enum TranscriptMode: String, CaseIterable, Sendable {
        /// As spoken: fillers, false starts and repetitions are kept.
        case verbatim
        /// Fillers and repetitions are dropped.
        case clean

        /// The `<|verbatim|>` / `<|clean|>` token the 2.0 prompt carries.
        public var tokenId: Int {
            switch self {
            case .verbatim: return SpecialTokens.verbatim
            case .clean: return SpecialTokens.clean
            }
        }
    }

    /// The checkpoint a set of Core ML models was exported from. The three
    /// share the mel front-end, the 35 s window, the 16,384-token vocabulary
    /// and the cache-external decoder contract; they differ in the decoder
    /// prompt, in what the prompt can express and in the encoder's exact
    /// frame count. The runtime reads layer and KV-head counts from the
    /// loaded decoder, so this only drives the host-side logic.
    public enum Model: String, CaseIterable, Sendable {
        /// `CohereLabs/cohere-transcribe-03-2026`: 48-layer encoder, 8-layer
        /// decoder, 10-token prompt, the language must be given.
        case transcribeMarch2026 = "03-2026"
        /// `CohereLabs/cohere-transcribe-2.0-nano` (450M): 24-layer RoPE
        /// FastConformer encoder, 4-layer GQA decoder, 6-token prompt with a
        /// transcript mode and either a language or language detection.
        case transcribe2Nano = "2.0-nano"
        /// `CohereLabs/cohere-transcribe-2.0`: the 2.0 architecture at the
        /// 03-2026 size (48-layer encoder, 8-layer decoder), shipped in FP16
        /// only (3.7 GB encoder): INT8 weights destroy its output.
        case transcribe2 = "2.0"

        /// Hugging Face repo, with its subfolder, the models download from:
        /// `q8` (INT8 encoder + FP16 decoder) for 03-2026 and 2.0 Nano, `f16`
        /// for 2.0, whose weights do not survive INT8.
        public var repo: Repo {
            switch self {
            case .transcribeMarch2026: return .cohereTranscribeCoreml
            case .transcribe2Nano: return .cohereTranscribe2NanoCoreml
            case .transcribe2: return .cohereTranscribe2Coreml
            }
        }

        /// Whether `language: nil` is allowed. 2.0 detects the language from
        /// a `<|unklang|>` prompt slot (upstream `prompt_slots.language.auto`).
        /// The 03-2026 vocabulary has the token too (id 21), but its released
        /// pipeline always sets a language and documents no detection, so the
        /// port requires one rather than feed an untrained prompt.
        public var detectsLanguage: Bool { self != .transcribeMarch2026 }

        /// Whether the prompt carries a `TranscriptMode` (2.0 only).
        public var supportsTranscriptModes: Bool { self != .transcribeMarch2026 }

        /// Whether the checkpoint has the word timestamp heads (2.0 only):
        /// a CTC head on an early encoder block and a word boundary head, read
        /// by `CoherePipeline` from `cohere_encoder_v3` + `cohere_alignment_head`.
        public var supportsWordTimestamps: Bool { self != .transcribeMarch2026 }

        /// Decoder file `CoherePipeline.loadModels` opens when the caller
        /// names none: the 256-slot static decoder, which the 2.0 repos ship
        /// as `cohere_decoder_cache_external_v5` (cross-attention K/V computed
        /// once per window, #1237) and 03-2026 as `..._v3`. 2.0 Nano's `q8`
        /// folder adds the INT8-weight `..._v5_int8` (#1237).
        public var defaultDecoderVariant: CoherePipeline.DecoderVariant {
            switch self {
            case .transcribeMarch2026: return .v3
            case .transcribe2Nano: return .v5Int8
            case .transcribe2: return .v5
            }
        }

        /// Decoder layout the checkpoint's export declares through its
        /// `k_cache_N` inputs: layers and KV heads. All three repos ship the
        /// same file names, so `CoherePipeline.loadModels` checks the loaded
        /// decoder against this and refuses a mismatch instead of decoding
        /// with the wrong prompt.
        public var decoderLayout: (layers: Int, kvHeads: Int) {
            switch self {
            case .transcribeMarch2026: return (8, 8)
            case .transcribe2Nano: return (4, 4)
            case .transcribe2: return (8, 4)
            }
        }

        /// The checkpoint whose export has this decoder layout, if any.
        public static func matching(decoderLayers: Int, kvHeads: Int) -> Model? {
            allCases.first { $0.decoderLayout == (decoderLayers, kvHeads) }
        }

        /// Repetition penalty `CoherePipeline.transcribe` applies when the
        /// caller passes none. The 03-2026 port added a 1.1 CTRL-style penalty
        /// and a 3-gram blocker against decode loops; the 2.0 models decode
        /// plain greedy upstream (`generation_config.json`) and their verbatim
        /// mode has to be able to keep repeated words, so they default to none.
        public var defaultRepetitionPenalty: Float {
            self == .transcribeMarch2026 ? 1.1 : 1.0
        }

        /// No-repeat n-gram size applied when the caller passes none; 0 is off.
        public var defaultNoRepeatNgram: Int {
            self == .transcribeMarch2026 ? 3 : 0
        }

        /// Decoder prompt for one window. 03-2026 ignores `mode` and needs a
        /// language; 2.0 takes `<|verbatim|>`/`<|clean|>` and `<|unklang|>`
        /// when `language` is nil (upstream `processor_config.json`
        /// `prompt_template`: `▁ <|startofcontext|> <|startoftranscript|>
        /// <|pnc|> <|{transcript_mode}|> <|{language}|>`).
        public func promptSequence(language: Language?, mode: TranscriptMode = .verbatim) throws -> [Int] {
            switch self {
            case .transcribeMarch2026:
                guard let language else {
                    throw CohereAsrError.invalidInput(
                        "Cohere Transcribe 03-2026 does not support language detection; pass a language.")
                }
                return language.promptSequence
            case .transcribe2Nano, .transcribe2:
                return [
                    SpecialTokens.wordBoundary,  // ▁
                    SpecialTokens.startOfContext,  // <|startofcontext|>
                    SpecialTokens.startToken,  // <|startoftranscript|>
                    SpecialTokens.pnc,  // <|pnc|>
                    mode.tokenId,  // <|verbatim|> / <|clean|>
                    language?.tokenId ?? SpecialTokens.unknownLanguage,  // <|en|> / <|unklang|>
                ]
            }
        }

        /// Encoder frames that carry audio for `featureLength` valid mel
        /// frames. 2.0 uses the upstream subsampling arithmetic (three
        /// stride-2 convolutions: `floor((n - 1) / 2) + 1` each); 03-2026
        /// keeps the proportional estimate its export was validated with.
        public func encoderValidFrames(featureLength: Int, encoderSeqLen: Int) -> Int {
            switch self {
            case .transcribeMarch2026:
                return CoherePipeline.encoderValidFrames(
                    featureLength: featureLength, encoderSeqLen: encoderSeqLen)
            case .transcribe2Nano, .transcribe2:
                var n = featureLength
                for _ in 0..<3 { n = (n - 1) / 2 + 1 }
                return max(1, min(n, encoderSeqLen))
            }
        }
    }

    /// Supported languages.
    public enum Language: String, CaseIterable, Sendable {
        case english = "en"
        case french = "fr"
        case german = "de"
        case spanish = "es"
        case italian = "it"
        case portuguese = "pt"
        case dutch = "nl"
        case polish = "pl"
        case greek = "el"
        case arabic = "ar"
        case japanese = "ja"
        case chinese = "zh"
        case vietnamese = "vi"
        case korean = "ko"

        /// Whether the language is written without spaces between words
        /// (upstream `NO_SPACE_LANGS`). `transcribeLong` cuts such audio at
        /// pauses and joins the chunk texts with no separator.
        public var writesWithoutSpaces: Bool {
            self == .japanese || self == .chinese
        }

        public var englishName: String {
            switch self {
            case .english: return "English"
            case .french: return "French"
            case .german: return "German"
            case .spanish: return "Spanish"
            case .italian: return "Italian"
            case .portuguese: return "Portuguese"
            case .dutch: return "Dutch"
            case .polish: return "Polish"
            case .greek: return "Greek"
            case .arabic: return "Arabic"
            case .japanese: return "Japanese"
            case .chinese: return "Chinese"
            case .vietnamese: return "Vietnamese"
            case .korean: return "Korean"
            }
        }

        /// Language token ID (used as start token for conditioned generation).
        public var tokenId: Int {
            switch self {
            case .english: return 62
            case .french: return 69
            case .german: return 76
            case .spanish: return 169
            case .italian: return 97
            case .portuguese: return 149
            case .dutch: return 60
            case .polish: return 148
            case .greek: return 77
            case .arabic: return 28
            case .japanese: return 98
            case .chinese: return 50
            case .vietnamese: return 194
            case .korean: return 110
            }
        }

        /// Build the prompt sequence for this language.
        ///
        /// Cohere models expect a specific prompt sequence:
        /// 1. Word boundary marker
        /// 2. Start of context
        /// 3. Start of transcript
        /// 4. Emotion undefined
        /// 5-6. Language token (repeated twice)
        /// 7. Punctuation
        /// 8. No inverse text normalization
        /// 9. No timestamp
        /// 10. No diarization
        public var promptSequence: [Int] {
            let langToken = tokenId
            return [
                SpecialTokens.wordBoundary,  // ▁
                SpecialTokens.startOfContext,  // <|startofcontext|>
                SpecialTokens.startToken,  // <|startoftranscript|>
                SpecialTokens.emoUndefined,  // <|emo:undefined|>
                langToken,  // <|en|> (or other language)
                langToken,  // <|en|> (repeated)
                SpecialTokens.pnc,  // <|pnc|>
                SpecialTokens.noitn,  // <|noitn|>
                SpecialTokens.notimestamp,  // <|notimestamp|>
                SpecialTokens.nodiarize,  // <|nodiarize|>
            ]
        }
    }
}
