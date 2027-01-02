# Models

A guide to each CoreML model pipeline in FluidAudio.

## ASR Models

### Sliding-Window Transcription (Near Real-Time)

Long-form audio processed via `SlidingWindowAsrManager` — chunked, overlapped, and stitched. Distinct from the **Streaming Transcription** section below, which uses cache-aware encoders that emit partials as audio arrives.

| Model | Description | Context |
|-------|-------------|---------|
| **Parakeet TDT v2** | Batch speech-to-text, English only (0.6B params). TDT architecture. | First ASR model added. |
| **Parakeet TDT v3** | Batch speech-to-text, 25 European languages (0.6B params). Default ASR model. | Released after v2 to add multilingual support. |
| **Parakeet Ultra** ([docs](ASR/ParakeetUltra.md)) | moondream's post-training of v3: same architecture, languages and API (`AsrModelVersion.ultra`). More accurate than v3 on every benchmark (LibriSpeech test-clean 2.13 vs 2.27 %, test-other 3.81 vs 4.12 %, FLEURS 24-language mean 11.67 vs 14.81 %) at the same speed. int8 encoder (595 MB), ANE, iOS 17+. | **Recommended** for new integrations. |
| **Parakeet Redux** ([docs](ASR/ParakeetRedux.md)) | moondream's ternary re-training of v3 (`AsrModelVersion.redux`). 183 MB 2-bit encoder (~220 MB model dir). Better than v3 on FLEURS (13.06 vs 14.81 %), worse on English (2.71 vs 2.27 %). iOS 18+ / macOS 15+ only (use Ultra on iOS 17); ANE by default, several-minute first compile. | For size-constrained apps on iOS 18+. |
| **Phonon-2** ([docs](ASR/Phonon2.md)) | Fermion Research's quantization-aware re-training of v3, English only (`AsrModelVersion.phonon2`). Encoder weights are five learned values per row, kept exactly as fp16 palettes. Default encoder 321 MB (sparse + palettes, faster than v3 on the ANE); 176–470 MB alternatives in the repo. iOS 18+ / macOS 15+ only. LibriSpeech test-clean 2.47 % / test-other 4.62 % (v3: 2.27 / 4.12 %), faster than v3 on the ANE (159× vs 149–152× RTFx). | English-only alternative to v3/Ultra; the small encoder is the smallest English v3-family download. |
| **Phonon-2.5** ([docs](ASR/Phonon25.md)) | Fermion Research's multilingual v3-family checkpoint (`AsrModelVersion.phonon25`). Encoder runs on the Neural Engine by default (GPU/CPU opt-in), transcripts identical to the earlier GPU build on the smoke set; ~358 MB total. macOS 15 / iOS 18+. LibriSpeech test-clean 2.08% / test-other 3.93% (v3: 2.05 / 3.87%) with the earlier GPU encoder on M5 Pro. | Compact transcription in 25 languages. |
| **Bark 3.0 / Bark 3.0 Clean** ([docs](ASR/Bark3.md)) | Conway Research's (Underdog) post-trainings of v3, English only (`AsrModelVersion.bark3`, `.bark3Clean`). Bark 3.0 is verbatim; Clean drops fillers, false starts and repeated words. Encoder weights are five values per row, kept exactly as sparse palettes (399 / 410 MB). iOS 18+ / macOS 15+ only. LibriSpeech test-other 4.96 % / 4.66 % (v3 4.12 %); 1 h of audio in 6.5 / 7.0 s on an M5 Pro. | English dictation (Clean) and verbatim meeting transcripts (Bark 3.0). |
| **Parakeet TDT-CTC-110M** | Hybrid TDT-CTC batch model (110M params). 3.01% WER on LibriSpeech test-clean. 96.5x RTFx on M2 Mac. Fused preprocessor+encoder for reduced memory footprint. iOS compatible. | Smaller, faster alternative to v3 with competitive accuracy. |
| **Parakeet TDT Japanese** | Batch speech-to-text, Japanese only (0.6B params). Hybrid model: INT8 CTC-trained preprocessor + encoder paired with a TDT decoder + joint. 6.85% CER on JSUT, 10.8x RTFx on M2. | CTC-only Japanese inference was removed in 846924a1d; only the preprocessor + encoder from the original CTC repo are reused. Can drop all but one sentence of a multi-sentence window (model behavior, see [Benchmarks](Benchmarks.md#known-limitation-multi-sentence-windows), #1117). |
| **Cohere Transcribe** ([FluidAudio#487](https://github.com/FluidInference/FluidAudio/pull/487), [#537](https://github.com/FluidInference/FluidAudio/pull/537)) | Batch encoder-decoder speech-to-text, 14 languages (en/fr/de/es/it/pt/nl/pl/el/ar/ja/zh/ko/vi). 48-layer Conformer encoder + 8-layer transformer decoder with external KV cache. Mixed precision: INT8 encoder (1.8 GB, iOS 18+) + ANE-resident static-shape decoder (v3, 256-slot KV cache; ~1.6× faster on Apple Silicon than the dynamic FP16 v1 decoder). Hard 35 s per-call audio cap (`max_audio_clip_s` from upstream config), 16 384-token SentencePiece vocab. Language must be passed explicitly via the conditioned prompt. | First Cohere Transcribe port; ANE-optimized v2 decoder (#537) lands a fixed-shape `attention_mask` so the decoder stays on the Neural Engine; v3 (#1024) widens the KV cache 108 → 256 slots because dense speech hit the 99-token-per-window cap and lost the rest of the window (#1013). |
| **Cohere Transcribe 2.0 / 2.0 Nano** ([docs](ASR/Cohere.md#cohere-transcribe-20-and-20-nano)) | Batch encoder-decoder speech-to-text, the same 14 languages as 03-2026, 35 s windows, language detection (`language: nil`) and verbatim or clean transcripts (`transcriptMode`). Nano (450M): 24-layer RoPE FastConformer encoder (INT8 345 MB) + 4-layer grouped-query decoder (FP16 160 MB), token-identical to `transformers` on 26/28 upstream test clips, ~70 ms per 35 s window on the ANE. Full 2.0: 48-layer encoder in FP16 only (3.7 GB; INT8 destroys it) + 8-layer decoder (289 MB), 28/28 token-identical, ~1.3 s per window. Same `CoherePipeline`, `model: .transcribe2Nano` / `.transcribe2`. | Nano has a ~15x faster encoder (4–6x faster end to end) than 03-2026 at a fraction of the memory, with better average accuracy per the model card. Word timestamps (#1237): the 2.0 checkpoints' CTC + word boundary heads ship as `cohere_encoder_v3` + `cohere_alignment_head` (FP32, 51 / 81 MB; the `_v3` encoder and `_v4` decoder square with `x * x`, the fp16 `pow` of the first exports decoded garbage on an M2 Pro's Neural Engine, #1242) and the host port of `align_word_timestamps` gives `wordTimings` on the 10 ms grid, 926/953 words identical to `transformers` fp32 on the upstream clips, the rest within 0.08 s. |
| **SenseVoiceSmall** (FunASR) | Non-autoregressive multilingual batch speech-to-text (50+ languages). SANM encoder + single CTC head. 3-stage pipeline: fp32 CPU preprocessor (waveform → 560-d LFR features) → fp16 ANE encoder+CTC (with fp32 fallback) → host greedy-CTC decode → SentencePiece detokenize, stripping the leading `<\|lang\|><\|emo\|><\|event\|><\|itn\|>` tags. INT8 encoder variant available. Language is auto-detected by default (`language = 0`). Managed by `SenseVoiceManager`. | Fast non-autoregressive alternative for broad language coverage. |
| **Nemotron 3.5 Transcribe Lite** ([docs](ASR/NemotronTranscribeLite.md)) | Long-form English speech-to-text with 40 ms word start times and speakers: NVIDIA Nemotron 3.5 Transcribe's ~600M ASR encoder + CTC timestamp head without the 30B LLM (greedy CTC), 48 s windows on the GPU, plus Nemotron-3-Diarization in parallel on the Neural Engine. 49.5-min AMI meeting in 5.5 s on M5 Pro (26.4% WER, 28.7% cpWER; the full model with its LLM is far more accurate). Managed by `NemotronTranscribeLiteManager`. | Fastest meeting transcript with speakers; accuracy well below the full model. |
| **LFM3-Audio-2B** ([docs](ASR/LFM3Audio.md)) | Liquid AI's 2B audio language model: offline ASR (long-form, multilingual; prompt names the language or lets the model infer it), LiveASR (streaming English, 0.96 s chunks) and TTS (19 languages/locales, female/male voice, 24 kHz) from one model. Core ML int8 LM pack on the GPU (macOS 15 / iOS 18+), or the LM on Core AI (macOS 27 / iOS 27+). LibriSpeech test-clean 1.32% WER at 18.4x RTFx on Core ML / 24.6x with the Core AI LM (first 100), LiveASR 1.46%; TTS 4.3-4.5x RTFx on Core ML / 5.1x on Core AI with 37 ms to first audio (M5 Pro). ~2.5 GB for ASR, +0.4 GB for TTS. Managed by `LFM3AudioManager`. | One download for ASR, live captions and speech output; heavier than the Parakeet models. |
| **TinyASR** ([docs](ASR/TinyAsr.md)) | Recorded and live speech-to-text with punctuation and word times, in small packs: `en-ru-uk`, `en-es-it-pt`, `hi-mr-ur`, `ko`. Zipformer2 or Zapformer encoder + transducer (beam search of 4), any audio length. fp16 encoder on the Neural Engine (about 120 MB per pack), or the exact INT4 encoder on the GPU (about 40 MB, macOS 15 / iOS 18). Managed by `TinyAsrManager` and `StreamingTinyAsrManager`. | The language must be given; `TinyAsrLanguageDetector` can tell it (78 languages, 16 MB). Optional paragraph breaks (3 MB). |
| **Paraformer-large (zh)** | Non-autoregressive Mandarin Chinese batch speech-to-text. SANM encoder + CIF predictor (host-side integrate-and-fire) + parallel decoder. INT8 encoder/decoder variants available. Managed by `ParaformerManager`. | Non-autoregressive Mandarin model; emits all tokens in parallel rather than one-at-a-time. |
| **Parakeet Unified 0.6B (batch)** | Batch English speech-to-text with punctuation and capitalization (FastConformer-RNNT, 0.6B params). Full-attention 15 s encoder; long audio uses overlapping windows merged on a 2 s overlap. 2.15% avg WER / 123x RTFx on LibriSpeech test-clean (M5 Pro). int8 (default) and fp16 encoder precisions. Managed by `UnifiedAsrManager`. | One checkpoint, two encoder exports — shares the decoder/joint with the streaming export below. See the hardware compatibility note under the streaming entry: the int8 encoder does not load on A16 (issue #828). |

TDT/CTC and the non-autoregressive models above are wrapped by `SlidingWindowAsrManager`, which chunks audio (~15s with overlap) and stitches the per-chunk transcripts.

### Streaming Transcription (True Real-Time)

| Model | Description | Context |
|-------|-------------|---------|
| **Parakeet EOU** | Streaming speech-to-text with end-of-utterance detection (120M params). Three chunk-size variants — 160ms / 320ms / 1280ms — for ultra-low-latency to higher-accuracy streaming. | Added after TDT was released & for streaming. Smaller model (120M vs 0.6B). |
| **Nemotron Speech Streaming 0.6B** | RNNT streaming ASR with 3 chunk-size variants — 560ms / 1120ms / 2240ms (2240ms is the default). English-only (0.6B params). Int8 encoder quantization. Trades latency for accuracy across tiers. Managed by `StreamingNemotronAsrManager`. | Larger streaming model for better accuracy and quality |
| **Nemotron Speech Streaming Multilingual 0.6B** | RNNT streaming ASR, multilingual (en/es/fr/it/pt/de/zh/ja) with an `auto` language-detection mode. 0.6B params, 4 chunk-size tiers — 560ms / 1120ms / 2240ms / 4480ms (2240ms recommended). The HF repo is organized as `<lang>/<tier>ms/` subfolders; the variant subdirectory is selected dynamically at download time. Managed by `StreamingNemotronMultilingualAsrManager`. | Multilingual counterpart to the English-only streaming model. |
| **Parakeet Unified 0.6B (streaming)** | Chunked-attention streaming export of the same FastConformer-RNNT checkpoint as the batch entry above. English with punctuation and capitalization. Stateless encoder re-encodes a `[left \| chunk \| right]` window per step; the `[L,C,R]` context is baked in per bundle (default `70_13_13` = 2.08 s latency). 2.21% avg WER on LibriSpeech test-clean. int8 (default) and fp16 encoder precisions. Managed by `StreamingUnifiedAsrManager`. | **Hardware compatibility:** the int8 encoder is verified on M-series Macs; on A16 (iPhone 14 Pro) it fails to load on *every* compute unit — including `.cpuOnly` — with CoreML "Failed to build the model execution plan" (error -14), even from an intact download ([#828](https://github.com/FluidInference/FluidAudio/issues/828)). Other A-series chips are unverified. Use `encoderPrecision: .fp16` on iOS. |
| **Nemotron Unified ASR 0.6B** (`nvidia/nemotron-labs-unified-asr-0.6b`) | Multilingual version of Parakeet Unified: 25 European languages with punctuation and capitalization, offline (15 s) and streaming (2.08 s / 1.12 s / 0.56 s latency bundles). Same managers with `UnifiedConfig(family: .nemotronMultilingual(.de))`; the language prompt is fed to the encoder as `prompt_id` (`.auto` for language-agnostic). fp16 and int8 encoders. CLI: `transcribe --model-version nemotron-unified --unified-language de`. | Streaming European-language ASR; int8 lost accuracy on French in the conversion check, so fp16 is the CLI default. |

### Custom Vocabulary / Keyword Spotting

| Model | Description | Context |
|-------|-------------|---------|
| **Parakeet CTC 110M** | CTC-based encoder for custom keyword spotting. Runs rescoring alongside TDT to boost domain-specific terms (names, jargon). | |
| **Parakeet CTC 0.6B** | Larger CTC variant (same role as 110M) with better quality |  |

## VAD Models

| Model | Description | Context |
|-------|-------------|---------|
| **Silero VAD** | Voice activity detection; speech vs silence on 256ms windows. Segments audio before ASR or diarization. | Support model that other pipelines build on. Converted at the time being the best model out there |

## Speech Enhancement Models

| Model | Description | Context |
|-------|-------------|---------|
| **LocalVQE** | Neural acoustic echo cancellation + noise suppression + dereverberation for 16 kHz speech (DeepVQE derivative, Apache-2.0). Takes mic + far-end reference, returns clean near-end speech with 16 ms algorithmic latency. fp32 streaming exports with explicit state: v1.3 (4.8M, default) and v1.2 (1.3M) in 256 ms and 16 ms chunk sizes; 36× / 14× RTFx on CPU (M5 Pro). Managed by `LocalVqeManager` / `LocalVqeStream`. | Requested in [#49](https://github.com/FluidInference/FluidAudio/issues/49#issuecomment-5719663475) for hands-free calls. fp16 rejected (parity 102 → 5 dB); ANE not used. Upstream's GGUF-only v1.4-AEC / GTCRN line not converted. |

## Diarization Models

| Model | Description | Context |
|-------|-------------|---------|
| **LS-EEND** | Research prototype end-to-end streaming diarization model from Westlake University. Supports both streaming and complete-buffer inference for up to 10 speakers. Uses frame-in, frame-out processing, requiring 900ms of warmup audio and 100ms per update. | Added after Sortformer to support largers speaker counts. |
| **Sortformer** | NVIDIA's enterprise-grade end-to-end streaming diarization model. Supports both streaming and complete-buffer inference for up to 4 speakers. More stable than LS-EEND, but sometimes misses speech. Processes audio in chunks, requiring 1040ms of warmup audio and 480ms per update for the low latency versions. | Added after Pyannote to support low-latency streaming diarization. |
| **Pyannote CoreML Pipeline** | Speaker diarization. Segmentation model + WeSpeaker embeddings for clustering. Online/streaming pipeline (DiarizerManager) based on pyannote/speaker-diarization-3.1. Offline batch pipeline (OfflineDiarizerManager) based on pyannote/speaker-diarization-community-1. | First diarizer model added. Converted from Pyannote with custom made batching mode |

FluidAudio pins Pyannote diarization downloads to an immutable model-repository revision. The model card's
[provenance record](https://huggingface.co/FluidInference/speaker-diarization-coreml/blob/df2625ac79a7ac6b65ad868fee6d80f320da4232/PROVENANCE.md)
maps the supported artifacts to their upstream sources and documents the limits of the historical reconstruction.

## TTS Models

| Model | Description | Context |
|-------|-------------|---------|
| **Kokoro ANE (v3 / legacy)** | `KokoroAneManager` provides native English, Japanese and Mandarin text synthesis with opt-in `version: .v3` in v0.17.6, and Spanish and French on the English v3 assets. V3 uses static CPU/ANE stages, a CPU/GPU generator and native CPU DSP, with legacy fallback beyond the fast buckets. Existing callers keep the legacy runtime. See [KokoroAne.md](TTS/KokoroAne.md) for limits and [measured latency](TTS/Benchmarks.md#kokoro-ane-v3-selected-m5-pro-measurements). | Base weights: [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (en/ja/es/fr), [hexgrad/Kokoro-82M-v1.1-zh](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) (zh). Legacy conversion derives from laishere; v3 adds static-shape stages and a GPU or all-ANE generator; the all-ANE folded generator is beta, tested only on an M5 Pro / macOS 27. |
| **PocketTTS** | TTS backend (~155M params). Autoregressive frame-by-frame generation with dynamic audio chunking. No phoneme stage, works directly on text tokens. Managed by `PocketTtsManager`. | Supports streaming, minimal RAM usage, excellent quality |
| **Pocket TTS small models + Phonon 31m** | Kyutai's 18m / 7m / 2m models and Gradium's Phonon 31m (Apache-2.0) with the FlowLM on the Neural Engine through one MLState package. Managed by `PocketTtsSmallManager` (`.english7m`, `.phonon31m`, …). See [PocketTTS.md](TTS/PocketTTS.md#phonon-31m-gradium). | macOS 15 / iOS 18; Phonon: 103 voices, English text normalizer, ~20x real time |
| **Supertonic-3** | Multilingual TTS, 31 languages (`en`, `ko`, `ja`, `ar`, `bg`, `cs`, `da`, `de`, `el`, `es`, `et`, `fi`, `fr`, `hi`, `hr`, `hu`, `id`, `it`, `lt`, `lv`, `nl`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`, `tr`, `uk`, `vi`, plus `na` for numeric/language-agnostic input). 4-stage CoreML pipeline (text_encoder → duration_predictor → vector_estimator → vocoder, ~398 MB). Caller-supplied voice styles loaded from Supertonic preset JSON. 44.1 kHz mono fp32 output. Managed by `Supertonic3Manager`. | CoreML conversion of upstream `Supertone/supertonic-3`; see `Scripts/convert_supertonic3_to_coreml.py`. |
| **StyleTTS2 (LibriTTS, iteration_3)** | Reference-audio–driven zero-shot English TTS. 8-stage CoreML pipeline (`text_encoder → bert → ref_encoder → fused_diffusion_sampler → duration_predictor → fused_f0n_har_source → decoder_pre → decoder_upsample`) with 3 lazily-loaded T = 64 / 128 / 256 bucket variants of `bert` / `fused_diffusion_sampler`. 5-step ADPM2 Karras-σ diffusion sampler with α/β style blending against a speaker reference clip. 24 kHz mono fp32 output. Phonemizer reuses Kokoro's Misaki lexicon cache + BART G2P CoreML model with Misaki uppercase diphthong shorthand (`A O I Y W` → `eɪ oʊ aɪ ɔɪ aʊ`) expanded before encoding so the output matches the espeak IPA the model was trained on. Callers with a higher-quality phonemizer can bypass the stack via `StyleTTS2Manager.synthesize(ipa:...)`. See [StyleTTS2.md](TTS/StyleTTS2.md). | Zero-shot voice cloning from a single reference WAV; English only |
| **LFM3-Audio-2B** ([docs](ASR/LFM3Audio.md)) | Text-to-speech from Liquid AI's 2B audio LM (the same model as its ASR): 19 languages/locales, female/male voice, 24 kHz, streamed while it generates (MaskGIT depth decoder on the GPU, LiquidCodec on the ANE). `LFM3AudioManager.synthesize`. 4.3-4.5x RTFx on Core ML, 5.1x on Core AI (macOS 27), 37 ms to first audio on M5 Pro; macOS 15 / iOS 18+. | Shares one download with LFM3-Audio ASR and LiveASR |

## Evaluated Models (Not Supported)

Models we converted and tested but are not supported: too large for on-device deployment, limitations or superseded by better approaches.

| Model | Status |
|-------|--------|
| **KittenTTS** ([FluidAudio#409](https://github.com/FluidInference/FluidAudio/pull/409), [HF](https://huggingface.co/alexwengg/kittentts-coreml)) | Not supported due to inefficient espeak alternatives. Nano (15M) and Mini (82M) variants. |
| **Qwen3-TTS** ([FluidAudio#290](https://github.com/FluidInference/FluidAudio/pull/290), [mobius#20](https://github.com/FluidInference/mobius/pull/20), [HF](https://huggingface.co/alexwengg/qwen3-tts-coreml)) | Now 1.1GB but too slow. Needs further testing. |
| **Qwen3-ForcedAligner-0.6B** ([FluidAudio#315](https://github.com/FluidInference/FluidAudio/pull/315), [mobius#21](https://github.com/FluidInference/mobius/pull/21), [HF](https://huggingface.co/alexwengg/Qwen3-ForcedAligner-0.6B-Coreml)) | 5-model CoreML pipeline, large footprint. Low upstream adoption (Qwen ASR CoreML model downloads). |

## Model Sources

| Model | HuggingFace Repo |
|-------|-----------------|
| Parakeet TDT v3 | [FluidInference/parakeet-tdt-0.6b-v3-coreml](https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-coreml) |
| Parakeet Ultra | [FluidInference/parakeet-ultra-coreml](https://huggingface.co/FluidInference/parakeet-ultra-coreml) |
| Parakeet Redux | [FluidInference/parakeet-redux-coreml](https://huggingface.co/FluidInference/parakeet-redux-coreml) |
| Phonon-2 | [FluidInference/phonon-2-coreml](https://huggingface.co/FluidInference/phonon-2-coreml) |
| Bark 3.0 / Bark 3.0 Clean | [FluidInference/bark-3.0-coreml](https://huggingface.co/FluidInference/bark-3.0-coreml) (`bark-3.0/`, `bark-3.0-clean/`) |
| Parakeet TDT v2 | [FluidInference/parakeet-tdt-0.6b-v2-coreml](https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v2-coreml) |
| Parakeet TDT-CTC-110M | [FluidInference/parakeet-tdt-ctc-110m-coreml](https://huggingface.co/FluidInference/parakeet-tdt-ctc-110m-coreml) |
| Parakeet TDT Japanese | [FluidInference/parakeet-0.6b-ja-coreml](https://huggingface.co/FluidInference/parakeet-0.6b-ja-coreml) (hybrid: CTC preprocessor/encoder + TDT decoder/joint) |
| SenseVoiceSmall | [FluidInference/sensevoice-small-coreml](https://huggingface.co/FluidInference/sensevoice-small-coreml) |
| Nemotron 3.5 Transcribe Lite | [FluidInference/nemotron-3.5-transcribe-lite-coreml](https://huggingface.co/FluidInference/nemotron-3.5-transcribe-lite-coreml) |
| LFM3-Audio-2B | [FluidInference/lfm3-audio-2b-coreml](https://huggingface.co/FluidInference/lfm3-audio-2b-coreml) (Core ML); LM on Core AI: [FluidInference/lfm3-audio-2b-coreai](https://huggingface.co/FluidInference/lfm3-audio-2b-coreai) |
| TinyASR | [Amit-I/tinyasr-coreml](https://huggingface.co/Amit-I/tinyasr-coreml) (one folder per pack, `language-id/`, `paragraphs/`) |
| Paraformer-large (zh) | [FluidInference/paraformer-large-zh-coreml](https://huggingface.co/FluidInference/paraformer-large-zh-coreml) |
| Parakeet Unified 0.6B | [FluidInference/parakeet-unified-en-0.6b-coreml](https://huggingface.co/FluidInference/parakeet-unified-en-0.6b-coreml) (batch + streaming encoder exports, int8/fp16) |
| Nemotron Unified ASR 0.6B | [FluidInference/nemotron-labs-unified-asr-0.6b-coreml](https://huggingface.co/FluidInference/nemotron-labs-unified-asr-0.6b-coreml) (`coreml/`; also Core AI in `coreai/`) |
| Parakeet CTC 110M | [FluidInference/parakeet-ctc-110m-coreml](https://huggingface.co/FluidInference/parakeet-ctc-110m-coreml) |
| Parakeet CTC 0.6B | [FluidInference/parakeet-ctc-0.6b-coreml](https://huggingface.co/FluidInference/parakeet-ctc-0.6b-coreml) |
| Parakeet EOU | [FluidInference/parakeet-realtime-eou-120m-coreml](https://huggingface.co/FluidInference/parakeet-realtime-eou-120m-coreml) (subdirs: `/160ms`, `/320ms`, `/1280ms`) |
| Cohere Transcribe (INT8 hybrid, default) | [FluidInference/cohere-transcribe-03-2026-coreml](https://huggingface.co/FluidInference/cohere-transcribe-03-2026-coreml) (variant: `/q8`) |
| Cohere Transcribe 2.0 Nano | [FluidInference/cohere-transcribe-2.0-nano-coreml](https://huggingface.co/FluidInference/cohere-transcribe-2.0-nano-coreml) (`/q8` INT8 encoder + FP16 decoder, `/f16`) |
| Cohere Transcribe 2.0 | [FluidInference/cohere-transcribe-2.0-coreml](https://huggingface.co/FluidInference/cohere-transcribe-2.0-coreml) (`/f16` only) |
| Silero VAD | [FluidInference/silero-vad-coreml](https://huggingface.co/FluidInference/silero-vad-coreml) |
| LocalVQE | [FluidInference/localvqe-coreml](https://huggingface.co/FluidInference/localvqe-coreml) (`localvqe-v1.3-4.8M-{16ms,256ms}.mlmodelc`, `localvqe-v1.2-1.3M-{16ms,256ms}.mlmodelc`) |
| Diarization (Pyannote) | [FluidInference/speaker-diarization-coreml](https://huggingface.co/FluidInference/speaker-diarization-coreml) |
| LS-EEND | [FluidInference/ls-eend-coreml](https://huggingface.co/FluidInference/ls-eend-coreml) (per-dataset optimized variants: `/optimized/ami`, `/optimized/ch`, `/optimized/dih2`, `/optimized/dih3`) |
| Sortformer | [FluidInference/diar-streaming-sortformer-coreml](https://huggingface.co/FluidInference/diar-streaming-sortformer-coreml) |
| Kokoro ANE (v3 / legacy) | [FluidInference/kokoro-82m-coreml](https://huggingface.co/FluidInference/kokoro-82m-coreml): v3 English `ANE-v3`, Japanese `ANE-v3/ja`, Mandarin `ANE-v3/zh`; legacy `ANE`, `ANE-ja`, `ANE-zh`. Shared G2P assets remain at the repo root / language asset directories; SDK pins and cache paths are documented in [KokoroAne.md](TTS/KokoroAne.md). |
| PocketTTS | [FluidInference/pocket-tts-coreml](https://huggingface.co/FluidInference/pocket-tts-coreml) (small models under `v4/<model>/`, Phonon 31m under `phonon/phonon-31m-en/`) |
| StyleTTS2 (LibriTTS, iteration_3) | [FluidInference/StyleTTS-2-coreml/iteration_3/compiled](https://huggingface.co/FluidInference/StyleTTS-2-coreml/tree/main/iteration_3/compiled) (shared phonemizer assets pulled from [`FluidInference/kokoro-82m-coreml`](https://huggingface.co/FluidInference/kokoro-82m-coreml): `G2PEncoder.mlmodelc`, `G2PDecoder.mlmodelc`, `g2p_vocab.json`, `us_lexicon_cache.json`) |
| Supertonic-3 | [FluidInference/supertonic-3-coreml](https://huggingface.co/FluidInference/supertonic-3-coreml) |
| Nemotron Streaming (English) | [FluidInference/nemotron-speech-streaming-en-0.6b-coreml](https://huggingface.co/FluidInference/nemotron-speech-streaming-en-0.6b-coreml) (subdirs: `/560ms`, `/1120ms`, `/2240ms`) |
| Nemotron Streaming (Multilingual) | [FluidInference/Nemotron-3.5-ASR-Streaming-Multilingual-0.6b-CoreML](https://huggingface.co/FluidInference/Nemotron-3.5-ASR-Streaming-Multilingual-0.6b-CoreML) (`<lang>/<tier>ms/` subfolders) |
| Multilingual G2P (Charsiu ByT5) | [FluidInference/charsiu-g2p-byt5-coreml](https://huggingface.co/FluidInference/charsiu-g2p-byt5-coreml) |
