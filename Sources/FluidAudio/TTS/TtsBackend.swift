#if TTS
import Foundation

/// Available TTS synthesis backends.
public enum TtsBackend: Sendable {
    /// PocketTTS — flow-matching language model, autoregressive streaming synthesis.
    case pocketTts
    /// PocketTTS small models (pocket-tts 4.0.0: 18m / 7m / 2m English, with
    /// reward-fine-tuned twins) — the FlowLM runs on the Neural Engine through
    /// one MLState multifunction package, the Mimi decoder in fp32 on the CPU
    /// (`PocketTtsSmallManager`, `mimiPrecision`). macOS 15+/iOS 18+ only.
    case pocketTtsSmall
    /// laishere/kokoro 7-stage CoreML chain (ALBERT → PostAlbert → Alignment →
    /// Prosody → Noise → Vocoder → Tail) with per-stage ANE/GPU assignment.
    case kokoroAne
    /// StyleTTS2 (LibriTTS, iteration_3) — 8-stage CoreML pipeline:
    /// `text_encoder → bert → ref_encoder → fused_diffusion_sampler →
    /// duration_predictor → fused_f0n_har_source → decoder_pre →
    /// decoder_upsample`. Reference-audio-driven style; 24 kHz mono output.
    ///
    /// > Note: Phonemization mirrors Kokoro — Misaki preprocessed lexicon
    /// > (`us_lexicon_cache.json`) lookup first, BART G2P CoreML
    /// > (`G2PEncoder.mlmodelc` / `G2PDecoder.mlmodelc`) for OOV English
    /// > words. Misaki's 5-char ASCII diphthong shorthand
    /// > (`A O I Y W` → `eɪ oʊ aɪ ɔɪ aʊ`) is expanded before encoding so
    /// > the output matches the espeak IPA StyleTTS2 was trained on.
    /// > Callers with their own espeak-compatible phonemizer can bypass
    /// > the entire stack via `StyleTTS2Manager.synthesize(ipa:...)`.
    case styletts2
    /// Supertonic-3 v1.7.3 — 4-stage CoreML pipeline:
    /// `text_encoder → duration_predictor → vector_estimator (8-step
    /// flow-matching diffusion with CFG) → vocoder`. Multilingual
    /// (31 languages), 44.1 kHz mono output. Voice styling via per-voice
    /// JSON (`style_ttl` / `style_dp` tensors).
    case supertonic3
    #if LuxTTS
    /// LuxTTS (ZipVoice-Distill) — zero-shot voice cloning conditioned on a
    /// short prompt clip + transcript. 3-stage CoreML pipeline
    /// (`TextEncoder → FmDecoder ×4 anchor-Euler steps → fixed-shape Vocos
    /// vocoder`), 48 kHz mono output.
    ///
    /// English text input runs through the bundled espeak-parity G2P
    /// (`LuxTtsG2p`); pre-phonemized espeak IPA is accepted via
    /// `LuxTtsManager.synthesize(phonemes:...)`.
    case luxtts
    #endif
    /// NeuTTS-2E — emotional English TTS: Qwen3 236M backbone emits NeuCodec
    /// speech tokens autoregressively (top-k sampling, MLState KV cache —
    /// macOS 15+/iOS 18+ only), decoded to 24 kHz audio by the NeuCodec
    /// decoder. Seven emotions × four fixed speakers; BPE text input, no
    /// phonemizer.
    ///
    /// - Note: Beta — this is a beta model conversion; API, model artifacts, and accuracy may change.
    case neuTts
    /// Inflect v2 (Micro / Nano, beta) — ultra-tiny VITS-family English TTS
    /// (9.4M / 4.0M params, 24 kHz mono). Fixed-shape encoder + duration
    /// predictor, host-side duration expansion + prior sampling, then a
    /// bucketed HiFiGAN synthesizer. English frontend shared with StyleTTS2
    /// (espeak-approximated Misaki + BART G2P); feed IPA directly via
    /// `InflectManager.synthesize(ipa:)` to bypass it.
    ///
    /// - Note: Beta — this is a beta model conversion; API, model artifacts, and accuracy may change.
    case inflect
    /// Chatterbox Multilingual (ResembleAI) — T3 Llama-520M emits S3 speech
    /// tokens autoregressively (CFG batch 2, alignment-analyzer EOS control,
    /// MLState KV cache — macOS 15+/iOS 18+ only), decoded to 24 kHz audio by
    /// the S3Gen flow-matching mel decoder + HiFT vocoder. 18 of the 23
    /// upstream languages (zh/ja/he/ko/ru need language-specific text
    /// preprocessing not yet ported); built-in voice only.
    ///
    /// - Note: Beta — this is a beta model conversion; API, model artifacts, and accuracy may change.
    case chatterbox
    /// Chatterbox Nano (ResembleAI) — 110M English TTS: T3 GPT2-small emits
    /// S3 speech tokens autoregressively (batch 1 — no CFG, no alignment
    /// analyzer; MLState KV cache — macOS 15+/iOS 18+ only), decoded to
    /// 24 kHz audio by the S3Gen 2-step meanflow mel decoder + HiFT vocoder.
    /// Paralinguistic tags (`[laugh]`, `[chuckle]`, …) inline in the text;
    /// built-in voice only.
    ///
    /// - Note: Beta — this is a beta model conversion; API, model artifacts, and accuracy may change.
    case chatterboxNano
    /// Paradee-8M (beta) — Kokoro-82M distilled to ~8M params, 24 kHz
    /// English; v1.2 has four voices (two British, read with British
    /// phonemes), v1.0 has `af_heart`. Two CoreML graphs (text side → host
    /// duration expansion + source noise → acoustic side); KokoroAne's English
    /// frontend feeds it. CPU / ANE only (the LSTMs abort on the GPU).
    ///
    /// - Note: Beta — this is a beta model conversion; API, model artifacts, and accuracy may change.
    case paradee
}
#endif
