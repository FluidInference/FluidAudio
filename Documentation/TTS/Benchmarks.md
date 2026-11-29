# TTS Benchmarks

## Kokoro ANE v3: selected M5 Pro measurements

FluidAudio **v0.17.6** adds the opt-in `KokoroAneManager(version: .v3)`
runtime for English, Japanese and Mandarin. These are small local development
checks on **Apple M5 Pro, 24 GiB, macOS 27.0 (26A428)**, recorded October 7,
2026 (Toronto). They do not replace the historical 100-phrase results below or
establish cross-device performance or audio quality equivalence.

### Compute-policy comparison

The released runtime uses **per-stage hybrid routing**, not `.all`:
Albert / PostAlbert / Alignment / Prosody / masked decoder request
`.cpuAndNeuralEngine`; the generator requests `.cpuAndGPU`; native source/STFT
runs on CPU through Accelerate. The long-input fallback requests CPU+ANE for
Vocoder and CPU+GPU for Noise/Tail. Core ML chooses placement within each policy.
These runs predate v0.18.5, which moved PostAlbert to `.cpuOnly` (#1205) and
Alignment to a Swift copy (#1198).

| Policy applied to every Core ML model | English | Japanese | Mandarin |
| --- | ---: | ---: | ---: |
| Released hybrid routing | **49.45 ms** (40.52–66.98) | **35.85 ms** (35.41–36.36) | **53.97 ms** (45.46–58.52) |
| `.cpuAndNeuralEngine` | 511.40 ms (464.74–526.83) | 474.45 ms (451.96–522.91) | 584.19 ms (505.66–596.27) |
| `.all` | SIGABRT | SIGABRT | SIGABRT |
| `.cpuAndGPU` | SIGABRT | SIGABRT | SIGABRT |

Values are **median (minimum–maximum) of five timed runs after two discarded
warmups**, one isolated process per language/policy, serial execution, rotating
policy order by language. Timed calls within each policy are consecutive; other
desktop apps remained running. A local copy of the released pipeline changed
only the requested compute units and added diagnostic logging outside timed
runs. The public v3 API does not accept these global overrides. Native CPU work
remained unchanged.

The monotonic timer wraps `pipeline.synthesize(inputIds:style:speed:)` through
complete PCM, including native DSP and array handling, excluding text processing,
phonemization, model loading, WAV encoding and playback. These are complete-audio
latencies, not streaming first-audio measurements. They are not just the sum of
reported per-stage timers.

| Input | Voice | Audio produced by successful policies |
| --- | --- | ---: |
| The quick brown fox jumps over the lazy dog. | `af_heart` | 3.350 s |
| こんにちは、今日はいい天気ですね。 | `jf_alpha` | 3.050 s |
| 你好，欢迎使用本地语音合成。 | `zf_001` | 3.675 s |

Each policy receives identical token IDs and the same 256-float voice style for
that language at speed 1.0. Successful outputs were finite and non-silent, with
matching durations; this does not establish perceptual equivalence. Different
sentences and voices mean the rows do not rank languages by intrinsic speed.

CPU+ANE was approximately **10–13× slower** than hybrid on these inputs. The
English generator alone measured a 498.24 ms median under CPU+ANE versus
26.97 ms under hybrid. This is a routing comparison, not proof of actual ANE
execution: `.cpuAndNeuralEngine` permits CPU fallback, and Core ML has no
strict ANE-only policy.

Both `.all` and `.cpuAndGPU` aborted during **Prosody on the second warmup**
for every language, with `GPURNNOps.mm: JIT not supported` in Apple's
MetalPerformanceShadersGraph. No valid warm median is reported for those cases.
The current hybrid route completed this bounded check; it is not a claim of
sustained stability on other machines or physical iOS devices.

Source: SDK commit `ca0cbe77843d7049f0be28db57244e21fae46566` (v0.17.6), model
release `6c0750dd02ef9d981fb82f147d784a3f171755ee`, base model assets
`006395f65025af251858b1ab0a7178a6a1e73f9f`.
[Raw measurements and protocol](Measurements/KokoroV3/comparison.json),
[CSV summary](Measurements/KokoroV3/summary.csv),
[per-call records and crash logs](Measurements/KokoroV3/).

### Live demo: text to complete audio

The app wraps public `synthesizeDetailed(text:voice:speed:)`, including text
normalization and phonemization, after model loading and a discarded warmup.
It excludes WAV encoding/playback. The following are **individual screenshot
runs in “One at a time” mode**, not five-run medians
([transcribed screenshot values](Measurements/KokoroV3/live-demo-screenshots.json)):

| Language | Legacy | V3 | Legacy / V3 | V3 audio |
| --- | ---: | ---: | ---: | ---: |
| English | 149.8 ms | 79.8 ms | 1.88× | 3.35 s |
| Japanese | 305.9 ms | 57.8 ms | 5.29× | 3.05 s |
| Mandarin | 161.7 ms | 71.9 ms | 2.25× | 3.67 s |

“Together” mode generates with both runtimes concurrently, so its timings also
include shared-resource contention. Do not mix that mode with serial runs or
attribute the gap between backend and app timing to UI rendering. The screenshot
speedups vary between runs; neither 2.3× nor 5.3× is an established overall average.
Earlier conversion-only measurements use different fixtures/runtime stages and
are not interchangeable with these SDK results.

See [Kokoro setup and limits](KokoroAne.md#ane-version-3) and
[ANE placement and telemetry](../ANE_Profiler.md#kokoro-ane-v3).

## Historical corpus benchmark setup

> **Setup:** Apple M5 Pro, 24 GB, on AC — Kokoro ANE rows on macOS
> 26.6, PocketTTS / Supertonic-3 rows on macOS 26.5 (25F71).
> These legacy Kokoro ANE results used the **default** compute
> routing for these historical macOS 26.6 runs requested CPU+GPU for tail
> iSTFT and CPU+ANE for RNN stages (see the ᴷ footnote). Only the StyleTTS2 row is carried from the
> M2 reference (MacBook Air M2, 16 GB), pending a HF asset fix (see the
> ˢ footnote below).
> **Corpus:** [MiniMax Multilingual TTS Test Set][minimax] (100
> phrases / language, CC-BY-SA-4.0) — the same public corpus used
> by [MiniMax-Speech][mms], seed-tts-eval, and Gradium, so numbers
> here are directly paper-comparable.
> **Status:** Kokoro ANE (English + Mandarin + Japanese via
> `--phonemes`), PocketTTS (English), and Supertonic-3 (English) all
> complete the full 100-phrase MiniMax run on **M5 Pro** (Kokoro on
> the routing described in footnote ᴷ). Only **StyleTTS2** is **M2-only** here — its bucketed BERT
> assets ship without `model.mil`; that row carries its M2 numbers.
>
> [minimax]: https://huggingface.co/datasets/MiniMaxAI/TTS-Multilingual-Test-Set
> [mms]: https://arxiv.org/abs/2505.07916

## Why not just RTFx?

RTFx (audio_seconds / synth_seconds) is a useful single number for batch
synthesis, but for conversational use it hides the things users actually
feel:

1. **Cold start** — first model load + ANE compile after install or
   reboot. On Apple Silicon the system's `anecompilerservice` can take
   tens of seconds on first invocation; subsequent loads finish in ~1 s.
2. **TTFT (time-to-first-audio)** — for streaming agents the question
   is "how long until the user hears *something*", not "how long until
   the whole utterance is rendered". For one-shot / batch backends in
   this slice `ttft_ms == synth_ms`. **PocketTTS** is wired through
   its streaming API (`synthesizeStreaming`), so its `ttft_ms` is
   honest first-frame latency.
3. **Per-stage compute units** — legacy Kokoro ANE is a pipeline of
   7 graphs; v3 adds static buckets and native DSP. Sometimes ANE is *slower per call* but more efficient.
   The "right" compute-unit choice differs per stage.
4. **Memory footprint** — drives whether a backend is mobile-viable.
5. **Quality** — RTFx alone tells you nothing about whether the model
   pronounced "Reykjavík" or "$1,234.56" correctly. We measure WER +
   CER via Parakeet roundtrip on a fixed English corpus; non-English
   backends run with `--skip-asr` for now.

## Methodology

### Corpus

All shipped corpora come from the **MiniMax Multilingual TTS Test
Set** (`MiniMaxAI/TTS-Multilingual-Test-Set` on Hugging Face,
CC-BY-SA-4.0). The fetched files land under
`Benchmarks/tts/corpus/minimax/<lang>.txt` (24 languages × 100 phrases
= 2400 phrases) and are gitignored — populate them on demand with
`swift run fluidaudio minimax-corpus`. Attribution, revision pin,
and WER caveats live in [`MinimaxCorpus.md`](MinimaxCorpus.md).

Reference each language as `--corpus minimax-<lang>`:

| Backend     | Default corpus     | Other supported MiniMax languages              |
|-------------|--------------------|------------------------------------------------|
| Kokoro ANE  | `minimax-english` | `english` (`af_heart`); Kokoro ANE also ships `chinese` (`--variant mandarin`, voice `zf_001`) and `japanese` (`--variant japanese`, voice `jf_alpha`, built-in MeCab + Cutlet G2P; see footnote ᴶ) |
| PocketTTS   | `minimax-english`  | 6L packs: `english`, `german`, `italian`, `portuguese`, `spanish`. 24L packs: `french_24l`, `german_24l`, `italian_24l`, `portuguese_24l`, `spanish_24l` |
| StyleTTS2   | `minimax-english`  | `english` only (LibriTTS iteration_3, zero-shot from `--reference` audio) |
| Chatterbox (beta) | `minimax-english` | 18 of the 23 upstream languages via `--language` (zh/ja/he/ko/ru unported); built-in voice, macOS 15+ |
| Chatterbox Nano (beta) | `minimax-english` | `english` only; inline paralinguistic tags (`[laugh]`, `[chuckle]`, …); built-in voice, macOS 15+ |
| Paradee (beta) | `minimax-english` | `english` only; v1.2 `--voice af_heart` (default), `bf_isabella`, `am_puck`, `bm_fable` (British G2P for `bf_`/`bm_`); `--paradee-version 1.0` for v1.0 (`af_heart`); `--variant int8` (default) or `fp32` |
| Supertonic-3 | `minimax-english` | 31 ISO codes minus `zh`: `english`, `korean`, `japanese`, `arabic`, `bulgarian`, `czech`, `danish`, `german`, `greek`, `spanish`, `estonian`, `finnish`, `french`, `hindi`, `croatian`, `hungarian`, `indonesian`, `italian`, `lithuanian`, `latvian`, `dutch`, `polish`, `portuguese`, `romanian`, `russian`, `slovak`, `slovenian`, `swedish`, `turkish`, `ukrainian`, `vietnamese`. Voice styling via `--voice-style <preset.json>` |

Lines beginning with `#` are comments. Custom corpora can still be
passed with `--corpus-path <file.txt>`.

### Metrics

Per phrase:
- `ttft_ms` — time-to-first-audio. The "first audio" granularity is
  backend-defined; see [Audio chunk window
  size](#audio-chunk-window-size) below for the per-backend numbers.
  **PocketTTS** is benchmarked through `synthesizeStreaming`, so its
  `ttft_ms` is the timestamp of the first 80 ms audio frame (1920
  samples @ 24 kHz) — actually-perceptible TTFA. **Kokoro ANE,
  StyleTTS2** are batch / one-shot (`synthesize(...)` returns
  the full waveform), so `ttft_ms == synth_ms == time-to-complete-wav`
  for those — interpret it as full-wav latency, not as TTFA.
- `synth_ms` — total synth wall time.
- `audio_ms` — generated audio duration.
- `rtfx` — `audio_ms / synth_ms`.
- `wer`, `cer` — via Parakeet ASR roundtrip on the rendered WAV.
- `stage_ms` — per-stage breakdown (backend-specific keys; populated
  for Kokoro ANE; empty for PocketTTS /
  StyleTTS2 / Supertonic-3 in this report).
- Backend-specific extras: `encoder_tokens`, `acoustic_frames`,
  `chunk_count`, `frame_count`, `code_count`, `generated_token_count`,
  etc.

Aggregates:
- `cold_start_s` — `manager.initialize()` wall time.
- `first_synth_ms` — first synth call after init (still cold-ish).
- `ttft_ms_p50` / `ttft_ms_p95`.
- `warm_synth_ms_p50` / `warm_synth_ms_p95`.
- `agg_rtfx` — `Σ audio_ms / Σ synth_ms` across the corpus.
- `peak_rss_mb` — process-wide peak resident set, via
  `task_vm_info_data_t.resident_size_peak`.
- Per-category macro WER / CER.

### Audio chunk window size

What counts as "first audio" is backend-defined. The vocoder /
codec emits in fixed-size chunks; only **PocketTTS** is wired to
yield those chunks incrementally on `main`. Everything else returns
the full waveform after the full pipeline runs, so `ttft_ms` for
those backends measures full-wav latency rather than perceptual
TTFA. The consolidated [per-backend table](#per-backend-top-line)
below carries the per-backend sample rate, chunk window, and
streaming flag inline alongside the performance metrics.

For batch backends, "average latency" the user perceives is
`synth_ms` (full wav) rather than `ttft_ms` — they're equal in
that case, so the consolidated table just reports them once.

### Reproducibility

```bash
# From the package root.
swift run fluidaudio tts-benchmark \
  --backend kokoro-ane \
  --corpus minimax-english \
  --voice af_heart \
  --compute-units default \
  --output-json bench.json \
  --audio-dir bench-wavs/

# Kokoro ANE Mandarin (skip Parakeet ASR; whisper CER scored separately).
swift run fluidaudio tts-benchmark \
  --backend kokoro-ane --variant mandarin --voice zf_001 \
  --corpus minimax-chinese --skip-asr \
  --output-json bench-zh.json --audio-dir bench-wavs-zh/

# StyleTTS2 zero-shot (LibriTTS iteration_3). The shipped ref_encoder
# is fixed at [1, 1, 80, 231], so the reference must be exactly
# 2.875 s @ 24 kHz mono. Trim externally before invoking, e.g.:
#   ffmpeg -i speaker.wav -t 2.875 -ar 24000 -ac 1 -c:a pcm_s16le ref.wav
swift run fluidaudio tts-benchmark \
  --backend styletts2 --reference ref.wav \
  --corpus minimax-english \
  --output-json bench-styletts2.json --audio-dir bench-wavs-styletts2/

# Supertonic-3 (multilingual, voice-style JSON). M1.json / F1.json / …
# ship under FluidInference/supertonic-3-coreml/assets/voice_styles/.
# `--lang` defaults are inferred from the corpus name; override with
# `--language <iso>` (e.g. ja, ko, fr). No `zh` — Mandarin is Kokoro ANE.
swift run fluidaudio tts-benchmark \
  --backend supertonic3 --voice-style M1.json \
  --corpus minimax-english \
  --output-json bench-supertonic3.json --audio-dir bench-wavs-sup3/
```

The harness writes a JSON report to `--output-json` and (optionally)
keeps WAVs under `--audio-dir`. Pass `--skip-asr` to drop the ASR
roundtrip. The default ASR backend is `parakeet` for English-only
runs; pass `--asr-backend cohere --cohere-model-dir <dir>` to score
Mandarin (or any of the 14 Cohere languages) against
[Cohere Transcribe](../../Sources/FluidAudio/ASR/Cohere/).

## Results

### Per-backend top-line

Reference machine: **Apple M5 Pro, 24 GB unified memory, on AC** —
Kokoro ANE rows re-measured on **macOS 26.6** (post-[#700][i700]),
PocketTTS and Supertonic-3 rows on macOS 26.5 (`25F71`). Only the **StyleTTS2** row is carried from the
prior **MacBook Air, Apple M2 (2022), 8-core CPU / 8-core GPU /
16-core Neural Engine, 16 GB, macOS 26** (`Mac14,2`) reference — it
does not run on the M5 host (missing `model.mil` in the shipped
bucketed BERT graphs — see footnote ˢ). All M5 rows use `--compute-units
default`; for these legacy Kokoro ANE measurements that requested CPU+GPU
for Noise/Tail and CPU+ANE for the other stages (see footnote ᴷ). 100 phrases per
language. Voices are backend defaults (`af_heart` for Kokoro ANE en,
`zf_001` for Kokoro ANE zh, `alba` for PocketTTS,
LibriTTS iteration_3 for StyleTTS2). English WER / CER via Parakeet
TDT roundtrip; Mandarin CER via `whisper-large-v3-turbo`.

One consolidated table per backend × language. **Basic info**
(license, language, footprint, sample rate, max chunk per pass,
streaming flag) is merged with **performance** (TTFT, synth, RTFx,
peak RSS, WER, CER) so there is a single source of truth.

| Backend    | License    | Language (voice)          | Footprint                  | Sample rate | Max chunk per pass                                               | Streaming | TTFT p50 / p95\*  | Synth p50 / p95   | Agg RTFx  | Peak RSS | WER    | CER    |
|------------|------------|---------------------------|----------------------------|-------------|------------------------------------------------------------------|-----------|-------------------|-------------------|-----------|----------|--------|--------|
| Kokoro ANEᴷ | Apache-2.0 | en (`af_heart`)           | ~0.33 GB                   | 24 kHz      | 510 phonemes / pass (≈25–30 s of audio)                          | No        | **241 / 305 ms** | 241 / 305 ms     | **31.0×**ᴷ | 881 MB   | 0.68%ᴷ | 0.15%ᴷ |
| Kokoro ANEᴷ | Apache-2.0 | zh (`zf_001`)             | ~0.33 GB                   | 24 kHz      | 510 phonemes / pass (≈25–30 s of audio)                          | No        | **176 / 231 ms** | 176 / 231 ms     | 37.4×ᴷ     | 737 MB   | n/a‡   | 1.90%‡ |
| Kokoro ANEᴷ | Apache-2.0 | ja (`jf_alpha`)ᴶ          | ~0.33 GB                   | 24 kHz      | 510 phonemes / pass (≈25–30 s of audio)                          | No        | **210 / 320 ms** | 210 / 320 ms     | 41.6×ᴷ     | 953 MB   | n/aᴶ   | 1.51%ᴶ |
| PocketTTS (v2.1) | research   | en (`alba`, 6L pack)      | fp16 ~330 MB | 24 kHz      | 80 ms Mimi frame, streams until EOS (no fixed cap)               | Yes       | **26 / 27 ms** | 933 / 1233 ms    | **6.51×** | 761 MB   | 0.51%  | 0.08%  |
| StyleTTS2 (M2)ˢ | research   | en (LibriTTS iteration_3) | ~0.67 GB¶                  | 24 kHz      | 256 tokens / pass (≈30 s of audio max)                           | No        | 1574 / 3088 ms    | 1574 / 3088 ms    | 4.59×     | 522 MB   | 9.4%   | 4.1%   |
| Supertonic-3 (int4) | OpenRAIL-M | en (`M1`, 31-lang)        | int4 ~0.10 GB                   | 44.1 kHz    | 128 codepoints / pass (chunker splits ≥70 char Latin / 57 CJK)   | No        | **81 / 120 ms** | 81 / 120 ms     | **94×** | 197 MB   | 1.02%ᶜ | 0.31%ᶜ |

ᴷ **Historical legacy routing on macOS 26.6:** `.aneTailGpu` requests
`.cpuAndNeuralEngine` for Albert, PostAlbert, Alignment, Prosody and Vocoder,
and `.cpuAndGPU` for Noise/Tail. Earlier M5/macOS 26.5 testing encountered
GPU RNN `JIT not supported` assertions with Prosody on `.all`, and BNNS
faults with tail iSTFT on CPU/ANE ([#667][i667]). The current legacy default
is OS-dependent: on OS 27+, Noise/Tail request CPU-only. Neither these
historical timings nor the short v3 checks establish long-session stability.
See [current routing and platform advisories](KokoroAne.md).

All three Kokoro ANE rows were **re-measured on macOS 26.6 after the
KokoroNoise v2 fix** ([#700][i700] — atan2 phase reconstruction,
removing the high-frequency sharpness of the v1 noise stage). The fix
is a step-change in ASR-measured quality: en WER 10.38% → **0.68%**
and CER 3.72% → **0.15%** (same Parakeet TDT roundtrip), zh CER
3.81% → **1.90%** (same whisper-large-v3-turbo methodology, see ‡).
Speed also improved across the board (en agg RTFx 28.7 → 31.0; the zh
row additionally picks up the Noise→GPU routing fix it predated:
TTFT p50 201 → 176 ms, agg RTFx 20.1 → 37.4).

ᶜ **Supertonic-3 (int4)** is measured on **M5 Pro / macOS 26.5** with
the default **int4 L-bucketed (ANE) VectorEstimator**. The int4-ANE
path drops per-phrase synth to ~80 ms vs the prior fp16-dynamic-on-CPU
path (5.55× on M2 — the speedup is the elimination of per-length
MPSGraph recompiles, not a chip effect). **WER 1.02% / CER 0.31%** —
restored to the M2 baseline (~0.84% / 0.3%) by the chunker fix in
[#669][i669]: the model degrades as a chunk approaches the 110-char /
128-token window (a 105-char *single* chunk scored 17.6% WER; a 71-char
chunk scored 0%), so `maxChunkLengthLatin` was lowered 110 → 70, keeping
every chunk in the clean regime. This cost ~20% RTFx (118× → 94×) but
cut macro WER from 6.86% to 1.02% — and confirmed the earlier "6.86%"
was chunk length, **not** an M2→M5 regression and **not** the int4
quantization (fp16/int8/int6 all scored the same 6–7% band at maxLen
110).

\* TTFT for **PocketTTS** is first-frame emit through the streaming
API (perceptual TTFA). **Kokoro ANE / StyleTTS2** both run
one-shot per phrase (no streaming yield on `main`), so for those
rows `ttft_ms == synth_ms == time-to-complete-wav`.

‡ Kokoro ANE Mandarin CER measured on the **full 100-phrase**
`minimax-chinese` corpus via `mlx-community/whisper-large-v3-turbo`
against the WAVs rendered by `tts-benchmark --backend kokoro-ane
--variant mandarin --voice zf_001 --corpus minimax-chinese --skip-asr
--audio-dir …`: **macro CER 1.90% (M5 Pro / macOS 26.6, post-#700)**,
down from 3.81% pre-fix. Hypothesis and reference are NFKC-folded,
punctuation/whitespace-stripped, and **converted traditional →
simplified (`zhconv`) before scoring** — whisper freely emits
traditional script, which is an orthography difference, not a TTS
error (unnormalized it reads 6.19%). WER is omitted because Mandarin
has no word boundaries and `WERCalculator` splits on whitespace —
word-level WER reads near 100% and is meaningless.

ᴶ **Kokoro ANE Japanese** (`jf_alpha`, ANE-ja bundle) now accepts plain
Japanese through its in-process MeCab + Cutlet frontend (#914). The historical quality number
below used the `--phonemes` G2P bypass: the 100-phrase `minimax-japanese`
corpus was phonemized offline with
[`misaki[ja]`](https://github.com/hexgrad/misaki) (the same G2P
upstream Kokoro uses for `jf_*`/`jm_*` voices) into
`ipa_phonemes|reference_text` lines, synthesis feeds the IPA, and
quality scores against the reference text. CER via
`whisper-large-v3-turbo` on **kana readings** (both sides converted
with `pykakasi` after NFKC + punctuation strip): **macro CER 1.51%**.
Raw character CER reads 4.24%, but the gap is orthographic variance
(whisper writing 頑張って where the corpus has がんばって, 私 vs
わたくし), not pronunciation error — the reading-level number is the
faithful one, mirroring the trad→simp normalization for zh. WER n/a
for the same no-word-boundary reason as zh.

¶ StyleTTS2 footprint is the sum of the shipped iteration_3 mlpackages
(text encoder + bert + ref_encoder + post_albert + alignment + prosody
+ noise + decoder + tail). The shipped ref_encoder is exported with
a fixed `[1, 1, 80, 231]` mel shape, so reference audio must be
exactly 2.875 s @ 24 kHz (300-hop). The benchmark harness expects
the caller to trim externally; mismatched durations error out at
predict time.

ˢ **StyleTTS2 (M2)** — numbers carried from the M2 reference. StyleTTS2
**cannot be re-baselined on M5** with the current assets: the shipped
length-bucketed BERT graphs (`bert_fp16_t64`, `bert_fp16_t128`,
`bert_fp16_t256`) are missing `model.mil` (only `weights` + metadata
present), so CoreML fails with `corruptedModel … Error in reading the
MIL network`. Only the base `bert_fp16.mlmodelc` is intact. This is a
broken upstream asset (re-download does not help), not an M5 issue.
Tracked in [#668][i668]; re-baseline once the bucketed `model.mil`
files are re-uploaded.

### Kokoro ANE — per-stage breakdown (default preset, MiniMax-English)

Means across 100 `minimax-english` phrases on M2 (`af_heart`,
post-laishere 7-graph chain, `default` preset). On M5 / macOS 26.5 the
main table uses the `ane-tail-gpu` preset (tail iSTFT on GPU instead of
the default routing — see footnote ᴷ), so the per-stage split there
differs. Stages map to the 7-CoreML-graph split documented in
[KokoroAne.md](KokoroAne.md). Vocoder + noise together
account for ~90% of synth time, which is the natural target for any
further per-stage compute-unit re-tuning.

| Stage         | Mean ms | % of total |
|---------------|---------|------------|
| `albert`      |   24.5  |  2.5%      |
| `post_albert` |    9.3  |  1.0%      |
| `alignment`   |    1.4  |  0.1%      |
| `prosody`     |   40.0  |  4.1%      |
| `noise`       |  169.3  | 17.5%      |
| `vocoder`     |  704.4  | 72.9%      |
| `tail`        |   17.0  |  1.8%      |
| **total**     |  965.9  | 100%       |

### Supertonic-3 — per-language breakdown (M2, default preset, `M1` voice)

Same harness, same `M1.json` voice style, same default
(`--total-steps 8 --speed 1.05 --compute-units default`). All 10
languages complete the full 100-phrase `minimax-<lang>` run.

> **Note (M2 vs M5):** this breakdown is the **M2** run at the old
> 110-char chunk cap. On **M5 Pro / macOS 26.5** with the int4 default
> and the [#669][i669] chunker fix (`maxChunkLengthLatin` 110 → 70),
> English scores **WER 1.02% / CER 0.31%** — in line with the 0.84% /
> 0.32% here. The per-language non-English rows below have **not** been
> re-measured with the shorter chunk cap; expect a similar improvement
> on the longer-phrase languages.

WER / CER for English is from the in-process Parakeet TDT
roundtrip. The nine non-English rows were synthesized with
`--skip-asr` (Parakeet is English-only), then scored offline by
transcribing the saved WAVs with **`mlx-community/whisper-large-v3-turbo`**
and computing WER / CER against the corpus references with
`jiwer` after NFKC + lowercase + punctuation-strip normalization.
Peak RSS is process-wide so the English row is inflated by the
additional Parakeet models held in memory; the nine non-English
rows reflect Supertonic-3 in isolation.

| Language        | Code | Synth p50 / p95   | Agg RTFx | Peak RSS | WER†    | CER†   |
|-----------------|------|-------------------|----------|----------|---------|--------|
| English         | en   | **479 / 6491 ms** | 5.55×    | 679 MB‡  | 0.84%   | 0.32%  |
| Arabic          | ar   | 427 / 5827 ms     | 6.76×    | 396 MB   | 3.81%   | 1.16%  |
| French          | fr   | 926 / 5897 ms     | 5.58×    | 292 MB   | 3.32%   | 1.13%  |
| German          | de   | **313 / 2318 ms** | 8.75×    | 345 MB   | **0.66%** | **0.45%** |
| Italian         | it   | 691 / 4626 ms     | 11.05×   | 486 MB   | **0.64%** | **0.29%** |
| Japanese        | ja   | 643 / 2058 ms     | 8.69×    | 329 MB   | 98.33%§ | 9.30%  |
| Korean          | ko   | 438 / 1599 ms     | **11.36×** | 370 MB | 11.54%§ | 4.23%  |
| Russian         | ru   | **321 / 6563 ms** | 7.97×    | 356 MB   | 4.06%   | 1.30%  |
| Spanish         | es   | **354 / 583 ms**  | **15.90×** | 351 MB | 1.28%   | 0.57%  |
| Vietnamese      | vi   | 776 / 3934 ms     | 7.02×    | 440 MB   | 9.60%   | 8.33%  |

† Non-English WER / CER produced offline with
`mlx-community/whisper-large-v3-turbo` against the saved WAVs;
text normalized (NFKC + lowercase + punctuation strip) before
scoring. English uses the in-process Parakeet TDT roundtrip.

‡ English row includes Parakeet TDT loaded in-process for the
ASR roundtrip; the other nine rows ran with `--skip-asr` so the
RSS column reflects only the four Supertonic-3 graphs + indexer.

§ Japanese / Korean have no whitespace word boundaries; `jiwer.wer`
splits on whitespace, so the Japanese WER is meaningless (CER 9.3%
is the right metric). Korean's WER is borderline meaningful because
the corpus uses spaced words.

### About the WER / CER numbers

The MiniMax corpus mixes short conversational phrases, medium news
headlines, and long narrative paragraphs. WER on the long tail is
sensitive to the ASR + text-normalizer stack (e.g. `"3,5%"` →
`"three point five percent"` vs. `"three and a half percent"`); per
the [upstream community
discussion](https://huggingface.co/datasets/MiniMaxAI/TTS-Multilingual-Test-Set/discussions/10),
absolute WER is best read **relatively** (backend A vs. backend B on
the same corpus + same ASR + same normalizer) rather than against
raw paper numbers.

[i667]: https://github.com/FluidInference/FluidAudio/issues/667
[i668]: https://github.com/FluidInference/FluidAudio/issues/668
[i669]: https://github.com/FluidInference/FluidAudio/issues/669
[i700]: https://github.com/FluidInference/FluidAudio/pull/700
