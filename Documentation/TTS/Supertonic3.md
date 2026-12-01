# Supertonic-3 (v1.7.3) Swift Inference

Multilingual flow-matching diffusion TTS. 31 languages, 44.1 kHz mono
Float32 output, voice styling via per-speaker JSON tensors. 4-stage
CoreML pipeline at ~398 MB total.

## Overview

Supertonic-3 is a 4-stage CoreML port of
[supertone-inc/supertonic](https://github.com/supertone-inc/supertonic)
v1.7.3. Each utterance runs:

```
text → text_encoder       → text_emb       [1, 256, 128]
text → duration_predictor → duration       [1]
       vector_estimator   ×8 denoising steps (flow-matching diffusion w/ CFG)
       vocoder            → 44.1 kHz mono Float32 wav
```

The `vector_estimator` stage is the cost center: 8 denoising steps with
classifier-free guidance built into the graph (W_COND = 4.0,
W_UNCOND = 3.0). Voice identity rides on two style tensors
(`style_ttl`, `style_dp`) loaded from per-speaker JSON presets — the
upstream repo ships `M1`/`F1`/`M2`/`F2`/… and the FluidInference mirror
re-publishes them under `voice_styles/`.

## Quick Start

### CLI

```bash
swift run fluidaudiocli tts "Hello from Supertonic three." \
    --backend supertonic3 \
    --lang en \
    --voice-style path/to/M1.json \
    --output ~/Desktop/sup3-demo.wav
```

`--voice-style` is required and must point at a Supertonic voice preset
JSON. On first invocation the CLI downloads the four `.mlmodelc`
bundles plus `tts.json` and `unicode_indexer.json`; subsequent calls
reuse the disk cache.

Optional flags:

| Flag | Default | Notes |
|---|---|---|
| `--lang <code>` | `en` | One of the 31 supported ISO codes — see [Languages](#languages) |
| `--total-steps <n>` | `8` | Denoising step count; lower trades quality for latency |
| `--speed <f>` | `1.05` | Speech-rate multiplier; divides predicted duration |
| `--ve-variant <v>` | `fp16` | VectorEstimator build — `fp16`, `int8`/`int6`/`int4` (ANE-bucketed), or `dyn-int8`/`dyn-int6`/`dyn-int4` (dynamic CPU/GPU). See [VectorEstimator variants](#vectorestimator-variants) |

### Swift

```swift
import FluidAudio

let manager = try await Supertonic3Manager.downloadAndCreate(
    computeUnits: .cpuAndNeuralEngine,
    vectorEstimator: .aneBucketed(.int6)   // optional; this is the default
)

let style = try Supertonic3VoiceStyle.load(
    from: URL(fileURLWithPath: "/path/to/M1.json"))

let (samples, _) = try await manager.synthesize(
    text: "Hello from Supertonic three.",
    language: "en",
    style: style)
// `samples`: Float32 PCM, 44.1 kHz mono.
```

## Pipeline

```
text                       voice style JSON (M1.json …)
  |                                |
  v                                v
Supertonic3TextChunker       Supertonic3VoiceStyle.load
  |  (paragraph → sentence       |  (style_ttl  [1, 50, 256]
  |   → comma → word, 110         |   style_dp  [1,  8,  16])
  |   chars Latin / 57 CJK)       |
  v                                |
Supertonic3UnicodeProcessor        |
  |  (NFKD → strip emoji →         |
  |   <lang>…</lang> tags →        |
  |   65536-entry codepoint        |
  |   indexer → text_ids, mask)    |
  | text_ids   [1, 128]            |
  | text_mask  [1, 1, 128]         |
  v                                v
Supertonic3Synthesizer  (4 CoreML stages, batch = 1)
  ├─ text_encoder       text_ids + style_ttl  → text_emb     [1, 256, 128]
  ├─ duration_predictor text_ids + style_dp   → duration     [1]
  ├─ vector_estimator   ×8 denoising steps    → denoised_latent
  │     (flow-matching diffusion w/ CFG; current_step/total_step
  │      drive σ schedule; style_ttl + text_mask + latent_mask
  │      condition each step)
  └─ vocoder            denoised_latent       → wav (44.1 kHz mono Float32)
```

The flow-matching loop iterates `vector_estimator` `totalSteps` (= 8)
times, feeding each `denoised_latent` back in as the next step's
`noisy_latent`. CFG is fused into the model — Swift only supplies the
`current_step` / `total_step` scalars.

## Files

| File | Role |
|---|---|
| `Supertonic3Manager.swift` | Public actor — `initialize()`, `downloadAndCreate()`, `synthesize(text:language:style:totalSteps:speed:silenceDuration:maxChunkLength:)`, `cleanup()` |
| `Supertonic3Constants.swift` | Compile-time constants (44.1 kHz, T=128 token cap, 8 default steps, 31-language whitelist, chunker caps) |
| `Supertonic3Error.swift` | Per-module `Error, LocalizedError` enum |
| `Supertonic3Types.swift` | `Supertonic3Config` (`tts.json` schema) + `Supertonic3VoiceStyle` (decoded style tensors) |
| `Assets/Supertonic3ModelStore.swift` | Actor — loads the 4 `.mlmodelc` bundles + `tts.json` + `unicode_indexer.json` |
| `Assets/Supertonic3ResourceDownloader.swift` | HuggingFace pull for `FluidInference/supertonic-3-coreml` |
| `Pipeline/Preprocess/Supertonic3UnicodeProcessor.swift` | NFKD normalize + emoji strip + symbol replace + `<lang>` wrap + 65536-entry codepoint → token-id lookup, pads to fixed T=128 |
| `Pipeline/Preprocess/Supertonic3TextChunker.swift` | Sentence-aware chunker (110 chars Latin, 70 with int4, 57 CJK) for long utterances |
| `Pipeline/Synthesize/Supertonic3Synthesizer.swift` | 4-stage CoreML driver — text_encoder + duration_predictor → 8-step vector_estimator → vocoder |
| `Pipeline/Synthesize/Supertonic3LatentSampler.swift` | Noisy-latent + latent-mask sampling for the flow-matching loop |
| `Pipeline/Synthesize/Supertonic3MultiArray.swift` | `MLMultiArray` ergonomics shared by the synthesizer stages |

## Text preprocessing

Mirrors the upstream `UnicodeProcessor` from
[Helper.swift](https://github.com/supertone-inc/supertonic/blob/main/swift/Sources/Helper.swift):

1. NFKD decompose (`decomposedStringWithCompatibilityMapping`).
2. Strip emoji codepoints in the wide Unicode planes.
3. Replace dashes / quotes / brackets / arrows with ASCII equivalents.
4. Drop decorative symbols (`♥`, `☆`, `\\`, …).
5. Expand a small set of abbreviations (`@` → " at ", `e.g.,` →
   "for example,", `i.e.,` → "that is,").
6. Tighten spacing around punctuation; collapse repeated quotes.
7. Append `.` if no terminal punctuation.
8. Wrap with `<lang>…</lang>` tags.
9. Map each Unicode scalar through `unicode_indexer.json` (a flat
   `[Int64]` array keyed by codepoint) — unknown scalars receive `-1`
   so the model can mask them.

The `text_encoder` + `duration_predictor` models pin the T axis at
**128**; longer inputs are truncated and shorter ones zero-padded. The
chunker keeps each pass under 110 Latin characters (70 with an int4
VectorEstimator, see below) or 57 CJK characters, and splits further any chunk
whose NFKD codepoints plus `<lang>` tags would not fit the 128-token window.

## Voice styles

`Supertonic3VoiceStyle` loads two style tensors from a per-speaker JSON:

| Field | Shape | Consumed by |
|---|---|---|
| `style_ttl` | `[1, 50, 256]` | `text_encoder` + every `vector_estimator` step |
| `style_dp` | `[1, 8, 16]` | `duration_predictor` |

The upstream repo ships `M1` / `M2` / `F1` / `F2` etc. as static JSON
files under
[`FluidInference/supertonic-3-coreml/voice_styles/`](https://huggingface.co/FluidInference/supertonic-3-coreml/tree/main/voice_styles).
Pass any of those to `Supertonic3VoiceStyle.load(from:)`; the decoded
struct is `Sendable` and can be reused across many synthesize calls.

## Languages

31 ISO codes plus `"na"` (language-agnostic / numeric):

```
en  ko  ja  ar  bg  cs  da  de  el  es  et  fi
fr  hi  hr  hu  id  it  lt  lv  nl  pl  pt  ro
ru  sk  sl  sv  tr  uk  vi  na
```

No Chinese (`zh`) — Supertonic-3 was not trained on Mandarin. Use
[`KokoroAne`](KokoroAne.md) with `--variant mandarin` for Mandarin
TTS in FluidAudio.

`Supertonic3Constants.cjkLanguages = ["ko", "ja"]` uses a tighter
57-char chunk cap to leave headroom inside the 128-token window —
CJK uses more codepoints per visible character after NFKD.

## Models

All CoreML packages live under
[`FluidInference/supertonic-3-coreml`](https://huggingface.co/FluidInference/supertonic-3-coreml).

| Stage | mlmodelc | Notes |
|---|---|---|
| Text encoder | `TextEncoder_v2.mlmodelc` | T=128 fixed, outputs `text_emb [1, 256, 128]` |
| Duration predictor | `DurationPredictor_v2.mlmodelc` | T=128 fixed, outputs scalar `duration` |
| Vector estimator | `VectorEstimator_v2.mlmodelc` | FP16 dynamic (RangeDim), CPU/GPU. 8 denoising steps with fused CFG (W_COND = 4.0, W_UNCOND = 3.0). See [variants](#vectorestimator-variants) for quantized / ANE builds |
| Vocoder | `Vocoder.mlmodelc` | Outputs `wav` at 44.1 kHz mono Float32 |

### v2 bundles (edge-pad fix)

Upstream's ConvNeXt depthwise convs (text encoder, duration predictor, vector
estimator) pad both sides with `mode=edge` on the *unpadded* sequence. The
CoreML pipeline right-pads text to T=128 and, for the ANE buckets, the latent
to L=128/256/512, so the v1 conv at the last valid frame read masked zeros
instead of a replicated frame. That shortened durations ~1 %, shifted
`text_emb` by up to ~0.3, and left audible energy in the last ~250 ms of each
chunk on the bucketed path. The `_v2` builds fill padded frames with the last
valid frame before each such conv (identical math when nothing is padded).
Same inputs/outputs, sizes and ANE placement as v1; the causal vocoder is
unchanged. The v1 bundles stay in the repo for older FluidAudio releases.

Companion assets:

| File | Role |
|---|---|
| `tts.json` | Sample rate, chunk-compress factor, base chunk size — overrides the compile-time defaults in `Supertonic3Constants` |
| `unicode_indexer.json` | Flat `[Int64]` array, indexed by codepoint, mapping every Unicode scalar to a model token id |
| `voice_styles/*.json` | Per-speaker `style_ttl` / `style_dp` tensors |

## VectorEstimator variants

`VectorEstimator` is the cost center (run once per denoising step × 8), so it
ships in 12 weight-compressed builds under
[`FluidInference/supertonic-3-coreml/VectorEstimatorVariants/`](https://huggingface.co/FluidInference/supertonic-3-coreml/tree/main/VectorEstimatorVariants).
Select one via `Supertonic3Manager(vectorEstimator:)` or the `--ve-variant`
CLI flag. Two independent axes:

**Shape → compute device.** Dynamic (RangeDim) shapes cannot use the ANE
(Core ML rejects data-dependent shapes), so they run on CPU/GPU. Fixed-length
builds land ~94–96% on the Neural Engine (~2.7× faster end-to-end). The
synthesizer pads each chunk's latent up to the smallest bucket ≥ its length and
trims back before the vocoder; the bucket model is loaded lazily. Per-chunk
length is bounded by the chunker (110/70/57 characters), so the **L128** or
**L256** bucket covers it.

| `Supertonic3VectorEstimator` | `--ve-variant` | shape | device | bundle |
|---|---|---|---|---|
| `.fp16Dynamic` | `fp16` | RangeDim | CPU/GPU | `VectorEstimator_v2.mlmodelc` (repo root) |
| `.dynamic(q)` | `dyn-int8` / `dyn-int6` / `dyn-int4` | RangeDim | CPU/GPU | `VectorEstimatorVariants/VectorEstimator_v2_int{8,6,4}.mlmodelc` |
| `.aneBucketed(q)` (default `int6`) | `int8` / `int6` / `int4` | fixed L=128/256/512 | **ANE** | `VectorEstimatorVariants/VectorEstimator_v2_L{128,256,512}_int{8,6,4}.mlmodelc` |

**Quantization → size only** (placement and latency are unchanged — ANE compute
is precision-independent). All are post-training, weight-only:

| suffix | method | size vs FP16 | quality |
|---|---|---|---|
| `int8` | linear, per-channel symmetric int8 | ~2.0× smaller (64.5 MB) | transparent (closest to FP16) |
| `int6` | 6-bit k-means palettization | ~2.5× smaller (48.4 MB) | very good |
| `int4` | 4-bit k-means palettization | ~3.9× smaller (32.5 MB) | perceptually clean in A/B listening |

Only the selected build downloads (via the variant filter), so non-default
choices add no cost to other configurations. Max audio per chunk for the fixed
buckets is `L × 0.0697 s` (L128 ≈ 8.9 s, L256 ≈ 17.8 s, L512 ≈ 35.7 s); the
synthesizer picks the smallest bucket that fits.

> Quality note: waveform/spectral SNR of the quantized builds vs FP16 looks low,
> but that is **diffusion trajectory divergence, not degradation** — an 8-step
> flow-matching ODE under a slightly-perturbed vector field lands on a
> different-but-valid sample, and sample-aligned SNR is phase-sensitive. Judge by
> listening (or ASR), not waveform SNR.

## Known issues

- **No Chinese.** Supertonic-3's training set does not include Mandarin.
  Use KokoroAne `--variant mandarin` for `zh`.
- **Voice styles download on first use.** The four model files +
  `unicode_indexer.json` + `tts.json` come down on first init; a voice
  style JSON is downloaded on first use by
  `Supertonic3ResourceDownloader.loadVoiceStyle`, or can be passed as a path.
- **Fixed 128-token cap.** Single-pass utterances are bounded by the
  encoder window. The chunker silently splits longer text and
  concatenates per-chunk audio with `silenceDuration` (default 0.05 s)
  in between — fine for paragraphs, but per-chunk prosody continuity
  is not preserved.
- **Chunk length and the VectorEstimator.** The int4 builds lose words on
  longer chunks; int6, int8 and fp16 do not. Eight 126–176-character English
  sentences (voice M1), transcribed with Parakeet v3 (#1191):

  | VectorEstimator | Cap 70 | Cap 90 | Cap 110 | Cap 140 |
  |---|---:|---:|---:|---:|
  | `.aneBucketed(.int4)` | 0.5% | 3.6% | 4.1% | 7.3% |
  | `.aneBucketed(.int6)` (default) | | | 0.0% | 0.0% |
  | `.aneBucketed(.int8)` | | | | 0.0% |
  | `.fp16Dynamic` | 0.0% | | | 0.0% |

  So the default is `.aneBucketed(.int6)` (48 MB more than int4, same speed)
  with 110-character chunks, which keeps most sentences in one or two pieces;
  int4 builds keep the 70-character cap. Pass `maxChunkLength` to `synthesize`
  to override. Any chunk that would not fit the 128-token window is split
  further, so a large cap never cuts text off (English tops out near 119
  characters). Korean and Japanese stay at 57 characters (not re-measured).
- **WER on whitespace-free scripts.** Korean / Japanese have no word
  boundaries; `WERCalculator` splits on whitespace and reports
  near-100% WER. Trust CER on those rows.

## License

- **Supertonic-3 model weights:** BigScience Open RAIL-M, inherited from
  [Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3).
  The Core ML files are a conversion/quantization of that release, so apps
  that redistribute them must carry the license's use restrictions and a copy
  of the license (§4). The `supertone-inc/supertonic` GitHub repo's MIT license
  covers only Supertone's sample code, not the weights.
- **FluidAudio SDK:** Apache 2.0.
