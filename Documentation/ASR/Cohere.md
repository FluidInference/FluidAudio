# Cohere Transcribe

> **Beta**
>
> Encoder-decoder ASR using [Cohere Transcribe 03-2026](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026)
> or [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
> converted to CoreML. The FluidAudio integration uses a mixed-precision pipeline
> (INT8 encoder + FP16 cache-external decoder; the full 2.0 model is FP16 only)
> exposed through `CoherePipeline`. Pick the checkpoint with
> `CohereAsrConfig.Model` (`.transcribeMarch2026`, the default, `.transcribe2Nano`
> or `.transcribe2`); all three repos ship the same file names, so `loadModels`
> checks the decoder's layer and KV-head counts against the chosen checkpoint
> and refuses a mismatch.

## Cohere Transcribe 2.0 and 2.0 Nano

[Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(450M parameters, Apache-2.0, released 2026-12-07) covers the same 14
languages as 03-2026 with a quarter of the parameters and, per its model card,
a better average word error rate. It adds language detection and a choice of
verbatim or clean transcripts. Its Core ML export shares the file names and
the decoder contract of the 03-2026 export, so `CoherePipeline` runs both; pass
`model: .transcribe2Nano` to `loadModels` and the pipeline builds the 2.0
prompt.

| | 03-2026 | 2.0 Nano | 2.0 |
|---|---|---|---|
| Encoder | 48-layer Conformer, width 1280, LayerNorm | 24-layer FastConformer, width 768, RMSNorm, RoPE, QK-norm, SwiGLU | as Nano, 48 layers, width 1280 |
| Decoder | 8 layers, 8 heads | 4 layers, 8 query / 4 KV heads (GQA), RoPE | 8 layers, 8 query / 4 KV heads, RoPE |
| Prompt | 10 tokens, language required | 6 tokens: `▁ <\|startofcontext\|> <\|startoftranscript\|> <\|pnc\|> <\|verbatim\|>\|<\|clean\|> <\|xx\|>\|<\|unklang\|>` | same as Nano |
| Language | `language:` must be set | `language: nil` lets the model detect it (upstream: as good as the label on clips ≥ 4 s) | same as Nano |
| Transcript mode | – | `transcriptMode: .verbatim` (default) or `.clean` | same as Nano |
| Encoder weights | INT8 1.8 GB | INT8 345 MB (fp16 685 MB) | FP16 3.7 GB only (INT8 destroys its output, see below) |
| FP16 decoder | 291 MB | 160 MB | 289 MB |
| Encoder per 35 s window (ANE, M5 Pro) | ~1.2 s | 70–95 ms (41 ms in a Python Core ML harness) | ~1.3 s (Python Core ML harness) |
| Decoder (ANE) | 0.34 s warm for a 16.9 s clip (table below) | ~2.5 ms per token | ~8.5 ms per token (Python harness) |
| Release CLI, whole `transcribeLong` call (M5 Pro) | 16.9 s clip ~1.5 s (compute-units table below) | 23.7 s French clip 0.37–0.48 s (49–64x); 147 s English 1.7–2.3 s (63–85x); 107 s Japanese, pause chunks, 1.6–1.8 s (60–65x) | 23.7 s clip 1.70 s (14x); 147 s English 6.6 s (22x); 107 s Japanese 10.4 s (10x) |
| Max RSS, release CLI, 3 calls (`/usr/bin/time -l`) | 7.4 GB (table below) | 80 MB | 4.2 GB |
| Default anti-loop filters | repetition penalty 1.1, no-repeat 3-gram | none (plain greedy, as upstream) | none |
| Word timestamps | – | `wordTimings` (10 ms) from the CTC + word boundary heads, `cohere_encoder_v2` + `cohere_alignment_head` (51 MB FP32) | same, 81 MB heads |

Both decoders are static 256-slot cache-external graphs (`DecoderVariant.v3`);
the runtime reads the layer count from the `k_cache_N` inputs and the KV-head
count from the `k_cache_0` shape, so the 4-layer 4-KV-head Nano decoder and the
8-layer 8-head 03-2026 decoder run through one loop. The 2.0 encoder uses the
upstream subsampling arithmetic for the valid frame count
(`CohereAsrConfig.Model.encoderValidFrames`), not the proportional estimate of
the 03-2026 port.

Parity against `transformers` 5.27.0 (fp32, greedy) on the 28 FLEURS clips
shipped in the upstream repo's `tests/` (two per language, with the language
given): both Nano encoders are token-identical on 26/28. Both drop a trailing
period on one English clip; the FP16 encoder also writes `τον` for `το` once
in a 177-token Greek clip, the INT8 encoder instead ends one French clip two
words early. The full 2.0 model in FP16 is token-identical on 28/28. The Swift
CLI with FluidAudio's own mel front-end reproduces the Python Core ML harness
clip for clip. Word timestamps come from the 2.0 checkpoints' alignment heads;
see "Word timestamps" below.

The full 2.0 model ships in FP16 only. Its encoder carries massive-activation
channels (values near 7,000 next to O(1) ones from layer 8 on); INT8 weights,
per-channel or blockwise, change where those activations form and the output
collapses (per-frame cosine against fp32 down to 0 even with fp32 compute),
while the Nano's weights tolerate per-channel INT8. The export also rewrites
every RMSNorm so fp16 does not overflow on those channels; see the conversion
notes in model-lab.

```swift
let models = try await CoherePipeline.loadModels(
    encoderDir: dir, decoderDir: dir, vocabDir: dir,
    model: .transcribe2Nano)
let result = try await CoherePipeline().transcribeLong(
    audio: samples, models: models,
    language: nil,            // detect; or .japanese etc.
    transcriptMode: .clean)   // or .verbatim
```

```bash
swift run -c release fluidaudiocli cohere-transcribe audio.wav \
    --model 2.0-nano --model-dir /path/to/cohere-transcribe-2.0-nano-coreml/q8 \
    --language auto --transcript-mode clean
```

With `language: nil` the long-form path cannot know whether the speech is
Japanese or Chinese, so it uses the 35 s sliding window rather than the
pause-aligned chunks those languages get when named (#1140).

## Model

**CoreML models**:
- 03-2026 INT8 hybrid (default, `Repo.cohereTranscribeCoreml`): [FluidInference/cohere-transcribe-03-2026-coreml](https://huggingface.co/FluidInference/cohere-transcribe-03-2026-coreml) `q8/` — 1.8 GB encoder, iOS 18+
- 03-2026 FP16 reference: [FluidInference/cohere-transcribe-cache-external-coreml](https://huggingface.co/FluidInference/cohere-transcribe-cache-external-coreml) — 3.6 GB encoder, iOS 17+
- 2.0 Nano: [FluidInference/cohere-transcribe-2.0-nano-coreml](https://huggingface.co/FluidInference/cohere-transcribe-2.0-nano-coreml) — `q8/` INT8 encoder (345 MB) + FP16 decoder, `f16/` FP16 encoder (685 MB)
- 2.0: [FluidInference/cohere-transcribe-2.0-coreml](https://huggingface.co/FluidInference/cohere-transcribe-2.0-coreml) — `f16/` FP16 encoder (3.7 GB) + FP16 decoder (289 MB)

The integration splits the encoder and decoder across precisions. Pass
`encoderDir` + `decoderDir` to `CoherePipeline.loadModels` when the two
variants live in different directories.

## Architecture (03-2026; the 2.0 differences are in the table above)

- **Encoder**: 48-layer Conformer, hidden size 1280, mel input `[1, 128, 3500]`
  (35 s at 10 ms hop), output `[1, 438, 1024]` (FP16)
- **Decoder**: 8-layer transformer with external KV cache (Parakeet pattern),
  hidden size 1024, 8 heads × 128 head-dim
- **Cache window**: 256 slots (v3 decoder, default); 108 slots in the v1/v2
  exports. The prompt and the output share the cache: the last prompt step
  already yields the first output, so the longest output per 35 s window is
  `cacheLength − promptLength + 1`: 247 with v3 and the 10-token 03-2026
  prompt (99 with v2), 251 with the 6-token 2.0 prompt (103 with v2). The
  runtime reads the length from the loaded decoder's `k_cache_0` shape.
- **Vocabulary**: 16,384 SentencePiece tokens
- **Max audio**: 35 s per call (single chunk)

### Decoder variants

| Variant | File | `attention_mask` | KV cache | Notes |
|---|---|---|---|---|
| `.v3` (default) | `cohere_decoder_cache_external_v3.mlmodelc` | static `[1, 1, 1, 256]` | 256 slots | Same graph as v2; fixes the token cap below |
| `.v2` | `cohere_decoder_cache_external_v2.mlmodelc` | static `[1, 1, 1, 108]` | 108 slots | ANE-resident static shapes |
| `.v1` | `cohere_decoder_cache_external.mlmodelc` | dynamic `RangeDim(1, 108)` | 108 slots | FP16, CPU/GPU only |

The 108-slot exports cap each 35 s window at 99 output tokens. Dense speech
(fast German, two-speaker calls) needs 150–225 tokens per window, so every
window hit the cap and the rest of the window was silently dropped — up to a
third of the words on a 25 min call ([#1013](https://github.com/FluidInference/FluidAudio/issues/1013)).
`TranscriptionResult.cappedWindows` reports how many windows ran out of
budget without emitting EOS; the CLI prints it as a warning. If you pass
`maxNewTokens` explicitly it is clamped to the cache, so the v3 decoder is
needed to get past 99 tokens per window. Dense continuous speech can still
fill 256 slots in a 35 s window (reported at about 315 words per minute,
#1237); `chunking: .pauseAligned(maxSeconds: 20)` keeps such windows
short enough to finish.

### Upstream model spec (`cohere-pytorch/config.json`)

The 35 s limit is not arbitrary — it comes straight from the upstream
config:

| Field | Value | Meaning |
|---|---|---|
| `max_audio_clip_s` | **35** | Hard cap on per-call audio length |
| `overlap_chunk_second` | 5 | Reference Python pipeline uses 5 s overlap when chunking >35 s audio |
| `pos_emb_max_len` | 5000 | Encoder positional embeddings could in theory handle 50 s, but the official preprocessor enforces 35 s |
| `preprocessor.window_size` | 0.025 | 25 ms STFT analysis window |
| `preprocessor.window_stride` | 0.01 | 10 ms hop → 100 fps |

Math chain: `35 s × 100 fps = 3500 mel frames` → CoreML encoder input
shape `[1, 128, 3500]` is baked at conversion time → Swift port mirrors
via `CohereAsrConfig.maxAudioSeconds = 35.0`.

## Supported Languages

14 languages. The prompt names the language: pass `language:` explicitly for
03-2026; the 2.0 models also accept `language: nil` and detect it.

| Code | Language | Code | Language | Code | Language |
|------|----------|------|----------|------|----------|
| en | English | fr | French | de | German |
| es | Spanish | it | Italian | pt | Portuguese |
| nl | Dutch | pl | Polish | el | Greek |
| ar | Arabic | ja | Japanese | zh | Chinese |
| ko | Korean | vi | Vietnamese | | |

## Usage

### CLI

```bash
# Single-precision (FP16 or INT8 in one dir)
swift run -c release fluidaudiocli cohere-transcribe audio.wav \
    --model-dir /path/to/cohere-fp16 \
    --language en

# Mixed precision (INT8 encoder + FP16 decoder)
swift run -c release fluidaudiocli cohere-transcribe audio.wav \
    --encoder-dir /path/to/q8 \
    --decoder-dir /path/to/f16 \
    --vocab-dir /path/to/f16 \
    --language en

# Opt the encoder into the GPU (fast, but ~10 GB of extra memory; see below)
swift run -c release fluidaudiocli cohere-transcribe audio.wav \
    --model-dir /path/to/q8 --language en \
    --encoder-compute-units all
```

`--compute-units`, `--encoder-compute-units` and `--decoder-compute-units`
take `all | cpu-only | cpu-gpu | ane`; the per-model flags override the shared
one. Both default to `ane`. `cohere-transcribe` prints the process footprint
after loading and after transcribing so the cost of a choice is visible.

### Swift API

```swift
import CoreML
import FluidAudio

let encoderDir = URL(fileURLWithPath: "/path/to/q8")
let decoderDir = URL(fileURLWithPath: "/path/to/f16")

let models = try await CoherePipeline.loadModels(
    encoderDir: encoderDir,
    decoderDir: decoderDir,
    vocabDir: decoderDir
    // encoderComputeUnits: .cpuAndNeuralEngine,  (default, see "Compute units")
    // decoderComputeUnits: .cpuAndNeuralEngine   (default)
)

let pipeline = CoherePipeline()
let result = try await pipeline.transcribe(
    audio: samples,        // 16 kHz mono Float32, up to 35 s
    models: models,
    language: .english
)
print(result.text)
print(models.cacheLength)     // 256 with the v3 decoder
print(result.cappedWindows)   // > 0 means a window ran out of decode budget
```

`transcribeLong` slides the 35 s window with a 5 s overlap over longer audio
and stitches the windows at the longest common token run inside the overlap.
The seam is cut after the matched run on both sides, so neither window's copy
of the overlap audio is emitted twice. Audio that fits one window is decoded
as one window, byte-identical to `transcribe`, whatever the options below.

Four opt-in options cover long recordings (all defaults keep the behaviour
above):

- `chunking:` — `.automatic` (default: pause chunks for a named Japanese or
  Chinese, sliding windows otherwise), `.sliding`, or
  `.pauseAligned(maxSeconds:searchSeconds:)`: non-overlapping chunks of at most
  `maxSeconds` (5–35) that end at the quietest 100 ms of the last
  `searchSeconds`; the defaults are the 20 s / 10 s the Japanese path was
  measured with (#1140). Useful on long multi-speaker English where the
  sliding merge gets seams wrong. Chunk texts of a spaceless script (named, or
  detected when every chunk reads as Han or kana) are joined directly;
  otherwise the stitched tokens are detokenized.
- `skipSilentWindows:` — windows whose peak stays below -60 dBFS
  (`CoherePipeline.isEffectivelySilent`) never reach the encoder, for muted
  mics and idle system tracks; the neighbours of a skipped window are
  concatenated rather than merged, since they share no audio.
- `maxConcurrency:` — windows decoded at once through the shared encoder and
  decoder, each with its own mel pass; results keep their order. With values
  above 1 the `encoderSeconds` / `decoderSeconds` sums cover overlapping time
  and can exceed `totalSeconds`. The bound is per call.
- `reuse:` — a `CohereWindowReuseContext`, one per recording, for an app that
  re-transcribes a recording while it grows (#1268). Calls made while the user
  is still talking (at 35 s, 65 s, 95 s…) decode the full windows, and the
  call at Stop decodes only the windows none of them saw. A window is reused
  only when its audio is byte-identical at the same start, with the same
  models and settings; stitching still runs over the whole recording, so the
  result matches a call without the context. Reused windows add nothing to
  `encoderSeconds`, `decoderSeconds` or `alignmentSeconds`. The context keeps
  up to 16 windows, with the audio of each (2.24 MB for a full window).

```bash
swift run -c release fluidaudiocli cohere-transcribe meeting.wav \
    --model 2.0-nano --model-dir /path/to/nano/q8 --language en \
    --chunking pause:24 --skip-silent --concurrency 3
```

Japanese and Chinese take a different path. There the sliding window lost a
quarter of long read speech (#1140): a window that starts a few seconds into an
utterance makes the model skip ahead to a later sentence and end early, and
windows holding several sentences drop some (upstream PyTorch does the same on
those windows). For these languages `transcribeLong` cuts the audio into
non-overlapping chunks of at most 20 s, each ending at the quietest 100 ms of
the 10 s before that limit, and joins the chunk texts. On FLEURS read speech
joined into 2–3 minute files (4 files per language, with and without 0.5 s
gaps), character error rate went from 20.0% / 15.8% to 3.8% / 7.9% for
Japanese and from 26.9% / 15.5% to 11.9% / 12.2% for Chinese. The same cut
did not help German or Spanish, whose long sentences get split, so the other
languages keep the sliding window.

`TranscriptionResult` also exposes `encoderSeconds`, `decoderSeconds`,
`alignmentSeconds` and `totalSeconds` for per-stage profiling.

### fp16 `pow` on the Neural Engine (#1242)

The first 2.0 exports squared the RMSNorm input with the Core ML `pow` op in
fp16. On an M2 Pro with macOS 15.6 that op returns 1.0 for small inputs
((−0.000393)² → 1.0), so every norm fed the next block garbage and the Neural
Engine decoded "I'm sorry. I'm sorry. …" or runs of punctuation to the token
cap, while the GPU and CPU were correct; the M5 Pro / macOS 27 the port was
validated on computes it exactly, so the bug never showed here. The fixed
exports square with `mul` (no `pow` op remains) and compute the subsampled
frame counts in INT32 (the fp16 version was off by one on that machine).
They ship as `cohere_encoder_v3` (with the alignment states) and
`cohere_decoder_cache_external_v4` on both 2.0 repos, which `loadModels`
prefers and the 2.0 repos download by default; an older download falls back
to the v2 / v3 files with a warning naming the issue. 03-2026 uses LayerNorm
and is unaffected.

### Cross-attention K/V once per window (#1237)

The v4 decoder step projects all 438 encoder frames into each layer's
cross-attention K and V on every token, although they are fixed for the
window: about 7 GFLOP per step on Nano (4 layers) and 15 GFLOP on 2.0 (8
layers). `cohere_cross_kv` computes them once per window, and
`cohere_decoder_cache_external_v5` takes them as inputs (`cross_k_N`,
`cross_v_N`) in place of `encoder_hidden_states`. The tokens are the same:
Nano q8 26/28 and 2.0 28/28 token-identical to transformers, as with v4.
`loadModels` uses v5 for the 2.0 repos and falls back to v4 when either file
is missing.

Decoder step on an M5 Pro, with the inputs built once as the pipeline does:

| Model | Units | v4 step | v5 step | `cohere_cross_kv` per window |
|---|---|---|---|---|
| 2.0 Nano | ANE | 2.26 ms | 1.88 ms | 0.90 ms |
| 2.0 Nano | GPU | 2.39 ms | 2.18 ms | 0.86 ms |
| 2.0 Nano | CPU | 4.17 ms | 1.48 ms | 2.92 ms |
| 2.0 | ANE | 4.13 ms | 3.50 ms | 1.65 ms |
| 2.0 | GPU | 4.06 ms | 3.66 ms | 1.36 ms |
| 2.0 | CPU | 8.04 ms | 2.73 ms | 5.79 ms |

End to end, a warm `cohere-transcribe` call on a 147 s English file with the
default units goes from 1.37 s to 1.20 s on Nano q8 (RTFx 107 → 122) and from
4.98 s to 4.73 s on 2.0, where the encoder dominates.

### INT8 decoder weights on 2.0 Nano (#1237)

Nano's `q8` folder quantizes the encoder only; its v5 decoder step had FP16
weights. `cohere_decoder_cache_external_v5_int8` is the same graph with
per-channel symmetric INT8 weights in all 37 matrices (embedding / LM head,
self- and cross-attention, feed-forward), 144 MB → 72 MB. Inputs and outputs
are unchanged, so it needs `cohere_cross_kv` like v5. It is the default
download and decoder for Nano q8; `loadModels` falls back to the FP16 v5
when the file is missing (an older download, or the `f16` folder).

Accuracy, FP16 → INT8 v5, verbatim mode with the language given:

| Set | WER FP16 | WER INT8 | Transcripts changed |
|---|---|---|---|
| LibriSpeech test-clean (2,620) | 2.17% | 2.17% | 11 |
| FLEURS en / fr / de / es (100 each) | 3.83 / 5.67 / 4.97 / 3.31% | 3.83 / 5.58 / 4.75 / 3.31% | 6 |
| 15 min LibriSpeech composite, with word timestamps | 1.40% | 1.44% | 1 word |

On the 28 upstream test clips, 24 are token-identical to transformers (26
with FP16; the two changes are a Chinese comma and a Greek article).

Each token reads every decoder weight once, so the INT8 file halves the bytes
read per token. On an M5 Pro that is not the bottleneck: the step takes the
same time on ANE, GPU and CPU, and the 15 min composite decodes in 7.72 s vs
7.78 s (16 alternating processes). Chips with less memory bandwidth are where
it can help.

### v4 on A14 devices (#1265)

On an iPhone 12 mini (A14, iOS 27.2.1) v5 is slower than v4. Over 8 FLEURS
clips with word timestamps on, Nano q8 took 6.43 s with v5 and 4.02 s with
v4, slower in 8 of 8 paired runs, with the same tokens, text and word times.
The INT8 v5 took about 5% off that, and v4 stayed the fastest. An iPhone 15
(A16, iOS 27.0) showed no consistent difference, but the two phones ran
different iOS builds, so the chip and the OS are not yet told apart.

An app on A14 devices can load v4 instead. Nano's `q8` folder has it, but the
default download leaves it out:

```swift
let repo = Repo.cohereTranscribe2NanoCoreml
try await ModelHub.download(
    repo, to: MLModelConfigurationUtils.defaultModelsDirectory(),
    additionalModelNames: [ModelNames.CohereTranscribe.decoderCacheExternalV4CompiledFile])
let dir = MLModelConfigurationUtils.defaultModelsDirectory(for: repo)
let models = try await CoherePipeline.loadModels(
    encoderDir: dir, decoderDir: dir, vocabDir: dir,
    model: .transcribe2Nano, decoderVariant: .v4)
```

A `decoderVariant` you pass has no fallback: `loadModels` throws
`modelNotFound` when its file is missing. The CLI takes
`--decoder-variant v4`.

### Word timestamps (2.0 and 2.0 Nano)

Cohere Transcribe 2.0 carries two small heads for word times (#1237): a CTC
head over the 80 ms frames of an early encoder block (block 8) and a word
boundary head over the 10 ms mel frames (block 18 on the Nano, 24 on 2.0),
which upstream `CohereAsrV2Processor.align_word_timestamps` turns into
`(word, start, end)` by force-aligning the transcript's labels and then
moving each boundary to the frame the boundary head prefers. The port runs
the same steps on the host (`CohereWordAligner`, incl. `torchaudio`'s
`forced_align` with its tie rules and the boundary dynamic program).

The models: `cohere_encoder_v3.mlmodelc` (`_v2` before #1242) is the shipped
encoder with two more outputs, the block states the heads read (its
`hidden_states` are identical, so it is the encoder for decoding too), and `cohere_alignment_head.mlmodelc`
holds both heads in FP32 (the CTC logits run past FP16); the upstream
`alignment_tokenizer/tokenizer.json` ships as `alignment_tokenizer.json`. The
2.0 repos download all three by default. `Repo` variant `base` skips the head
and the tokenizer but keeps `cohere_encoder_v3.mlmodelc` and the default
decoder, since they are the decoding models too (#1272).
`loadModels` picks them up when present and otherwise loads `cohere_encoder`
without timings; `wordTimestamps: false` opts out, `alignmentComputeUnits:`
places the heads (default `.cpuAndGPU`). On an M5 Pro the heads and the host
alignment add about 20 ms to a 35 s Nano window (release CLI: 213 vs 211 ms
per call over 10 calls, within noise) and ~0.25 s to model loading; max RSS
stays ~425 MB with the INT8 Nano encoder on the ANE.

```swift
let models = try await CoherePipeline.loadModels(
    encoderDir: dir, decoderDir: dir, vocabDir: dir, model: .transcribe2Nano)
let result = try await CoherePipeline().transcribeLong(audio: samples, models: models, language: .german)
for word in result.wordTimings ?? [] {
    print(String(format: "[%6.2f - %6.2f] %@", word.startTime, word.endTime, word.word))
}
```

`wordTimings` holds one `WordTiming` per word of `text` that has CTC labels
(punctuation-only words have none), in text order, on the recording's clock;
for Japanese and Chinese one per decoder piece, as upstream times those
languages. `tokenTimings` carries the same entries as `TokenTiming` for
callers that consume Parakeet's (`token` is `▁` + the word, `tokenId` is -1
since a word spans several decoder tokens, `confidence` the mean CTC
posterior along the alignment path), so `buildWordTimings(from:)` gives
`wordTimings` back. Over several `transcribeLong` windows the per-window
timings are cut where the text is cut (at the longest common token run for
sliding windows, concatenated for pause chunks), so the list follows `text`
word for word. `alignmentError` says when a window held too few frames for
its text or the boundary placement fell back to the 80 ms CTC times.
Unlike upstream, the alignment penalizes every label but the blank in 80 ms
frames that stay below -80 dBFS: in digital silence the CTC head can score a
short word far above the blank, which moved that word and its neighbours into
the pause (seen with Nano). The penalty is dropped when the
words of the whole window do not fit into its remaining frames. It has no check
per turn: if a turn, or a part of one, has fewer audible frames than its text
needs while the window as a whole has enough, words of it can be timed in
another turn or stretched across the pause.
`cohere-transcribe --timestamps` prints one `[start - end] word` line per
word; `--no-word-timestamps` skips the heads.

Parity, Nano INT8 encoder on the ANE, Swift CLI, the 28 upstream test clips
with the reference transcripts, against `transformers` fp32: 926 of 953 word
times identical, 27 within 0.08 s. The FP16 encoder's states on the ANE (and
on Core ML's CPU path) drift on quiet frames, where the model's
massive-activation channels form, and the heads read those states raw: in
Python harness runs the fp16 Nano encoder moved 2.9% of the words by one
frame and, in 2 of 56 clip runs, one word by 1–4 s onto a long silence (the
CTC head saw spurious labels there). Upstream's own bf16 inference moves
1.4% of the words on the same clips. Core ML's GPU path keeps the block
states within ~1% of fp32 (the ANE and CPU paths within ~50% on those
frames), so `encoderComputeUnits: .cpuAndGPU` is the choice when word times
matter more than the ANE's memory footprint; its word times matched fp32 on
927 of 953 words, none further than 0.08 s.

## Compute units and memory

`loadModels` resolves compute units per model: `encoderComputeUnits` /
`decoderComputeUnits` win, then the shared `computeUnits`, then the
defaults `CoherePipeline.defaultEncoderComputeUnits` and
`defaultDecoderComputeUnits` (both `.cpuAndNeuralEngine`).
`LoadedModels.encoderComputeUnits` / `decoderComputeUnits` report what was
used.

**Keep the INT8 encoder off the GPU unless you can spare ~10 GB.** Under
`.all`, Core ML may route the encoder to the GPU, where the 1.8 GB of INT8
weights are materialised at full precision on the first call
([#1045](https://github.com/FluidInference/FluidAudio/issues/1045)). The
Neural Engine runs it as INT8 and the footprint stays under 100 MB. The
transcripts are identical; the GPU encoder is faster per window.

Measured with the debug `cohere-transcribe --repeat 3` build on an M5 Pro
(24 GB, macOS 27.0), INT8 encoder + FP16 v3 decoder, one 16.9 s English clip,
fresh process per row. Footprint is `phys_footprint` (Xcode's memory gauge);
max RSS is from `/usr/bin/time -l`. First-call times include the one-off
per-process ANE/GPU setup; warm times are runs 2–3.

| Encoder | Decoder | Footprint after load | Footprint after 3 calls | Max RSS | Encoder 1st call | Encoder warm | Decoder warm |
|---|---|---:|---:|---:|---:|---:|---:|
| `ane` (default) | `ane` (default) | 26 MB | 128 MB | 7.4 GB | 10.6 s | 1.15–1.23 s | 0.34 s |
| `ane` | `all` | 20 MB | 226 MB | 7.8 GB | 1.7 s | 1.29 s | 0.32–0.34 s |
| `all` | `all` (old default) | 24 MB | 1,066 MB | 11.6 GB | 78.9 s | 0.51 s | 0.30–0.34 s |
| `all` | `ane` | 30 MB | 1,038 MB | 12.9 GB | 76.3 s | 0.49 s | 0.37 s |
| `cpu-gpu` | `ane` | 23 MB | 1,048 MB | 12.1 GB | 77.5 s | 0.48–0.50 s | 0.37 s |

With `all` or `cpu-gpu` the encoder lands on the GPU: the first call takes
over a minute while the weights are materialised, and the process keeps
~10 GB more resident than the ANE path. On this 24 GB host most of it shows
up as max RSS with the footprint settling near 1 GB; the report in #1045
(M5 Pro, 48 GB, macOS 26.6, v2 decoder) saw the same ~10 GB in the footprint
itself, 12.4 GB after the first call. The decoder's placement moves the
footprint by ~100 MB and its time by a few percent, so it follows the
encoder onto the ANE by default.

The encoder always processes the padded 35 s window (`[1, 128, 3500]`), so a
7 s dictation pays the full window cost on every path; the ANE/GPU timing
gap above is per window, not per second of audio. Pass
`encoderComputeUnits: .all` (or `.cpuAndGPU`) for throughput-bound work on a
machine with memory to spare; leave the default on 8–16 GB Macs and on iOS.

Repeated calls on one `LoadedModels` hold a flat footprint. Until
[#1245](https://github.com/FluidInference/FluidAudio/issues/1245) each call
that fit in one 35 s window kept its decode steps' Core ML output wrappers
alive, about 0.5 MB of Neural Engine or GPU output per step. On 2.0 Nano q8 a
loop over 25 s clips grew by about 36 MB per call without word timestamps and
about 240 MB per call with them, until Core ML failed to allocate an E5 buffer.
The pipeline now reads every Core ML output inside the autorelease pool that
ran the prediction and wraps each window's encoder, decoder and alignment work
in a pool of its own. The "after 3 calls" column above was measured before
that fix and includes two calls' worth of growth.

## Benchmarks

### LibriSpeech test-clean (INT8 encoder + FP16 cache-external decoder)

Full split, all 2,620 utterances, single-chunk (longest utterance in
test-clean is ~35 s so nothing is skipped). Measured on Apple M2 (2022),
Tahoe 26.0 via `fluidaudiocli cohere-benchmark`.

| Subset | Samples | WER | CER | RTFx (per-file mean) | RTFx (total audio/compute) |
|---|---:|---:|---:|---:|---:|
| test-clean | 2,620 | **1.77%** | **0.60%** | 2.04× | 1.72× |

Totals: 5h 24m of audio, 3h 09m of compute, 3h 12m wall time (includes
one-time ~6 min ANE cold-start compile on file 1).

```bash
swift run -c release fluidaudiocli cohere-benchmark \
    --dataset librispeech --subset test-clean \
    --model-dir /path/to/q8 \
    --auto-download \
    --output cohere_testclean.json
```

### FLEURS (INT8 encoder + FP16 cache-external decoder)

Full FLEURS splits, one sample per file, single-chunk (no long-form stitching).
Measured on M4 Pro, 48 GB, Tahoe 26.0 via `fluidaudiocli cohere-benchmark`.

| FLEURS code | Language | Samples | WER | CER | RTFx |
|---|---|---:|---:|---:|---:|
| en_us | English | 647 | 5.63% | 3.19% | 2.49× |
| fr_fr | French | 676 | 6.22% | 3.11% | 2.21× |
| de_de | German | 862 | 5.84% | 2.83% | 1.98× |
| es_419 | Spanish (Latin America) | 908 | 4.53% | 2.40% | 1.34× |
| it_it | Italian | 865 | **4.03%** | 2.04% | **3.15×** |
| pt_br | Portuguese (Brazil) | 919 | 6.44% | 3.38% | 2.79× |
| nl_nl | Dutch | 364 | 8.07% | 4.14% | 2.04× |
| pl_pl | Polish | 758 | 7.49% | 3.23% | 1.98× |
| el_gr | Greek | 650 | 11.50% | 5.45% | 2.00× |
| ar_eg | Arabic (Egypt) | 428 | 18.46% | 6.71% | 2.06× |
| ja_jp | Japanese | 650 | 60.13%† | 6.25% | 2.23× |
| cmn_hans_cn | Chinese (Mandarin, Simplified) | 945 | 98.52%† | 12.01% | 1.85× |
| ko_kr | Korean | 382 | 16.39% | 6.67% | 1.84× |
| vi_vn | Vietnamese | 857 | 9.55% | 6.87% | 1.55× |

†Japanese and Mandarin are written without word boundaries, so WER on the raw
hypothesis is meaningless; **CER is the real accuracy metric** for those
languages. The 98.52% WER on Mandarin is tokenization artifact, not
transcription quality (CER is 12.01%).

```bash
# Single language
swift run -c release fluidaudiocli cohere-benchmark \
    --encoder-dir /path/to/q8 --decoder-dir /path/to/f16 --vocab-dir /path/to/f16 \
    --languages en_us --auto-download \
    --output cohere_en_us.json
```

### Comparison vs Cohere reference (Figure 4)

Cohere's [technical report](https://huggingface.co/blog/CohereLabs/cohere-transcribe-03-2026-release)
Figure 4 reports per-language error rates **averaged across FLEURS, Common
Voice 17.0, MLS, and Wenet** — not FLEURS-only. Numbers therefore aren't
directly comparable (the averaging of easier corpora like MLS/CV17 generally
pulls Cohere's reported numbers below pure FLEURS), but the shape matches:
WER for most languages, CER for zh/ja/ko.

| Language | Metric | FluidAudio (FLEURS only, INT8+FP16) | Cohere (FLEURS+CV+MLS+Wenet avg, FP16) | Δ |
|---|:---:|---:|---:|---:|
| de | WER | 5.84% | ~3.8% | +2.0 |
| fr | WER | 6.22% | ~4.5% | +1.7 |
| it | WER | 4.03% | ~3.7% | +0.3 |
| es | WER | 4.53% | ~2.8% | +1.7 |
| pt | WER | 6.44% | ~5.9% | +0.5 |
| el | WER | 11.50% | ~8.7% | +2.8 |
| nl | WER | 8.07% | ~5.8% | +2.3 |
| pl | WER | 7.49% | ~5.3% | +2.2 |
| ar | WER | 18.46% | ~16.5% | +2.0 |
| vi | WER | 9.55% | ~8.7% | +0.9 |
| zh | CER | 12.01% | ~10.6% | +1.4 |
| ja | CER | 6.25% | ~8.3% | -2.1 |
| ko | CER | 6.67% | ~3.8% | +2.9 |

Reference numbers read from Figure 4 (`HF_model_card_per-language-avg-plot.png`)
and are approximate (chart only). English is not shown in Figure 4 (Cohere
claims a 5.42% average on the HF Open ASR leaderboard; ours is 5.63% on FLEURS
en_us).

Two sources of the ~1-3% gap on most languages:

1. **Dataset mix**: ours is FLEURS-only, Cohere's is averaged over 4 corpora.
   FLEURS tends to be the hardest of the four, so a pure-FLEURS run is
   expected to land above the average.
2. **Quantization**: FluidAudio ships INT8 encoder + FP16 cache-external
   decoder; Cohere's reported numbers are full FP16 PyTorch inference.

### Cold-start vs warm inference (isolated, single process)

The headline RTFx numbers above assume the encoder/decoder are loaded **once**
and reused across many transcribes. Spawning a fresh process per WAV pays the
ANE compile cost on every call and looks dramatically slower.

Isolated single-process bench, M2 (2022) Tahoe 26.0, INT8 encoder + FP16
cache-external decoder, `cohere-transcribe` invoked once with five WAVs sharing
one model load:

| # | Duration | Encoder | Decoder | Total | RTFx | Notes |
|--:|---:|---:|---:|---:|---:|---|
| 0 |  3.32 s | 186.33 s | 1.46 s | 187.81 s | 0.02× | **cold ANE compile** |
| 1 |  6.87 s |   2.47 s | 0.90 s |   3.41 s | 2.02× | warm |
| 2 |  8.94 s |   3.31 s | 1.21 s |   4.57 s | 1.96× | warm |
| 3 | 37.15 s |   1.51 s | 2.54 s |   4.26 s | 8.73× | warm, full 35 s window |

Takeaways:

- **Cold compile is one-time per process**, not per call. `anecompilerservice`
  re-emits the encoder MIL graph for ANE the first time a fresh process loads
  the model. ~3 min on M2 Tahoe; longer on first-ever compiles for some
  language splits (the cmn_hans_cn FLEURS run logged a ~6 min cold-start).
  Wiping `~/Library/Caches/.../com.apple.e5rt.e5bundlecache/` does not avoid
  it; a clean process always pays it.
- **Warm encoder is shape-bound, not duration-bound.** Every call processes a
  fixed 3,500-frame mel (35 s @ 10 ms hop). Short audio does not finish the
  encoder faster — warm encoder cost stays in a 1.5–3.3 s band regardless of
  input length.
- **Audio > 35 s is auto-chunked** by `transcribeLong` with a 30 s hop and 5 s
  overlap (matches upstream `overlap_chunk_second: 5`); adjacent chunk token
  streams are stitched via token-level longest-common-substring merge. The
  raw `transcribe` call still uses the strict 35 s window with
  `padOrTruncate(... fixedFrames: 3_500)` at
  `Sources/FluidAudio/ASR/Cohere/CoherePipeline.swift:250`, so picking
  `transcribeLong` is the right default for unknown-length audio.
- **Process reuse is what unlocks the documented RTFx.** The LibriSpeech
  test-clean run above (5h 24m audio, RTFx 1.72× total) absorbs the cold
  compile across 2,620 utterances; per-call warm path is closer to RTFx
  2–9× depending on how much of the 35 s window is filled. Re-spawning per
  WAV would push effective RTFx well below 0.1×.

## Notes and Caveats

- **INT8 encoder quality parity**: encoder hidden states match FP16 within
  compute noise on LibriSpeech cross-checks. WER differences FP16 ↔ INT8-encoder
  are within ±0.5%, so the INT8 hybrid is the recommended default.
- **Cache-external decoder stays FP16**: INT8 decoder quantization regresses
  quality significantly in testing and is not shipped.
- **Long-form audio**: the encoder always sees a fixed 35 s window
  (`max_audio_clip_s: 35`). Use `CoherePipeline.transcribeLong` for audio of
  unknown / arbitrary length — it slides a 35 s window with 5 s overlap
  (matching upstream `overlap_chunk_second: 5`) and stitches adjacent chunks
  via token-level longest-common-substring merge. The raw `transcribe` API is
  the single-chunk path and silently truncates input > 35 s. The CLI commands
  (`cohere-transcribe`, `cohere-benchmark`, `tts-benchmark`) all use
  `transcribeLong` and no longer skip > 35 s files.
- **03-2026 needs the language**: no automatic language ID there. Pass
  `CohereAsrConfig.Language` on every call; the wrong language produces
  degenerate output. The 2.0 models detect it when `language` is `nil`
  (omitting the argument still means English); on long audio detection
  uses the sliding window, so name Japanese or Chinese to get pause chunks.
- **EOS token = 3** (not 151643). All bundled models use the correct value.

## Files

| Component | Description |
|---|---|
| `cohere_encoder.mlmodelc` | Encoder: 48-layer Conformer for 03-2026 and 2.0, 24 layers for 2.0 Nano (INT8 or FP16) |
| `cohere_encoder_v2.mlmodelc` | 2.0 repos: the same encoder with the `word_timestamp_states` / `word_boundary_states` outputs the heads read (same `hidden_states`) |
| `cohere_encoder_v3.mlmodelc` | 2.0 repos: `cohere_encoder_v2` re-exported with `x * x` squares and integer frame counts (#1242); the default download |
| `cohere_decoder_cache_external_v5.mlmodelc` | 2.0 repos: the v4 step with the cross-attention K/V as inputs (#1237); the default for 2.0 |
| `cohere_decoder_cache_external_v5_int8.mlmodelc` | 2.0 Nano `q8` only: v5 with per-channel INT8 weights, 72 MB (#1237); the default for Nano |
| `cohere_cross_kv.mlmodelc` | 2.0 repos: each decoder layer's cross-attention K/V for one window, for v5 (16 MB Nano, 32 MB 2.0) |
| `cohere_decoder_cache_external_v4.mlmodelc` | 2.0 repos: the v3 decoder re-exported with `x * x` squares (#1242); the fallback when v5 is missing, and faster than v5 on an A14 (#1265) |
| `cohere_alignment_head.mlmodelc` | 2.0 repos: word timestamp (CTC, 14,965 classes, 80 ms) and word boundary (10 ms) heads, FP32 (51 MB Nano, 81 MB 2.0) |
| `alignment_tokenizer.json` | 2.0 repos: the upstream alignment tokenizer (BPE over casefolded text, blank = `▁`) |
| `cohere_decoder_cache_external_v3.mlmodelc` | Static 256-slot cache-external decoder, all checkpoints (8 layers for 03-2026 and 2.0, 4 for 2.0 Nano; the runtime reads the layout) |
| `cohere_decoder_cache_external.mlmodelc` | 03-2026 v1 decoder, dynamic cache (8 layers) |
| `vocab.json` | id → piece map (16,384 entries) |
| `tokenizer.model` | SentencePiece tokenizer |
