# Kokoro ANE

## ANE version 3

Available in **FluidAudio v0.17.6**. Opt in with `version: .v3`. Existing callers continue to use `.legacy`.
ANE-v3 requires macOS 15 or iOS 18 and uses a hybrid pipeline: static
Albert and masked decoder graphs on CPU/ANE, native Accelerate source/STFT
processing, and a generator in two forms: a CPU/GPU graph on the Metal route,
an all-ANE folded graph on the Metal-free route (see
[Folded ANE generator](#folded-ane-generator-metal-free-route)).
Core ML chooses hardware within each requested compute-unit policy; this
is not an ANE-only runtime. V3 accepts the default compute policy,
`.aneTailGpu` or `.aneTailCpu`, and follows the same OS-dependent default as
the legacy chain: GPU on OS 26 and earlier, Metal-free on OS 27+ (#1103).
Spanish and French run on the English v3 assets with their own voices and text
frontends, as they share the English bundle in the legacy chain.

### Compute routing and measured latency

| Stage | `.aneTailGpu` (default on OS 26 and earlier) | `.aneTailCpu` (default on OS 27+) |
| --- | --- | --- |
| Albert, Prosody | `.cpuAndNeuralEngine` | `.cpuAndNeuralEngine` |
| PostAlbert | `.cpuOnly` | `.cpuOnly` |
| Alignment | native Swift copy | native Swift copy |
| Masked decoder, native source/STFT | ANE / Accelerate, up to the largest decoder bucket (240 frames with the pinned pairs) | ANE / Accelerate, up to the largest bucket with the folded generator; not downloaded or loaded without it (`foldedGenerator: false`, Japanese, Mandarin) |
| Fast generator (`KokoroSourceGenerator`) | `.cpuAndGPU`, up to the largest bucket | not downloaded or loaded |
| Folded generator (`KokoroGeneratorFold_<bucket>`) + host iSTFT | not downloaded or loaded | `.cpuAndNeuralEngine` + Accelerate, up to the largest bucket (English assets: English, Spanish, French) |
| Vocoder (`KokoroVocoder`, fp16; `KokoroVocoder_v2`, fp32, from 640 frames by default on this route; see [Vocoder precision](#vocoder-precision)) | `.cpuAndNeuralEngine`, above the buckets | `.cpuAndNeuralEngine`, above the buckets (every length without the folded generator) |
| Noise, Tail | `.cpuAndGPU`, above the buckets | `.cpuOnly`, above the buckets (every length without the folded generator) |

The decoder buckets and their fold packages are loaded on first use, not by
`initialize()`; see [Decoder buckets, loaded on first use](#decoder-buckets-loaded-on-first-use).

The fast generator is a dynamic-shape fp32 graph that only pays off on the
GPU. On a macOS 27.0.1 Mac16,5, v3 aborted inside MPSGraph on its first
synthesis while the legacy `.aneTailCpu` chain ran (#1103), so OS 27 keeps v3
off Metal. Without Metal the fast generator would run on CPU at about 4× the
cost of the base chain, so `.aneTailCpu` used the Vocoder/Noise/Tail chain at
every length; with the folded generator packages it runs the masked decoder
and an all-ANE generator up to 200 frames instead (below). Warm model time on
M5 Pro / macOS 27.0, English, `af_heart`, base chain on `.aneTailCpu`:

| Audio | `.aneTailGpu` | `.aneTailCpu` | Fast generator forced to CPU |
| --- | --- | --- | --- |
| 1.35 s | 19.8 ms | 46.0 ms | 174.7 ms |
| 3.35 s | 38.8 ms | 97.9 ms | 425.3 ms |
| 13.05 s (base chain on both) | 691.6 ms | 537.6 ms | n/a |

Twenty Harvard sentences round-trip through Parakeet at 0% WER on both
routes. Both routes speak at the legacy chain's level, which matches the
PyTorch reference: the fast generator used to be 1.5x louder (+3.5 dB, #1182). Pass `computeUnits: .aneTailGpu`
to keep the GPU route on OS 27.

### Folded ANE generator (Metal-free route) (beta)

`KokoroGeneratorFold_<bucket>`, one per decoder bucket (`KokoroAneV3Assets.bucketPairs`:
100, 120, 140, 160, 180, 200 and 240 frames), is the iSTFTNet generator (the
stage after `KokoroDecoderPre_<bucket>`) with its time axis folded into rows of
at most 240 x_pre frames (one row of 200 or 240 for the 100 and 120 buckets, two
rows of 140-240 for the rest), so no tensor axis exceeds the Neural Engine's
16,384 limit and every op runs there (1641 / 1642 ops, none on the CPU or GPU).
The 120/160/200 pairs were published first
(`7b391e2d`); the 100/140/180/240 pairs, exported with the same recipe, are
pinned since `8707eee7`, so `ensure` fetches all seven on this route. The buckets
step every 20 frames (0.5 s) from 100 to 200 and end at 240 (6 s), and the fold
package runs in
0.26 ms per bucket frame with no fixed cost (M5 Pro, warm, medians): 25.9 ms for
100, 30.4 for 120, 36.9 for 140, 42.4 for 160, 46.8 for 180, 52.9 for 200, 61.9
for 240; the masked decoder adds 1.2-2.8 ms. A request takes the smallest bucket
that holds its frames. Rows ride
the batch axis with a 10-frame halo of real
neighbour data on each side, and two masks give the AdaIN layers the exact
whole-utterance statistics and the unfolded run's zero padding. The graph stops
at the `conv_post` logits; `KokoroAneV3FoldedGenerator` folds the inputs
(`x_pre` rows, `har` rows, the space-to-depth `har_s2d` copy the stride-6 noise
conv reads, the `sm`/`zm` masks), unfolds the logits and runs the exp / sin /
inverse-STFT tail (n_fft 20, hop 5, periodic Hann, normalised like
`KokoroTail_v2`, so no `generatorColaGain`) in Accelerate. Export, geometry and
parity checks: model-lab `models/kokoro-ane-fold`.

On a Metal-free routing (`tail` not `.cpuAndGPU`), requests up to 200 frames run
Decoder + native source + folded generator and report `usedFastVocoder == true`;
`timings.generator` holds the input folding, the ANE call and the host tail. The
GPU route is unchanged. The packages are pinned in the English v3 manifest
(release
[`8707eee7`](https://huggingface.co/FluidInference/kokoro-82m-coreml/tree/8707eee7982d47e7d8010b20af482dff78ef3ca4/ANE-v3/fold),
`fold/KokoroGeneratorFold_{100,120,140,160,180,200,240}.mlpackage`, 314 MB)
together with `decoder/KokoroDecoderPre_{100,140,160,180,240}` (beside the
120 and 200 of every language) and `fast/KokoroAlbert_128`: on this route
`KokoroAneV3Assets.ensure` fetches and hash-checks them with the decoder buckets
and `native-source.json` into `<v3 root>/fold/`, and the pipeline compiles each
source package on first load and keeps the `.mlmodelc` beside it, as for every
other stage. The pipeline pairs every `KokoroDecoderPre_<bucket>` in `decoder/`
with the fold package of the same bucket and serves a request from the smallest
pair that holds its frames, so 121-160 frames run the 160 pair (model-lab
`models/kokoro-ane-fold/decoder`: the published 120/200 recipe at 160 frames,
258 / 258 ops on the Neural Engine, 44 dB against the fp32 features like the
published packages). The GPU route never downloads `fold/`. Mandarin never uses
the packages (they hold the Kokoro-82M v1.0 generator; Mandarin runs v1.1-zh),
and Japanese runs the base chain on this route because its manifest
(`ANE-v3/ja`) pins none; Spanish and French share the English assets and get
them. `FLUIDAUDIO_KOKORO_FOLD_DIR=<dir>` is a debugging escape hatch that loads
the packages from another directory, without a hash check (the pinned ones are
still fetched). Opt out per store or process-wide:

```swift
let base = KokoroAneManager(version: .v3, foldedGenerator: false)   // base chain on the Metal-free route
```

```bash
FLUIDAUDIO_KOKORO_FOLDED_GENERATOR=0 swift run -c release fluidaudiocli tts ... --kokoro-version v3
```

Parity: on six captured sentences the packages score 45.0-45.5 dB SNR against
fp32 PyTorch on the M5 Pro ANE (level within 0.01 dB), and the Swift tail
reproduces the reference tail at 125 dB. Against the base chain on the same
route the folded output correlates at 0.995-0.996 with the level within
0.07 dB and the same sample count; Parakeet transcribes both verbatim. Warm
model time (release build, median of 5, `.aneTailCpu`, `af_heart`, M5 Pro /
macOS 27.0):

| Text | Frames | Base chain | Folded generator |
| --- | --- | --- | --- |
| "Your next meeting is the design review at four." | 133 (3.33 s) | 98.9 ms (Noise 35.3, Vocoder 53.9, Tail 1.7) | 66.2 ms (decoder 2.6, source 2.2, fold inputs 0.6, generator 53.3, tail 0.4) |
| "The river was quiet that morning, and nobody spoke until the boats came in." | 190 (4.75 s) | 165.2 ms (Noise 51.3, Vocoder 74.2, Tail 2.3) | 96.4 ms (decoder 2.6, source 3.2, fold inputs 0.6, generator 52.7, tail 0.6) |

The 160 bucket (`KokoroGeneratorFold_160` with `KokoroDecoderPre_160`) takes the
121-160-frame requests, the first row above included, off the 200 package.
Optimized build, `.aneTailCpu`, `af_heart`, M5 Pro / macOS 27.0, before and after
interleaved, five processes per side, each the median of 5 warm passes; stage
time is the sum of the timed stages, wall time the whole `synthesizeDetailed`
call:

| Text | Frames | Buckets 120/200 | Buckets 120/160/200 |
| --- | --- | --- | --- |
| "Your next meeting is the design review at four." | 133 (3.33 s) | 65.4 ms stage, 69.7 wall (decoder 2.6, source 2.2, generator 54.0) | 54.2 ms stage, 58.6 wall (decoder 2.2, source 2.2, generator 43.1) |
| "The ferry leaves the harbor every hour until the light fades." | 153 (3.83 s) | 66.1 ms stage, 71.1 wall (generator 53.8) | 55.4 ms stage, 60.4 wall (generator 43.4) |
| "The river was quiet that morning, and nobody spoke until the boats came in." | 190 (4.75 s) | 68.9 ms stage, 76.2 wall (generator 54.1; a static Albert bucket served its 80 tokens in this session) | 69.0 ms stage, 75.8 wall (generator 54.3): the 200 package, unchanged |

Warm package time alone (FoldBench, median of 20): 30.5 ms for 120, 42.0 ms for
160, 52.6 ms for 200. Against the same request rendered through the 200 bucket
the 160 route correlates at 0.99997 with the level within 0.005 dB (the gated
test below); in Python the chain scores 43-44 dB on three 134-158-frame
captures (model-lab `reports/check-report-160.json`).

Both rows of the second sentence include 29 ms of dynamic Albert (above the
64-token bucket); with a `KokoroAlbert_128` bundle in `fast/` that stage is
1.9 ms and the folded row is 69.0 ms (96.1 ms before, interleaved medians of
5, same predicted durations). The 120 package runs in 31 ms and the 200 package in 53 ms;
133 frames already need the 200 package. CLI peak footprint for one synthesis
(`/usr/bin/time -l`) fell from 309 / 474 MB to 258 / 426 MB on the two
sentences. The first load compiles the two packages for the ANE (about 10 s,
once). The placement gate's `MLComputePlan` compiles each package again, apart
from the model, so its verdict is remembered in `<fold directory>/placement-cache.json`,
keyed by package name, bundle size, OS build (`operatingSystemVersionString`)
and hardware model (`hw.model`); a later launch on the same key skips the plan
and one on a changed key (an OS update, a replaced package, another device)
re-checks it. M5 Pro / macOS 27.0, `.aneTailCpu`, `loadIfNeeded()` in a fresh
process: 18.2 s on a new executable's first launch (the ANE compile of both
packages and their two compute plans), 0.19 s on the next launch with the
remembered verdict; with the file removed the same executable re-plans in
0.39 s from the OS's per-executable plan cache, which a rebuilt app loses.
**Beta.** The folded generator has been tested only on an M5 Pro running
macOS 27.0. The packages use the native `sin` Snake; ANE generations without
native `sin` (M1, M2, A14) are untested and may need the `poly` export. The
placement gate keeps the base chain on a chip that does not place the package
on the Neural Engine, and `foldedGenerator: false` opts out entirely.

The unit tests (`KokoroAneV3FoldedGeneratorTests`) cover the geometry (120, 160
and 200), the bucket discovery and choice (121-160 frames go to 160), masks,
space-to-depth, fold/unfold and tail; set `KOKORO_FOLD_FEEDS_DIR` to the
model-lab `build/feeds` directory to compare them with the Python export and,
with the packages present, run them on the ANE against the fp32 reference.
`FLUIDAUDIO_RUN_KOKORO_V3=1` adds the folded-route-versus-base-chain check and,
with the 160 bundles present, the 160-versus-200-bucket rendering check
(`Decoder_160` served the pass, correlation above 0.99, level within 0.25 dB).

#### Decoder buckets, loaded on first use

`initialize()` lists the buckets with a masked decoder (and, on the Metal-free
route, a fold package) in the cache but loads none of them. The first pass whose
frames land in a bucket loads that bucket's decoder and fold package, runs the
package through the placement gate (its remembered verdict, or a compute plan on
a new OS build, device or bundle) and installs them for the pipeline's life; the
wait is charged to that pass as `BucketLoad` (in `timings.decoder`). The load
runs outside the decode stage, so a loading bucket holds up no other pass, and
concurrent passes for the same bucket share one load (`KokoroAneLazyTable`:
one load per bucket, loads one at a time in request order). A bucket whose load
throws (a corrupt bundle with its source deleted, say) is skipped for good and
the pass takes the next bucket that holds its frames, or the base chain, with
the other buckets untouched; a package the gate refuses turns the folded
generator off for every bucket, as before, since that verdict is about the
Neural Engine rather than one package. `initialize(prewarm: .stages)` loads and
warms every bucket on disk, for apps that want no first-use latency: about 35 ms
per bucket from the compiled cache, about 5 s per bucket on a machine's first
launch, when the Neural Engine compiles each pair (so ~37 s for seven pairs,
once). M5 Pro / macOS 27.0, `.aneTailCpu`, seven pairs in the cache, compiled
bundles and placement verdicts cached, fresh process each, five interleaved
rounds, medians:

| | Eager (before) | On first use (after) |
| --- | --- | --- |
| `initialize()` (text frontend included) | 453 ms | 134 ms |
| `initialize(prewarm: .stages)` | 860 ms | 882 ms (the seven loads moved into the warm-up) |
| First request per bucket (99 / 113 / 133 / 152 / 168 / 190 / 226 frames) | 60 / 46 / 54 / 63 / 68 / 79 / 93 ms | 108 / 93 / 102 / 111 / 114 / 124 / 141 ms (`BucketLoad` 49-52 ms: decoder and fold package from the compiled cache, verdict remembered) |
| Same request, warm | 38 / 43 / 51 / 60 / 64 / 74 / 89 ms | 38 / 43 / 52 / 60 / 64 / 74 / 88 ms |

With `.stages` the first request in every bucket is the warm number on both.
The 443-frame storm sentence (base chain either way) is unchanged: 962 vs 973 ms
first request, 420 vs 428 warm. In the eager build each pair on disk added about
45 ms to every launch (and 5 s to a machine's first launch), whether or not a
request ever landed in it. The gated tests are `FLUIDAUDIO_RUN_KOKORO_V3=1 swift test --filter KokoroAneV3LazyBucketTests`
(no bucket loaded by `initialize()`, one per first use, shared by racing
requests, all of them by `prewarm`, the 240 bucket on a 226-frame sentence
against the base chain) and `KokoroAneLazyTableTests` for the table itself.

Hybrid does not mean `.all`, and CPU+ANE still allows CPU fallback. Selected
M5 Pro / macOS 27.0 runs on the `.aneTailGpu` route measured 49.45 / 35.85 / 53.97 ms median for the English /
Japanese / Mandarin demo inputs, excluding G2P and loading. CPU+ANE throughout
was 10–13× slower; `.all` and CPU+GPU throughout aborted in the GPU RNN path.
Those overrides were tested in a local harness, not exposed by the v3 public API.
See [protocol and live-demo timing boundaries](Benchmarks.md#kokoro-ane-v3-selected-m5-pro-measurements)
and [placement versus actual ANE activity](../ANE_Profiler.md#kokoro-ane-v3).

### Usage and assets

```swift
import FluidAudio

let english = KokoroAneManager(version: .v3)
try await english.initialize(preloadVoices: ["af_bella"])
let enWav = try await english.synthesize(text: "Hello world.", voice: "af_bella")

let mandarin = KokoroAneManager(variant: .mandarin, version: .v3)
let zhWav = try await mandarin.synthesize(text: "你好世界。", voice: "zm_010")

// Native Japanese text frontend; dictionary assets download on first use.
let japanese = KokoroAneManager(variant: .japanese, version: .v3)
let jaWav = try await japanese.synthesize(text: "こんにちは、世界。", voice: "jm_kumo")
```

The SDK downloads the following immutable release from
[`FluidInference/kokoro-82m-coreml`](https://huggingface.co/FluidInference/kokoro-82m-coreml/tree/8707eee7982d47e7d8010b20af482dff78ef3ca4/ANE-v3)
(`8707eee7`, which adds the 100/140/180/240 `decoder/` and `fold/` pairs to the
`7b391e2d` English manifest, itself `6c0750dd` plus `fast/KokoroAlbert_128`,
`decoder/KokoroDecoderPre_160` and the 120/160/200 `fold/` packages; the
Japanese and Mandarin manifests are unchanged since `6c0750dd`):

| Language | HF directory | Default voice | Additional examples |
|----------|--------------|---------------|---------------------|
| English | `ANE-v3` | `af_heart` | `af_bella`, `am_adam`, `am_michael` |
| Japanese | `ANE-v3/ja` | `jf_alpha` | `jf_gongitsune`, `jf_nezumi`, `jm_kumo` |
| Mandarin | `ANE-v3/zh` | `zf_001` | `zf_002`, `zm_009`, `zm_010` |
| Spanish | `ANE-v3` (English assets) | `ef_dora` | `em_alex`, `em_santa` |
| French | `ANE-v3` (English assets) | `ff_siwis` | |

V3 checks the pinned manifest and model-file hashes, fetches its pinned
seven-stage dependencies, and compiles source `.mlpackage` files on the
target device. The first load includes downloads and compilation. Later
loads use the locally compiled `.mlmodelc` bundles only: once a stage is
compiled, its source `.mlpackage` is neither re-hashed nor re-downloaded, so
an app may delete the `.mlpackage` sources after the first load to roughly
halve the on-disk footprint (#1043). A compiled bundle that later fails to
load is discarded: the source is recompiled on the spot, or, if it was
deleted, fetched and compiled again on the next load. Its cache
is separate from legacy assets:
`<Models>/kokoro-82m-coreml/ANE-v3/<release revision>/<en|ja|zh>/`, with
Spanish and French in `en/`. Passing `directory:` overrides the `<Models>` root.
Under the language folder, `fast/` holds the Albert buckets, the SourceGenerator
and `native-source.json`, `decoder/` the masked decoder buckets, `fold/` the
folded generator packages (English assets only) and `base/` the pinned base
stages; what a route downloads (English, source packages, before compilation):

| Route | Manifest files | Base stages (+ fp32 Vocoder) | Total |
| --- | --- | --- | --- |
| `.aneTailCpu` with the folded generator (OS 27 default) | Albert buckets, seven decoders, seven `fold/` packages: 567 MB | 82 MB + 49 MB | ~700 MB |
| `.aneTailGpu` | Albert buckets, seven decoders, SourceGenerator: 293 MB | 82 MB + 49 MB | ~425 MB |
| `.aneTailCpu`, `foldedGenerator: false` | Albert buckets: 17 MB | 82 MB + 49 MB | ~149 MB |

Each decoder bucket is 33.7 MB and each fold package 44.8 MB, so the four pairs
`8707eee7` added cost the folded route 4 × 78.6 MB over the `7b391e2d` 253 MB and
the GPU route 4 × 33.7 MB over its 158 MB.
The fp32 Vocoder is fetched whenever the default precision policy may run it
(see [Vocoder precision](#vocoder-precision)). A cache from an earlier release
(`7b391e2d`, or `6c0750dd` before it) is adopted, not re-downloaded: the first
load renames `ANE-v3/7b391e2d…/` (or `ANE-v3/6c0750dd…/`, straight to the
current revision) to `ANE-v3/8707eee7…/` (every language at once, when the
new folder does not exist yet), re-fetches the 28 KB manifest and verifies the
files it keeps against the new hashes; only the added packages are fetched, and
a pair that is already compiled in the cache (`.mlmodelc`, source deleted) is
kept as it is (`KokoroAneV3Assets.adoptEarlierRelease`). That first load after
the rename takes about 25 s on an M5 Pro (Core ML re-specializes the moved
compiled bundles for the device once; its on-device cache is keyed by path);
later loads take about 0.3 s again.
Voice packs download on demand; English, Spanish and French JSON voice rows are
converted to the runtime's binary layout. The text-frontend assets (English BART G2P + Misaki lexicon cache,
French CharsiuG2P + lexicon, Spanish lexicon) follow the same root, under
`<Models>/kokoro/`, so an app that passes `directory:` keeps every
Kokoro file under it (#1023).

The SDK adopts `KokoroProsody_v2` (fp32 prosody) and `KokoroTail_v2`
(COLA-corrected output level) from the pinned base revision instead of reverting
those fixes when enabling v3. Those two stages, and Mandarin `KokoroNoise_v2`,
use published compiled bundles because complete source packages are unavailable.
The fp32 `KokoroVocoder_v2` (#1135), which the default
[Vocoder precision](#vocoder-precision) runs for passes of 640 acoustic frames
or more on every routing but the all-GPU one, was published after the base
revision was pinned, so its compiled bundle is fetched from its own immutable
revision
([`89102029`](https://huggingface.co/FluidInference/kokoro-82m-coreml/tree/89102029b6d998c48a76a613805905a9704f1055),
`ANE/` for English, Japanese, Spanish and French, `ANE-zh/` for Mandarin) into
the same `base/` folder, alongside the fp16 `KokoroVocoder`, at load; it is
loaded into memory by the first pass that needs it.
All downloaded model files are verified against the pinned tree's content hashes.

Albert uses 32/64/128-token buckets, including boundary tokens, then the dynamic
Albert model for longer requests. That model is loaded on the first request
that needs one, not by `initialize()` (see [Startup and prewarm](#startup-and-prewarm)).
The pipeline discovers any `fast/KokoroAlbert_<N>` bundle beside the pinned
three; `KokoroAlbert_128` (model-lab `models/kokoro-ane-fold/albert`, the
published materialize recipe at 128 tokens, byte-identical weights; pinned
since `7b391e2d`) keeps 65–128-token sentences on the ANE: 1.9 ms where the
dynamic Albert takes 29 ms for an 80-token sentence, with the same predicted
durations.
Decoder buckets cover 100/120/140/160/180/200/240 acoustic
frames with the pinned English assets (120/200 for Japanese and Mandarin; see
[Folded ANE generator](#folded-ane-generator-metal-free-route));
each is loaded by the first request that lands in it. Above the largest bucket
(five or six seconds of generated audio), synthesis uses
the original vocoder and tail; on a Metal-free routing (the OS 27 default)
every request does without the folded generator (`foldedGenerator: false`,
Japanese, Mandarin). The overall input limit remains 510 phonemes;
V3 also rejects requests exceeding 2,000 predicted acoustic frames.
The text API keeps most passes inside those buckets by packing whole sentences
by their predicted frames (next section); a single sentence longer than the pack
cap runs whole, through the 128-token bucket when it fits, else the dynamic
Albert, and, past the largest bucket, the original vocoder. Phoneme input is
rendered as given.

```swift
let result = try await english.synthesizeDetailed(text: "Hello world.")
print(result.usedFastVocoder) // True only when every chunk used the fast vocoder (on `.aneTailCpu` only with the folded generator).
print(result.timings.nativeSource, result.timings.decoder, result.timings.generator)
print(result.timings.totalMs) // Sum of timed stages, excluding downloads and text processing.
```

The CLI exposes the same selection:

```bash
swift run -c release fluidaudiocli tts "Hello world." \
  --backend kokoro-ane --kokoro-version v3 --voice af_bella --output en.wav
swift run -c release fluidaudiocli tts "你好世界。" \
  --backend kokoro-ane --kokoro-version v3 --variant zh --output zh.wav
swift run -c release fluidaudiocli tts "こんにちは、世界。" \
  --backend kokoro-ane --kokoro-version v3 --variant ja --output ja.wav
```

V3 takes any `KokoroAneComputeUnits` except Prosody on the GPU (`.cpuAndGPU` or
`.all`), which it rejects because that RNN aborts the process in MPSGraph (see
[Benchmarks](Benchmarks.md)). Its base stages follow the routing per stage; the
static Albert and decoder buckets always run on the ANE, the fast vocoder runs
only when `tail` is `.cpuAndGPU`, and the folded generator only when it is not.
That lets an app move a single stage off a failing compute path:

```swift
var units = KokoroAneComputeUnits.default
units.prosody = .cpuOnly
let manager = KokoroAneManager(computeUnits: units, version: .v3)
```

PostAlbert is `.cpuOnly` in every shipped routing. Under `.cpuAndNeuralEngine` its
second and later calls at 48 tokens, the graph's default shape, fail (#1155, #1200).

V3 does not run the `KokoroAlignment` graph, so it ignores `alignment`. The graph only
repeats each token's `d` and `t_en` columns over its predicted frames, and
`KokoroAneV3Alignment` copies them instead, bit for bit. Under `.cpuAndNeuralEngine`
the graph trapped in BNNS (`EXC_BREAKPOINT` in `BNNSGraphContextExecute_v2`) whenever
a chunk had exactly 48 tokens, the graph's default shape: about one English sentence
in twenty (#1172, M5 on macOS 26.7.2 and 27.2.1).

### Sentence chunking and streaming

On v3 the text API renders whole sentences per pass. After normalization and
G2P, `KokoroAneSentenceChunker` cuts the phoneme string after sentence
punctuation (`.` `!` `?`, with closing marks such as `”` attached) and packs
consecutive sentences while their predicted frames fit the largest decoder
bucket on the device. The frames are only known after PostAlbert, so the cap is
a bound from the phoneme count: `25 + 2.5 * phonemes / speed` frames, fitted
on 71 real sentences through PostAlbert (7-175 phonemes; the fit is 20.5 + 2.31
per phoneme, residual std 7 frames, max +19; the bound covers 70 of the 71, the
exception a one-word sentence). That is 86 phonemes for the 240-frame bucket at
speed 1, 70 for the pinned 200-frame bucket, 60 for 240 at speed 0.7, never
above the 128-token Albert bucket less BOS/EOS; the Japanese and Mandarin
frontends, which the fit does not cover, and a route without decoder buckets
keep the earlier 62-phoneme cap. A chunk whose real frames overshoot the bucket
set takes the base chain (correct, slower); one below its estimate takes the
smallest bucket that holds it. `setChunkPolicy` picks how sentences share a
pass (`KokoroAneChunkPolicy`): `.sentencePerChunk`, `.packed`, or the default
`.firstSentenceThenPacked`, which renders the first sentence alone so the first
audio arrives as early as one sentence per pass delivers it, then packs the
rest. Measured on the M5 Pro (`.aneTailCpu`, folded generator with the seven
buckets, optimized build, five processes per policy interleaved, medians of 7
warm passes):

| Text | One sentence per chunk | First sentence, then packed (default) | Packed |
| --- | --- | --- | --- |
| Eight Harvard sentences (20 s): total, first chunk | 310 ms, 75 ms (8 passes of 89-113 frames) | 310 ms, 74 ms (5 passes: 113, then 197-207 frames) | 314 ms, 112 ms (4 passes of 197-216 frames) |
| Twenty Austen sentences (71 s; four of them 262-335 frames take the base chain under every policy, the first one included) | 1676 ms, 340 ms (20 passes) | 1624 ms, 344 ms (16 passes) | 1628 ms, 344 ms (16 passes) |

Packing saves little total time on this route because the fold package costs
0.26 ms per bucket frame with no fixed cost and the two-stage pipeline already
hides the next chunk's front stages behind the current chunk's generator: two
100-frame sentences cost about the same in one 200-frame pass as in two 100-frame
passes. It does save the passes of very short sentences (the four 41-79-frame
Austen lines, "What is his name? Bingley. Is he married or single? Oh, single,
my dear, to be sure!", become one 215-frame pass: 1676 → 1624 ms over the
passage) and it hands the pauses between the packed sentences back to the model,
and it costs time to first audio whenever the first sentences are short (the
paragraph's 74 → 112 ms). The default takes the packing where it is free and
keeps the first chunk a single sentence; the eight-sentence paragraph used to
be the 62-phoneme packing's one-sentence-per-pass case and keeps its 74 ms first
chunk. Parakeet transcribes the three policies' output of both texts to the
same words (the paragraph at 1.56%, "parked" heard as "park", the passage at
4.24%, all ten errors "Mister"/"Missus" heard as "Mr."/"Mrs."), the same as the
eager build's. The pauses at chunk seams are 435-485 ms (the PyTorch single pass
of the paragraph: 385-510 ms, mean 433); the pauses between sentences packed into
one chunk are the model's own, 435-445 ms on the paragraph under the default and
once 145 ms under `.packed` ("planks. Glue", which Parakeet then hears as a
comma). The seams carry no click: the largest sample-to-sample step within 5 ms
of a seam is 0.0009-0.0010 (file median 0.0022) under the default and one sentence
per chunk, 0.019 under `.packed`, where a seam falls on speech-level change
(random 10 ms windows of the file: median 0.016-0.024).

A sentence longer than the cap is never cut at a clause or a word,
which would reset its prosody and insert a pause mid-sentence: it is emitted
whole, as its own pass, up to the 510-phoneme chain cap (only past that does
`PhonemeChunker` cut it, at whitespace or punctuation). Such a pass runs the
`KokoroAlbert_128` bucket when the sentence fits it,
else the flexible base Albert, loaded on demand (see [Startup and prewarm](#startup-and-prewarm)),
and, above the largest decoder bucket, the base vocoder chain. (With the pinned
200-frame bucket alone, two sentences packed to 94 phonemes made 251 frames and
fell to the base chain, 178 ms against 109 ms for two folded passes, which is
why the cap used to be 62 phonemes; the frame bound now checks exactly that.)
Every chunk cut after a mark
ends with that mark, so Kokoro predicts its pause inside the chunk;
`setPunctuationPauses` and the Mandarin `、`/`，` sources apply per chunk. The
legacy runtime keeps its 510-phoneme pieces.

A chunk of 62 phonemes or fewer runs Albert on the static buckets and, on the
GPU route or the folded Metal-free route, fits a decoder bucket, so a
paragraph of ordinary sentences takes the fast vocoder that one pass over it
could not. Chunks are joined by concatenation. Each pass ends in the silence Kokoro
predicts for its final mark and starts from silence, and the seams measured no
step (max |x[n]-x[n-1]| within 5 ms of a join ≤ 0.001, against a file median of
0.021 per 10 ms window), so there is no crossfade. Each pass also opens with
Kokoro's utterance-initial silence, 12–13 frames below -60 dBFS, which a
single pass does not have between sentences: with it the inter-sentence pause
was 790 ms against the single pass's 360–485 ms, so every chunk after the
first drops those frames off its BOS duration (`droppingLeadingSilence`), and
the pause is 455–495 ms. The CPU-route iSTFT sometimes writes a faint burst
(-48 dBFS) into the first hop, so a first frame below -40 dBFS is dropped
along with a silent second frame; a first frame at or above that level is
speech and is always kept. Short utterances are spoken a little faster than a
long one, so the eight sentences come out 3.7% shorter than the single pass
(20.2 s against 21.0 s); two sentences come out the same length.

`synthesizeStreaming` (the same name as PocketTTS's streaming API) delivers
each chunk as it is synthesized, so playback can start after the first
sentence:

```swift
let manager = KokoroAneManager(version: .v3)
try await manager.initialize()
for try await chunk in manager.synthesizeStreaming(text: paragraph) {
    player.enqueue(chunk.samples)  // 24 kHz mono Float32; chunk.phonemes is this chunk's string
}
```

Concatenating the elements (samples, ids, durations in order) gives
`synthesizeDetailed`'s result. Leaving the loop or cancelling the task stops
synthesis before the next chunk. The chunks run two at a time: while chunk k
decodes (the masked decoder, the native source and the generator), chunk k+1
encodes (Albert, PostAlbert, alignment, Prosody) as a child task of the same
request, each stage one pass at a time, so the next chunk's front stages run
while the Neural Engine holds the generator, and within a chunk the native
source is built beside the decoder predict; results stay in order, each chunk
is delivered as soon as its decode finishes, cancellation stops both stages at
their next boundary, and a failed encode of chunk k+1 is reported after chunk
k has been delivered. The output is the sequential build's, sample for sample
(the eight-sentence paragraph and a short sentence were bit-identical on both
routes; `KokoroAneV3PipeliningTests` checks the pipelined paragraph against one
pass at a time). Measured on the M5 Pro, macOS 27.0, optimized build, five
processes of each build interleaved, seven timed passes each, median of the
per-process medians: the eight sentences 360 → 308 ms on `.aneTailCpu` with
the folded generator and 289 → 237 ms on `.aneTailGpu`, two sentences 89 → 81
and 73 → 65 ms, the first chunk unchanged (75 and 66 ms), and a single short
sentence 59 → 56 and 41 → 39 ms from the native source running beside the
decoder. Eight Harvard sentences (21 s of audio), M5
Pro, macOS 27.0, warm, text frontend included, median of five:

| Route | One 838-frame pass (before) | Eight chunks, total | First chunk | Peak footprint (before → after) |
| --- | --- | --- | --- | --- |
| `.aneTailCpu` | 877 ms | 699–720 ms | 118–120 ms | 1102 → 359 MB in the test process; 910 → 310 MB for the release CLI |
| `.aneTailCpu` + folded generator | 877 ms | 356 ms (every chunk on the folded ANE generator) | 74 ms | |
| `.aneTailGpu` | 1189 ms (base chain) | 294–321 ms (fast vocoder) | 68–76 ms | 2396 → 526 MB in the test process |

Two sentences (4.7 s): 174 → 161 ms on `.aneTailCpu` (89 ms with the folded
generator), 85 → 69 ms on `.aneTailGpu`, first chunk 80 and 37 ms. Parakeet
transcribes the chunked paragraph at 1.56% WER (one word) against 3.12% for
the single pass on both routes; the two-sentence text is 0% either way.

Re-measured after the whole-sentence rule (optimized build, median of five):
the eight sentences still fit the bucket one per chunk (38–44 tokens), 707 ms
on the `.aneTailCpu` base chain (first chunk 119 ms), 356 ms with the folded
generator (74 ms), 291 ms on `.aneTailGpu` (66 ms). The 32-word storm
sentence ("Although the storm had passed by midnight, the river kept rising
for two more days, and the town council finally ordered everyone living near
the old mill to move to higher ground.", 177 tokens, 443 frames, 11.1 s) is a
single pass through the base Albert and the base chain: 407 ms on
`.aneTailCpu`, 597 ms on `.aneTailGpu`. The 76-token river sentence (190
frames) is likewise one pass, through the base Albert and then the decoder
bucket where the route has one. Timings are from an optimized build: a debug
`swift test` build runs the native source at `-Onone`, which adds about 135 ms
per bucketed chunk on either route.
The real-model check is `FLUIDAUDIO_RUN_KOKORO_V3=1 swift test --filter KokoroAneV3StreamTests`.

The bounded real-model integration test is opt-in with
`FLUIDAUDIO_RUN_KOKORO_V3=1 swift test --filter KokoroAneV3Tests`.
Set `KOKORO_V3_TEST_CACHE` to override its model cache root. It runs the OS
default routing; set `KOKORO_V3_TEST_UNITS=aneTailGpu` or `aneTailCpu` to run
the other one (the GPU route aborts on some macOS 27.0.1 Macs, #1103), or `cpuStages`
for the OS default with PostAlbert and Alignment on the CPU. It covers
both fast decoder sizes (GPU routing), dynamic/long-input fallback, alternate voices, reload,
English, Mandarin, Japanese, Spanish and French text, and explicit phoneme input. Local Apple Silicon
checks are development evidence. The dedicated workflow builds for iOS devices
and runs API/frontend tests in an iPhone simulator. Neither simulator tests nor
compilation validate physical-device ANE/GPU inference or sustained stability.
The existing OS 26.4+/iOS 27 Core ML crash advisories still apply; v3 is not a
confirmed workaround. Physical-device validation remains outstanding for this opt-in runtime.

### Startup and prewarm

`initialize()` on v3 loads the static Albert buckets, PostAlbert, Prosody and
the base vocoder stages of the routing; the decoder buckets and fold packages
are loaded by the first request in each bucket (above). The flexible base
Albert, which inputs above the largest static Albert bucket use (phoneme input
above 128 tokens, or a text sentence longer than 126 phonemes, which is
rendered whole, see above), is loaded by the first such request instead, off
the actor so short requests are not held up behind it. A failed load is reported to that request and tried again by the next one
after the pinned assets are verified (and re-fetched where missing);
`cleanup()` cancels a load in flight, and a request that was waiting on it gets
`modelNotLoaded`, like any request on a cleaned-up store.

On the English variant, `initialize()` also builds the text frontend on both
runtimes: it fetches the BART G2P assets and the Misaki lexicon (`us_lexicon_cache.json`,
10 MB) and decodes the lexicon into the phonemizer, so the first text request
does not pay for it. The first launch on a machine decodes and filters the
JSON (~470 ms on an M5 Pro) and writes a compact derived cache next to it;
later launches read that in ~50 ms. In the release CLI, one short sentence per
process, that first launch took 1.69 s end to end against 0.66 s after.

`initialize(prewarm:)` moves first-request work into startup:

- `.stages` runs one discarded prediction through each Core ML stage the
  routing serves, at the shapes the static buckets produce: `Albert_32`,
  `Albert_64` and `Albert_128` (paired with the last decoder bucket),
  PostAlbert, Prosody, then every decoder bucket on disk with the
  SourceGenerator on a GPU routing, or with its folded ANE generator package
  on a Metal-free routing, or Noise/Vocoder/Tail at 120 and
  200 frames on one with the folded generator off. Since the decoder buckets
  are loaded on first use, this is also what loads them all up front: about
  35 ms per bucket from the compiled cache, about 5 s per bucket on a machine's
  first launch (see [Decoder buckets, loaded on first use](#decoder-buckets-loaded-on-first-use)).
  The passes use BOS tokens and even durations;
  nothing is read back, and every input is built like a request's (slack-padded
  against the OS 27 BNNS overread). They never touch the base Albert or the
  legacy `KokoroAlignment` graph, and never run PostAlbert at exactly 48 tokens
  unless it is `.cpuOnly` (#1155, #1200). A folded package that fails during the
  warm-up disables the folded generator exactly as a request would.
  Warming is idempotent: a second `prewarm` before `cleanup()` runs nothing.
- `.baseAlbert` starts loading the base Albert in the background and installs
  it when the load completes, so a later request above 64 tokens finds it ready
  without having asked.
- `.all` does both. The legacy runtime loads everything up front and ignores the options.

```swift
let manager = KokoroAneManager(version: .v3)
try await manager.initialize(prewarm: .stages)  // .all when phoneme input above 64 tokens is expected
```

M5 Pro, macOS 27.0, fresh process with the compiled models cached, median of
three. The first request is an 85-token English sentence (6 s of audio) through
the text API, frontend included; the warm number is the same request repeated.

| Route | `initialize()` before → after | with `.stages` | First request before → after → with `.stages` | Warm |
| --- | --- | --- | --- | --- |
| `.aneTailCpu` | 613 → 108 ms | 357 ms | 294 → 249 → 233 ms | 215 ms |
| `.aneTailGpu` | 1119 → 653 ms | 733 ms | 146 → 143 → 113 ms | 95 ms |

The first phoneme request above 64 tokens (76 tokens, 4.7 s) took 312 ms on
`.aneTailCpu` and 217 ms on `.aneTailGpu` when `initialize()` loaded the base
Albert; it takes 676 and 600 ms when that request loads it, and 277 and 269 ms
with `.baseAlbert`, the load having run during `initialize()` and the first
requests. The footprint after `initialize()` falls from 226 to 60 MB on
`.aneTailCpu` and from 257 to 91 MB on `.aneTailGpu`; `.stages` brings it to
152 and 385 MB, where the first request would have taken it. The release CLI's
peak footprint on the eight-sentence text (one process, `/usr/bin/time -l`) is
160 MB, from 315 MB, because the text API never loads the base Albert. Every
Core ML prediction in v3 now runs in its own autorelease pool, so a stage's
temporaries are released before the next stage; that does not move the peak
(a single 838-frame phoneme pass stays at 870 MB with the base Albert resident),
which is set by Core ML's own buffers at that shape.
The real-model check is `FLUIDAUDIO_RUN_KOKORO_V3=1 swift test --filter KokoroAneV3PrewarmTests`
(its recovery test fetches the base Albert source once).

## Legacy seven-stage runtime

Splits Kokoro 82M into seven Core ML stages. The legacy default requests
CPU+ANE for Albert, Prosody and Vocoder, and CPU-only for PostAlbert (#1200).
Noise/Tail request CPU+GPU on older OS versions and CPU-only on OS 27+. Core ML decides placement;
these policies do not imply that every eligible stage runs on ANE. See the
[historical benchmark results](Benchmarks.md#historical-corpus-benchmark-setup).

Alignment runs as the same native copy as v3, bit for bit with the graph: under
`.cpuAndNeuralEngine` the `KokoroAlignment` graph trapped in BNNS on 48-token
chunks (#1172, #1201). The graph is still downloaded and loaded but never run, so
`alignment` has no effect on synthesis.

Derived from [laishere/kokoro-coreml](https://github.com/laishere/kokoro-coreml),
used with the author's permission. Conversion lives in
[mobius/models/tts/kokoro/laishere-coreml](https://github.com/FluidInference/mobius/tree/main/models/tts/kokoro/laishere-coreml).

### Vocoder precision

`KokoroAneManager(vocoderPrecision:)` picks the Vocoder bundle on both runtimes
(the legacy chain, and the v3 base chain, which serves every pass above the
decoder buckets: a single sentence over 200 frames, or any pass on a Metal-free
routing without the folded generator). The default, `.automatic`,
follows the Vocoder's route and, on the CPU path, the pass's acoustic frame
count (`T_a`, the sum of the predicted durations, 40 per second of audio), and
logs the policy at load:

| `computeUnits.vocoder` | Routings | Pass | Bundle |
| --- | --- | --- | --- |
| `.cpuOnly`, `.cpuAndNeuralEngine` | `.default`, `.aneTailCpu`, `.aneTailGpu`, `.cpuOnly`, `.allAne` | below 640 frames (16 s) | `KokoroVocoder` (fp16) |
| `.cpuOnly`, `.cpuAndNeuralEngine` | same | 640 frames or more | `KokoroVocoder_v2` (fp32, #1135) |
| `.cpuAndGPU`, `.all` | `.cpuAndGpu` | any | `KokoroVocoder` (fp16) |

Under `.cpuAndNeuralEngine` the flexible-shape fp16 Vocoder never reaches the
Neural Engine: Core ML runs it on the CPU path, bit for bit the `.cpuOnly`
output (M5 Pro, macOS 27.0). On SME chips that path corrupts the opening of
long passes: from about 780 acoustic frames (19.5 s) the first second is 5 dB
or more below PyTorch and partly unvoiced, and the leading BOS silence comes
out as a burst of up to -25 dBFS at the start of the file (the Vocoder emits a
near-zero `x_pre` over the silence; the Tail renders it faithfully). The defect
follows the frame count alone, not the token count (324 tokens are clean at 540
frames, 151 tokens fail at 847): the opening is clean up to ~620 frames,
intermittent and mild between ~680 and ~770 (content dependent), consistent from
~780, severe from 900. The threshold `KokoroAneVocoderPrecision.float32Frames`
(640) sits just below the intermittent band, so every pass that could be
corrupted runs fp32 and every shorter pass keeps the fp16 speed. The fp32
Vocoder matches PyTorch at every length (opening level within 0.1 dB, file
start at -150 dBFS), as does the fp16 one on the GPU. A compute plan at the
bundle's default shape still prefers the ANE for 648 of 654 Vocoder ops, so it
cannot detect the fallback; the route alone decides where the CPU path is.

On the CPU path the fp16 Vocoder loads with the chain and the fp32 bundle is
fetched with it but loaded into memory by the first pass of 640 frames or more
(both runtimes), so a deployment that never makes such a pass never pays its
footprint (47 MB on disk); that first pass pays the load once, charged to its
Vocoder stage time. `.float16` opts out on any route (the pre-#1135 behaviour,
one bundle), `.float32` forces fp32 on any route and length (one bundle), and v3
accepts both. Cost on an M5 Pro / macOS 27.0 (release build, median of 5, warm):
see [Performance](#performance).

## Constraints

| Aspect           | `KokoroAneManager`                              |
|------------------|-------------------------------------------------|
| Compute          | Per-stage policies; OS-dependent routing (legacy and v3) |
| Voices           | Variant catalogs (54 en / 103 zh / 5 ja / 3 es / 1 fr) |
| Input length     | ≤ 510 phoneme characters / utterance             |
| Custom lexicon   | No                                              |
| SSML             | No                                              |
| Languages        | English, Spanish, French (`ANE/`), Mandarin (`ANE-zh/`), Japanese (`ANE-ja/`) |

For multi-voice / SSML / long-form, use `PocketTtsSynthesizer` or
`StyleTTS2Manager` instead.

### Legacy hardware compatibility

A validated minimum chip has not been established for the legacy seven-stage
runtime. In [#979](https://github.com/FluidInference/FluidAudio/issues/979),
A14 is the reporter's intended application floor, not an SDK support guarantee;
physical A14+ comparison runs on iOS 18 remain outstanding.

The report covers an iPhone XR (A12, 3 GB RAM) on iOS 18.7.10, with FluidAudio
revision `20d4f0b` and model revision `006395f6`. With Noise/Tail forced to CPU
via `aneTailCpu` and Vocoder requesting CPU+ANE, the process was repeatedly
jetsam-killed at the per-process memory limit while loading Vocoder. The reported
roughly 1,750 MB available before loading is not a measured Vocoder allocation
or a universal memory requirement. Moving Vocoder to CPU allowed all stages to
load at a reported 259 MB peak footprint, but synthesis then hit a Noise
stack-guard fault (see [Known OS issues](#known-os-issues)); loading alone did
not establish a working synthesis configuration.

Forcing `aneTailCpu` differs from the iOS 18 library default, which requests
CPU+GPU for Noise/Tail. For this **legacy iOS 18** case, the maintainer proposed
overriding only Vocoder, retaining those CPU+GPU initializer defaults:

```swift
let manager = KokoroAneManager(
    computeUnits: KokoroAneComputeUnits(vocoder: .cpuOnly)
)
```

This is an unverified diagnostic experiment, not a confirmed workaround or an
OS 27 routing recommendation. These legacy observations do not validate v3;
simulator results cannot establish physical-device ANE/GPU compatibility.

## Variants

For English pronunciation lookup, fallback behavior and a bounded word-level
comparison, see [Kokoro English dictionary and G2P comparison](KokoroEnglishG2P.md).

The 7-stage chain is language-agnostic by construction (input ids, voice
slices, and per-stage I/O contracts are identical across variants). Only the
embedding vocab, HF subdirectory, voice-file layout, default voice, and the
text-to-phoneme frontend differ.

| Variant       | HF subdir   | Vocab | Default voice | Voice layout                | Frontend                                   |
|---------------|-------------|-------|---------------|-----------------------------|--------------------------------------------|
| `.english`    | `ANE/`      | 114   | `af_heart`    | flat (`<voice>.bin`)        | G2P CoreML (BART seq2seq) → IPA            |
| `.mandarin`   | `ANE-zh/`   | 171   | `zf_001`      | nested (`voices/<voice>.bin`) | Rule-based dict lookup → Bopomofo + tones |
| `.japanese`   | `ANE-ja/`   | 114   | `jf_alpha`    | nested (`voices/<voice>.bin`) | MeCab (unidic-lite) + Cutlet rules → IPA |
| `.spanish`    | `ANE/`      | 114   | `ef_dora`     | flat (`<voice>.bin`)        | Spelling rules + `es_lexicon_cache.json` exceptions → IPA |
| `.french`     | `ANE/`      | 114   | `ff_siwis`    | flat (`<voice>.bin`)        | `fr_lexicon_cache.json` + CharsiuG2P → IPA |

Spanish and French use the same Kokoro-82M v1.0 weights as English, so they
share the `ANE/` bundle (and its cache); only the frontend differs.

Pick the variant on construction:

```swift
let english  = KokoroAneManager(variant: .english)   // default
let mandarin = KokoroAneManager(variant: .mandarin)
let japanese = KokoroAneManager(variant: .japanese)
let spanish  = KokoroAneManager(variant: .spanish)
let french   = KokoroAneManager(variant: .french)
```

## Quick Start

### CLI

```bash
# English (default)
swift run fluidaudiocli tts "Welcome to FluidAudio" \
  --backend kokoro-ane \
  --output ~/Desktop/demo.wav

# Mandarin
swift run fluidaudiocli tts "你好世界，今天天气真好。" \
  --backend kokoro-ane --variant zh \
  --output ~/Desktop/demo_zh.wav

# Japanese (plain kana/kanji)
swift run fluidaudiocli tts "今日は良い天気です。" \
  --backend kokoro-ane --variant ja \
  --output ~/Desktop/demo_ja.wav

# Spanish / French
swift run fluidaudiocli tts "¿Dónde está el capítulo?" \
  --backend kokoro-ane --variant es --output ~/Desktop/demo_es.wav
swift run fluidaudiocli tts "Bonjour, je m'appelle Marie." \
  --backend kokoro-ane --variant fr --output ~/Desktop/demo_fr.wav
```

First invocation downloads the 7 `.mlmodelc` bundles + `vocab.json` +
default voice from
[`FluidInference/kokoro-82m-coreml/ANE/`](https://huggingface.co/FluidInference/kokoro-82m-coreml/tree/main/ANE)
(English) or
[`ANE-zh/`](https://huggingface.co/FluidInference/kokoro-82m-coreml/tree/main/ANE-zh)
(Mandarin) or
[`ANE-ja/`](https://huggingface.co/FluidInference/kokoro-82m-coreml/tree/main/ANE-ja)
(Japanese); later runs reuse the cached assets. The Mandarin variant
additionally fetches the G2P pinyin dictionaries from
[`ANE-zh/assets/`](https://huggingface.co/FluidInference/kokoro-82m-coreml/tree/main/ANE-zh/assets)
on first synthesis (~10 MB, cached at `<repoDir>/g2p/`).
Japanese plain-text synthesis lazily downloads the trimmed unidic-lite
dictionary and Cutlet word list (about 115 MB) on first use. IPA bypass
calls do not download them. Spanish and French fetch `es_lexicon_cache.json`
(4 MB) / `fr_lexicon_cache.json` (13 MB) from the repo root at
`initialize()`, next to the English `us_lexicon_cache.json`; French also
fetches the CharsiuG2P CoreML pair. The English frontend (and StyleTTS2 /
Inflect, which share the phonemizer) fetches the BART G2P assets from the
repo root (`G2PEncoder.mlmodelc`, `G2PDecoder.mlmodelc`, `g2p_vocab.json`,
about 1.5 MB); that download takes only those three items, not the other
root-level lexicon JSONs, which are fetched per language as above (#1044).

### Swift

```swift
import FluidAudio

// English
let english = KokoroAneManager()
try await english.initialize()
let enWav = try await english.synthesize(text: "Hello from FluidAudio!")

// Mandarin — give it Hanzi, the built-in G2P handles segmentation,
// pinyin lookup, tone sandhi, and Bopomofo encoding.
let mandarin = KokoroAneManager(variant: .mandarin)
try await mandarin.initialize()
let zhWav = try await mandarin.synthesize(text: "你好世界")

// Japanese — MeCab resolves contextual kanji readings before IPA mapping.
let japanese = KokoroAneManager(variant: .japanese)
try await japanese.initialize()
let jaWav = try await japanese.synthesize(text: "今日中に返します。")
```

### Per-stage timings

```swift
let result = try await manager.synthesizeDetailed(text: "...", speed: 1.0)
print("samples: \(result.samples.count) @ \(result.sampleRate) Hz")
let t = result.timings
print("  albert=\(t.albert) postAlbert=\(t.postAlbert) alignment=\(t.alignment)")
print("  prosody=\(t.prosody) noise=\(t.noise) vocoder=\(t.vocoder) tail=\(t.tail)")
print("  total: \(t.totalMs) ms")
```

### Word timing

`synthesizeDetailed` also returns the frontend's provenance: `normalizedText`
is the text after written-form normalization (`"$45"` → `"forty five dollars"`),
`phonemes` is the IPA string handed to the vocab encoder, and `inputIds` /
`predictedDurations` give per-token acoustic-frame counts. Split `phonemes` (or
`inputIds` on the vocab space token) to get one duration group per spoken word,
then align those to the words of `normalizedText` rather than the original text.

```swift
let result = try await manager.synthesizeDetailed(text: "Pay $45 by 2024.")
let spokenWords = result.normalizedText?.split(separator: " ") ?? []
// ["Pay", "forty", "five", "dollars", "by", "twenty", "twenty", "four."]
// (with the default NemoTextProcessing trait; the regex baseline used
// when the trait is off does not expand currency)
```

`normalizedText` is `nil` whenever the input was treated as phonemes:
`synthesizeFromPhonemesDetailed`, Japanese pre-computed IPA, or Mandarin text
with no Hanzi. The Mandarin and Japanese G2P pipelines fold digits and
punctuation further before tokenizing.

Word groups do not always map 1:1 to normalized words. The English frontend
spells all-caps initialisms (`FBI`) as one space-separated group per letter,
splits hyphenated compounds missing from the lexicon into one group per part,
drops a word the G2P fallback cannot resolve, and emits leading punctuation as
its own group. `inputIds` also omits characters absent from `vocab.json`, so
its length can be shorter than `phonemes.count + 2`.

### Punctuation pauses

Kokoro's pause at a punctuation mark is the duration it predicts for that
token; Mandarin `、` and `，` get only 50–125 ms. `setPunctuationPauses`
replaces it per mark (#1105):

```swift
let mandarin = KokoroAneManager(variant: .mandarin)
await mandarin.setPunctuationPauses(["、": .milliseconds(300), "，": .milliseconds(400)])
let wav = try await mandarin.synthesize(text: "苹果、香蕉、橙子，都很好吃。")
```

Keys are marks as written. Mandarin keeps `、` and `，` apart although both
reach the model as `,`; phoneme input and the other languages match the
marks in the phoneme string, and a mark without its own entry uses the entry
for the mark the model sees (`","` also covers `，` and `、`). Marks the
frontend adds (the Mandarin `/` between words) and whitespace are not keys.
Durations round to the 25 ms acoustic frame and do not scale with `speed`;
when the pauses make one pass longer than its 2000-frame (50 s) cap, the text
is split at a pause and rendered in parts. A longer pause is
rendered as silence: the mark's tokens are stretched and, since stretching
alone makes Prosody keep predicting voiced F0 (a hum, not a pause), the
stretched frames get F0 0 and the energy of the utterance edges, keeping one
predicted frame on each side. A shorter pause trims the predicted one.
`predictedDurations` reports the rewritten durations. The CLI takes
`--pause 、=300` (repeatable).

### Bypass G2P

```swift
// English: pre-computed IPA
let enWav = try await english.synthesizeFromPhonemes("həˈloʊ wɝld")

// Mandarin: pre-computed Bopomofo + tone digits matching the
// `ANE-zh/vocab.json` token set.
let zhWav = try await mandarin.synthesizeFromPhonemes("ㄋㄧ2ㄏㄠ3")

// Japanese: pre-computed IPA remains supported.
let jaWav = try await japanese.synthesizeFromPhonemes("aɾʲiɡatoː")
```

Useful when you've already phonemized upstream.

## Pipeline

```
English:   text → G2P (CoreML BART) → IPA → vocab.json → token ids
Mandarin:  text → MandarinG2P (dict + sandhi) → Bopomofo → vocab.json → token ids
Japanese:  text → MeCab (unidic-lite) → Cutlet rules → Kokoro IPA → vocab.json → token ids
                                                                          │
        ┌─────────────────────────────────────────────────────────────────┘
        ▼
  ┌──────────┐  ┌────────────┐  ┌───────────┐
  │  Albert  │→ │ PostAlbert │→ │ Alignment │      ANE (Alignment: Swift copy)
  └──────────┘  └────────────┘  └───────────┘
                                       │
        ┌──────────────────────────────┘
        ▼
  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐
  │ Prosody  │→ │  Noise   │→ │ Vocoder  │→ │   Tail   │  → 24 kHz PCM
  └──────────┘  └──────────┘  └──────────┘  └──────────┘
       all          all           ANE          all
```

| Stage        | Input               | Output                       | Compute units            |
|--------------|---------------------|------------------------------|--------------------------|
| Albert       | input_ids           | albert hidden states         | `cpuAndNeuralEngine`     |
| PostAlbert   | albert + style_s    | duration + d_en              | `cpuOnly`                |
| Alignment    | duration            | en (T_a frames)              | native Swift copy        |
| Prosody      | en + style_s        | F0, N (fp16)                 | `all`                    |
| Noise        | F0, N + style_timbre| har, noise (fp32)            | `all`                    |
| Vocoder      | har, noise + timbre | x_pre (fp16)                 | `cpuAndNeuralEngine`     |
| Tail         | x_pre               | 24 kHz waveform via iSTFT    | `all`                    |

Override per-stage assignment with `KokoroAneComputeUnits`:

```swift
let manager = KokoroAneManager(
    computeUnits: .cpuAndGpu  // skip ANE entirely (debugging baseline)
)
```

## Voice Pack

Each shipping voice (`af_heart.bin` for English, `zf_001.bin` for Mandarin)
is a flat `[510, 256]` fp32 matrix. Row index = `min(max(phonemeCount - 1,
0), 509)` (utterance-length bucket); columns split as `[0..<128]` =
`style_timbre` (→ Noise + Vocoder), `[128..<256]` = `style_s` (→ PostAlbert
+ Prosody).

The English bundle stores voice packs flat at the bundle root
(`<voice>.bin`); the Mandarin and Japanese bundles nest them under
`voices/<voice>.bin`.

**Any Kokoro-82M v1.0 voice works with the English chain.** The four style
consumers take `style_s` / `style_timbre` as runtime inputs — nothing is baked
into the converted models — so a voice is just another `[510, 256]` pack. The
English bundle publishes only `af_heart.bin` pre-converted; for any other name
`KokoroAneResourceDownloader.ensureVoicePack` fetches the repo-root
`voices/<name>.json` (the upstream v1.0 set, 54 voices, see
`KokoroAneConstants.englishVoices`) and converts it on first use — row `k` of
the flat pack is JSON key `"k+1"`, verified byte-exact against `af_heart.bin`
(#896). Pick with `KokoroAneManager(defaultVoice:)` or `synthesize(text:voice:)`;
an unknown name throws `KokoroAneError.voiceNotFound` listing the catalog.
The Mandarin bundle ships 103 voices and the Japanese bundle 5, all
pre-converted (`KokoroAneConstants.mandarinVoices` / `japaneseVoices`).

## Mandarin G2P

The Mandarin variant ships a self-contained, network-free Hanzi → Bopomofo
pipeline modelled on
[`misaki[zh]`](https://github.com/hexgrad/misaki/blob/main/misaki/zh_frontend.py):

1. **Punctuation normalization** — fullwidth marks map to the ASCII ones
   in the vocab with the spaces misaki's `map_punctuation` adds
   (`，`/`、` → `, `, `。` → `. `, `（` → ` (`, `「` → ` “`).
2. **Forward maximum match segmentation** — greedy phrase lookup against
   ~411k phrase entries, falls back to per-character single lookup
   (~42k Hanzi).
3. **Pinyin normalization** — diacritic tone marks (`níhǎo`) → digit form
   (`ni2hao3`); ü-row collapses to `v`.
4. **Tone sandhi** — three high-impact, POS-independent rules from
   `misaki/tone_sandhi.py`: 3+3 chain (`3 3 3 → 2 2 3`), 不-promotion
   before tone 4, 一-promotion based on the next syllable's tone.
5. **Bopomofo + tone-digit encoding** — initials/finals split, sibilant
   `i`-fix (`zi/ci/si → ㄭ`, `zhi/chi/shi/ri → 十`), j/q/x + u → ü, then
   one bopomofo character per part + the tone digit. Erhua is misaki's `R`
   before the tone digit (`小孩儿` → `ㄒ要3ㄏㄞR2`).
6. **Word separators** — `/` between adjacent words, as misaki's
   `ZHFrontend` writes them after merging `不`/`一` with the next word,
   reduplications, short third-tone pairs and `儿`
   (`我们去公园吧？` → `我3ㄇㄣ5/ㄑㄩ4/ㄍ中1元2/ㄅㄚ5?`). Word boundaries come
   from the segmentation above, not jieba's, so they can differ from
   misaki's.

Asset footprint (downloaded on first synthesis, cached at
`<repoDir>/g2p/`):

| File                  | Size   | Source                                  |
|-----------------------|--------|-----------------------------------------|
| `pinyin_phrases.bin`  | 9.5 MB | `kokoro-82m-coreml/ANE-zh/assets/`      |
| `pinyin_single.bin`   | 480 KB | same                                    |
| `jieba_hmm_*.bin`     | 3 MB   | same (HMM word segmentation for OOV runs) |
| `g2pw/g2pw.mlmodelc`  | 152 MB | `kokoro-82m-coreml/ANE-zh/g2pw/` (int8 BERT polyphone classifier) |
| `g2pw/vocab.txt`, `g2pw/POLYPHONIC_CHARS.txt` | 210 KB | same (`bert-base-chinese` vocab + 3582-char Traditional inventory) |

On top of the dict lookup the pipeline runs jieba-HMM segmentation for
out-of-vocabulary runs, tone sandhi, erhua folding and g2pW polyphone
disambiguation. g2pW only fires on single-char dict fallbacks whose
Hanzi exists in its Traditional inventory (e.g. `行`, `重`, `好`);
simplified-only polyphones such as `还` / `长` / `发` keep the dict's
first reading. That inventory is Taiwan-standard, so g2pW may only return
readings the (mainland) dict lists or their neutral-tone forms; the
probability of a Taiwan-only reading counts toward the dict's default
(`和` read hàn becomes hé, `削` xuè becomes xuē). A character whose inventory
entry lacks the dict's default in every tone keeps the dict's first reading:
simplification merged it with another word (simplified `吨` "ton" is
Traditional `噸`; Traditional `吨` reads tún). Every g2pW asset is optional — if the bundle or its text
files are missing, synthesis continues dict-only.

## Japanese G2P

The Japanese frontend is an in-process port of Misaki's Cutlet
(`misaki/cutlet.py`), the text → IPA path Kokoro's Japanese voices were
trained on, in the same shape as the Mandarin frontend: no linked runtime,
assets downloaded from HuggingFace on first use.

1. `NemoTextNormalizer` (Japanese) spells digits, currency and units as
   kanji numerals, as for the other backends.
2. `JapaneseTokenizer` is a MeCab-compatible Viterbi tokenizer over
   `JapaneseMecabDictionary`, a memory-mapped reader of the standard MeCab
   binary layout (double array, token table, feature strings, `char.bin`
   categories, `unk.dic`, connection matrix). The dictionary is `unidic-lite`,
   the one fugashi/Cutlet use, trimmed by
   `mobius/models/tts/kokoro/coreml/g2p/japanese/convert_unidic_lite.py` to
   the three fields the frontend needs (`pos1,pron,kana`): 188 MB → 41 MB,
   with the 71 MB connection matrix copied unchanged. Segmentation and
   readings are identical to fugashi on the reference sentences.
3. `JapaneseCutlet` applies Cutlet's rules: width folding, digit runs read
   as kana, regrouping of tokens that form a dictionary word
   (`ja_words.txt`, 日本 + 語 → 日本語), the hiragana → IPA table with its
   context rules (digraphs, sokuon `ʔ`, the moraic nasal as m/ŋ/ɲ/n/ɴ, long
   vowels `ː`), and Cutlet's spacing.

On the 100-phrase MiniMax Japanese corpus the output is byte-identical to
Misaki's `ja.JAG2P()` on the 88 sentences without digits. The 12 with digits
differ only in how numerals are grouped, because they arrive as kanji from
NeMo rather than Cutlet's hiragana digit reader; the readings are correct and
sometimes better (`2人` → ふたり where Cutlet says に-ひと). Cutlet's own
quirks are reproduced on purpose, since they are in Kokoro's training
distribution (`今日中` → こんにち-ちゅう, `私` → わたくし).

Assets: `sys.dic` (41 MB), `matrix.bin` (71 MB), `char.bin`, `unk.dic`,
`ja_words.txt` (2 MB) under `ANE-ja/assets/` on HuggingFace, cached in
`<repoDir>/g2p/`. They are fetched only when plain Japanese text is
synthesized; `synthesizeFromPhonemes` never needs them. A TTS → ASR round
trip through the Japanese ASR model (`transcribe --model-version tdt-ja`)
returns the documentation sentences verbatim.

## Spanish G2P

Kokoro's Spanish voices were trained on espeak-ng `es` (Castilian) IPA after
Misaki's `EspeakG2P` post-processing, so `SpanishG2P` reproduces those
conventions rather than a textbook transcription. Spanish spelling is regular
enough that it is rules only, with no lexicon:

- letter-to-sound with θ for c/z, x for j/g, ʎ for ll, and glide resolution
  (`tiempo` → `tjˈempo`), including hiatus after a liquid onset (`cliente` →
  `kliˈɛnte`);
- stress from the written accent or the penultimate/final rule, marked
  before the nucleus vowel, with espeak's alternating secondary stress
  (`ˌimbestˌiɣaθjˈon`) and double stress on `-mente` adverbs;
- Misaki's diphthong ligatures (`ai` → `I`, `ei` → `A`, `au` → `W`);
- phrase-level b/d/g lenition (`la βˈiða`, but `ˈum bˈaso` after a nasal or a
  pause), nasal assimilation, and unstressed or secondary-stressed function
  words that regain stress before a pause.

Spanish spelling is regular enough that the rules match espeak on 91% of
the 605k words in ipa-dict's `es_ES` list plus the proper nouns of the
English lexicon. The other 51.5k (stressed `éis`/`áis` without the ligature,
`ny` → `ɲ`, loanwords and names, …) ship as `es_lexicon_cache.json`, the
English lexicon-cache schema holding only those exceptions. Lexicon entries
keep espeak's word-internal allophones; only their first consonant adapts to
the previous word. Without it the rules run alone. NeMo text normalization runs
first, as for the other variants.

## French G2P

`FrenchG2P` looks words up in `fr_lexicon_cache.json`: the 244k-word
ipa-dict `fr_FR` vocabulary plus 9k proper nouns from the English lexicon,
with espeak-ng `fr-fr` pronunciations (so names get espeak's own mix of
French and English readings), in the
English lexicon-cache schema plus an `hAspire` list taken from ipa-dict.
Words it does not list go through the CharsiuG2P CoreML model
(`MultilingualG2PModel`), cached per session, and are rewritten into
espeak-ng conventions: `ɥ` → `y`, `ɲ` → `nj`, `ɔ` → `o` in open
non-final syllables, eu → `ø` outside the final syllable, schwa deletion
(`devenu` → `dəvny`), stress on the last full vowel, unstressed clitics,
elision, and liaison (`lez otʁ`, `ˈɔ̃t eɡalmˈɑ̃`, blocked before h aspiré).
Initialisms without a vowel are spelled out (`SNCF` → `ˌɛsˌɛnsˌeˈɛf`).
Punctuation keeps the input's spacing (`“ bɔ̃ʒˈuʁ ”` vs `“sivilizasjˈɔ̃”`),
and a few fixed phrases read as one unit (`tout le monde` → `tulmˈɔ̃d`).

Nasal vowels are base + U+0303. `KokoroAneVocab` encodes by Unicode scalar,
like the Python reference, so the tilde reaches the model as its own token.

### Accuracy

Phoneme error rate against espeak-ng + Misaki on the FLEURS test
transcripts without digits:

| Variant | Sentences | PER    | PER, stress ignored | Exact sentences |
|---------|-----------|--------|---------------------|-----------------|
| Spanish | 281       | 0.33 % | 0.2 %               | 240             |
| French  | 262       | 1.00 % | 0.8 %               | 136             |

What remains is sentence-level (liaison, phrase stress), foreign names and
acronyms. Parakeet v3 round trip (`--language es/fr`) on 60 of those
sentences, same PyTorch Kokoro model and voice, changing only the phonemes:

| Variant | espeak-ng phonemes | This frontend |
|---------|--------------------|---------------|
| Spanish (`ef_dora`) | 4.25 % WER | 5.81 % WER |
| French (`ff_siwis`) | 3.27 % WER | 3.46 % WER |

Each gap is one or two sentences. In Spanish, Parakeet switches to English on
one sentence, and NeMo expands `EE. UU.` where the reference keeps it
abbreviated. In French, CharsiuG2P reads `pH` as a word.

## Limits

- **Phonemes:** ≤ 510 IPA / Bopomofo chars per pass (ALBERT context = 512
  incl. BOS/EOS). The text API chunks longer input itself (v3: a sentence or
  two per pass, see above); `synthesizeFromPhonemes` is strict.
- **Voices:** any pack in the variant's catalog (`KokoroAneVariant.knownVoices`): 54 English (converted on first use), 103 Mandarin, 5 Japanese, 3 Spanish, 1 French. See "Voice packs" above.
- **Custom lexicon / SSML / Markdown overrides:** not supported. The pipeline
  goes `text → G2P → phonemes → token ids` with no interception point.
- **Acoustic frames:** `T_a ≤ 2000` (compile-time `--max-frames` baked into
  the converted models).

## Performance

Cold load (first ever — `anecompilerservice` has to compile each stage for
ANE) is ≈ 20 s on M1; warm load is ≈ 0.3 s. Synthesis itself runs at
**3-11× RTFx** on Apple Silicon depending on utterance length. Per-stage
timing (5 s of audio, M1):

| Stage      | Time     |
|------------|----------|
| Albert     | ~5 ms    |
| PostAlbert | ~10 ms   |
| Alignment  | ~5 ms    |
| Prosody    | ~30 ms   |
| Noise      | ~80 ms   |
| Vocoder    | ~120 ms  |
| Tail       | ~50 ms   |

Vocoder dominates. Total ≈ 300 ms for 5 s audio (~16× RTFx). For
full-corpus numbers (warm-synth p50 / p95, peak RSS, WER) on the
MiniMax-English 100-phrase suite — including the longer paragraph
phrases that pull the per-corpus aggregate down to ~5.2× — see
[Benchmarks.md](Benchmarks.md).

The fp32 Vocoder, which the default [Vocoder precision](#vocoder-precision)
runs for passes of 640 acoustic frames or more on the CPU path, costs about
twice the fp16 Vocoder's stage time there, and nothing where the Vocoder does
not run (v3 passes inside the decoder buckets). M5 Pro / macOS 27.0, release
build, phoneme input, warm, median of 5, `af_heart`, default routing; the first
pair of columns was measured on an otherwise idle machine, the second with
three unrelated 4-thread jobs saturating the CPU, which inflates every CPU
stage. Below 640 frames the default keeps fp16, so the reply rows are what
`.float32` would cost:

| Pass | Frames | Vocoder fp16 → fp32 (idle) | Wall fp16 → fp32 (loaded) | Vocoder fp16 → fp32 (loaded) |
| --- | --- | --- | --- | --- |
| Legacy, 3.35 s reply | 134 | 70–81 → ~100 ms | 331 → 506 ms | 167 → 331 ms |
| Legacy, 20.9 s Harvard paragraph (one pass) | 836 | 395–453 → 848–904 ms | 1989 → 3137 ms | 936 → 2095 ms |
| v3, 3.35 s reply (folded generator) | 134 | no Vocoder | 92 → 93 ms | — |
| v3, 20.9 s paragraph as one phoneme pass (base chain) | 836 | 395–453 → 848–904 ms | 1965 → 3052 ms | 939 → 2047 ms |

Against a build that ran fp32 on every CPU-path pass, the per-pass decision
gives (same machine, a training job loading it to a load average of 5–10,
runs interleaved pairwise, median of 5 processes each the median of 5 warm
passes; wall, then Vocoder stage): legacy 3.35 s reply 380 → 233 ms (232 → 93),
4.75 s sentence (190 frames) 559 → 349 ms (356 → 160), 11 s sentence (443
frames) 1466 → 977 ms (930 → 452); v3 11 s sentence (443 frames, base chain)
1463 → 985 ms (929 → 419). The 836-frame paragraph keeps fp32 on both
runtimes (legacy 2890 → 2914 ms, v3 3005 → 2847 ms, noise), and the first
such pass also loads the fp32 bundle: 32–53 ms on this machine with the file
cached. v3 text passes inside the decoder buckets never run the Vocoder and
are unchanged.

On v3 the text API packs sentences into the decoder buckets, so the base
Vocoder, and this cost, only apply to a single sentence over 200 frames (five
seconds) or to phoneme input of that length.

## Known OS issues

The following OS/runtime constraints affect the 7-stage chain:

- **OS 27 background inference:** iOS and iPadOS 27 require the host app to
  include the
  [`com.apple.developer.background-tasks.continued-processing.inference`](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.background-tasks.continued-processing.inference)
  entitlement before Core ML can use the Neural Engine while the app is in the
  background. A Swift package cannot add application entitlements; enable it
  on the consuming app target. Foreground inference does not require it.
- **Legacy Kokoro ANE caches on OS 27:** older compiled bundles without MIL
  `FlexibleShapeInformation` can return invalid dynamic-shape output (including
  NaN durations) under the E5 runtime (#738). FluidAudio now detects those
  bundles during initialization and transactionally replaces only the affected
  cache entries. No manual cache deletion is required; a failed download rolls
  back to the previous bundle.
- The two execution bugs below are handled by OS updates or FluidAudio's
  default per-stage compute routing.

| Bug | Signature | Affected OS | Status |
|-----|-----------|-------------|--------|
| BNNS CPU segfault | `EXC_BAD_ACCESS` in `libBNNS.dylib` (`BNNSGraphContextExecute_v2` → `BnnsCpuInferenceOperation::ExecuteSync`, queue `com.apple.e5rt.concurrentExecutionQueue`) | iOS/macOS **26.4 – 26.5.x** | **Fixed in the 26.6 line.** Verified on M5/macOS 26.6: the #667 repro (repeated synthesis) passes under `cpuOnly` and `allAne`, both of which segfaulted every time on 26.5. |
| GPU RNN JIT assert | `GPURNNOps.mm: failed assertion 'JIT not supported'` (SIGABRT) | macOS 26.5+, incl. **26.6** (M5-class) | **Still live.** Avoided by the default routing (#671/#677), which keeps RNN-bearing stages off the GPU. Do not route Prosody/Vocoder to `.cpuAndGPU`. |
| MPSGraph abort (Metal route) | `SIGABRT` in MetalPerformanceShadersGraph while a GPU stage (noise / tail) runs under Core ML | iOS/iPadOS **27.0 through beta 8** (24A5430a), iPad17,2 and iPad16,2 | **Still live.** The default routing on OS 27 (`aneTailCpu`, #849) keeps Metal out of the chain. |
| MPSGraph abort (v3 GPU route) | `SIGABRT` (`MTLReportFailure` in `GPURegionRuntime::allocateTensorDataForValue`, `ExpandDimsOp` reshape) on the first v3 synthesis, before any audio | macOS **27.0.1** (26A434), Mac16,5, every launch; not seen on M5 Pro / macOS 27.0 | **Avoided by default.** v3 now follows the OS 27 default (`aneTailCpu`) and skips the GPU-only fast generator (#1103). Passing `.aneTailGpu` re-arms it. |
| BNNS input overread | `SIGSEGV` in `libBNNS` (`BnnsCpuInferenceOperation::ExecuteSync`) inside the Vocoder, or a full-scale (clipped) waveform when the overread does not fault | macOS **27.0**, M5 Pro, deterministic for certain lengths | **Fixed in FluidAudio.** A CPU kernel reads a few bytes past the end of the fp16 `x_source_0` input. That buffer (10,240·T bytes) fills whole 16 KB pages at T = 416, 440, … 584 (every 24 frames), so the overread hits an unmapped page, depending on heap layout. Chain inputs are now allocated with a zeroed one-page tail (`KokoroAneArrays.makeArray`), which turns the overread into a harmless read. Output is otherwise unchanged. |
| Robotic onset (fp16 Vocoder on CPU) | First ~1 s of long sentences whispery, no harmonics, -5 dB or more from ~780 acoustic frames, plus a burst of up to -25 dBFS at the start of the file; deterministic per sentence | SME chips (iPhone 17 Pro/Pro Max, iPhone 18 Pro, M5) on iOS/macOS 27; not M1 Max | **Fixed by default where it matters.** `KokoroAneVocoderPrecision.automatic` (the default) runs `KokoroVocoder_v2` (fp32 compute, #1135) for every pass of 640 acoustic frames (16 s) or more whenever the Vocoder's route runs it on the Core ML CPU path, i.e. every shipped routing but `.cpuAndGpu`, on the legacy runtime and the v3 base chain alike, and keeps the fp16 Vocoder below that (the defect is clean up to ~620 frames, intermittent from ~680, consistent from ~780; see [Vocoder precision](#vocoder-precision)). The fp16 Vocoder on that path was 25–65% off PyTorch over the first eighth of `x_pre` at 26 of 36 tested lengths; v2 is within 1.3% at all of them. Vocoder time on iPhone 17 Pro Max: 0.53 → 1.49 s for 23.6 s of audio; M5 Pro numbers under [Performance](#performance). `.float16` opts out. |
| BNNS `vadd_fp16_sme` segfault (Metal-free route) | `SIGSEGV` in `libBNNS` `vadd_fp16_sme_internal` on the OS-27 default route (noise + tail on CPU) | iOS **27.0** (24A5418b), iPhone18,1, ~54 min into a session | **Probably the input overread above; unverified on iOS 27.0** (#889). A debug build with `FLUIDAUDIO_KOKORO_INPUT_ALLOCATION=guard` ends every input against an unreadable page, so any overread faults on its first call: on iOS 27.2.1 (iPhone18,2) 180 syntheses never faulted, so 27.2 no longer overreads. Same shape on macOS 27: an fp16 binary-op kernel under `dispatch_apply`, faulting on a page-aligned address. The rare trigger (a bad frame count plus an unmapped next page) explains the long, variable time to crash. The model, phonemizer and voice packs are not at fault: the same Kokoro-82M v1.0 graph ran 2 h 34 min on ONNX Runtime's CPU provider on the same OS line. `initialize()` keeps the iOS 27 advisory until a device soak confirms the fix. |

The BNNS segfault cannot be avoided by compute-unit routing — CoreML places
segments on the BNNS CPU path even under `.cpuOnly` (#587), and on affected
OS builds the same binary can flip between all-pass and all-crash across a
day (#817). `KokoroAneManager.initialize()` logs a warning on affected OS
builds. On macOS the remedy is the 26.6 line. On iOS the 26.6 line still
crashes (#844), and on the iOS 27 line both Core ML routes have terminated
the process (#889), so there is currently no OS version or routing on iOS
that is demonstrated safe for long sessions; whether Kokoro ANE should be
disabled by default there is tracked in #889.

History: #328 (26.4 beta), #587 (iOS 26.4.2), #661 (cross-manager E5RT),
#667 (M5/macOS 26.5), #817 (time/environment-gated evidence), #843/#849
(OS 27 Metal abort, CPU-tail default), #844 (iOS 26.6), #889 (iOS 27 BNNS
segfault on the CPU-tail route).

Separately, [#979](https://github.com/FluidInference/FluidAudio/issues/979)
reports a `___chkstk_darwin` stack-guard fault in libBNNS during Noise synthesis
on the legacy iPhone XR / iOS 18.7.10 configuration described
[above](#legacy-hardware-compatibility). The maintainer's diagnosis is worker-stack
exhaustion, distinct from the input-overread and segfault entries above; their
fixes do not establish a fix for this report. The proposed CPU-only Vocoder with
CPU+GPU Noise/Tail configuration remains an unverified experiment, pending the
crash report and physical A14+ iOS 18 comparison runs.

## Source

- HuggingFace (English): [`FluidInference/kokoro-82m-coreml/ANE/`](https://huggingface.co/FluidInference/kokoro-82m-coreml/tree/main/ANE)
- HuggingFace (Mandarin): [`FluidInference/kokoro-82m-coreml/ANE-zh/`](https://huggingface.co/FluidInference/kokoro-82m-coreml/tree/main/ANE-zh)
- HuggingFace (Japanese): [`FluidInference/kokoro-82m-coreml/ANE-ja/`](https://huggingface.co/FluidInference/kokoro-82m-coreml/tree/main/ANE-ja)
- Upstream PyTorch (English): [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)
- Upstream PyTorch (Mandarin): [hexgrad/Kokoro-82M-v1.1-zh](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh)
- Mandarin G2P reference: [hexgrad/misaki](https://github.com/hexgrad/misaki) (`zh_frontend.py`, `tone_sandhi.py`)
- Japanese dictionary: [unidic-lite](https://github.com/polm/unidic-lite) (BSD), trimmed by the mobius script
- Japanese frontend reference: [hexgrad/misaki](https://github.com/hexgrad/misaki) `cutlet.py` (Apache-2.0, adapted from polm/cutlet)
- Conversion script: [mobius/models/tts/kokoro/laishere-coreml](https://github.com/FluidInference/mobius/tree/main/models/tts/kokoro/laishere-coreml)
- Original CoreML fork: [laishere/kokoro-coreml](https://github.com/laishere/kokoro-coreml)
