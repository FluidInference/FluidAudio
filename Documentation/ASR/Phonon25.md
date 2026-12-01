# Phonon-2.5 (multilingual)

`AsrModelVersion.phonon25` loads the multilingual
[Fermion Research Phonon-2.5](https://huggingface.co/FermionResearch/Phonon-2.5)
checkpoint through the existing v3-family Core ML runtime. It is distinct from
[Phonon-2](Phonon2.md), the English-only model already supported by `.phonon2`.

## Usage

```swift
let models = try await AsrModels.downloadAndLoad(version: .phonon25)
let manager = AsrManager(config: .default, models: models)
```

```bash
swift run fluidaudiocli transcribe speech.wav --model-version phonon25
# Alias: --model-version phonon-2.5
```

The model supports 25 languages and requires macOS 15 / iOS 18 or newer for
its compressed encoder operations. Placement follows the same rules as v3: the
encoder uses the configuration's compute units (default CPU + Neural Engine),
the preprocessor stays CPU-only, and `encoderComputeUnits: .cpuAndGPU` or
`.cpuOnly` opts the encoder into the GPU or CPU.

The first load on a device compiles the encoder for the Neural Engine (about a
minute on an M3 Max); later loads take well under a second. Warm the model at
app start if that matters.

## Measured (FluidAudio, M5 Pro, macOS 27, earlier GPU encoder)

| Data | Phonon-2.5 WER | v3 WER | Phonon-2.5 / v3 RTFx |
|---|---|---|---|
| LibriSpeech test-clean (2620) | 2.08% | 2.05% | 159x / 148x |
| LibriSpeech test-other (2939) | 3.93% | 3.87% | 150x / 143x |
| FLEURS en / es / fr / de (100 each) | 4.4 / 4.1 / 9.0 / 5.5% | 4.4 / 3.9 / 6.6 / 5.8% | |
| FLEURS it / el / lv (100 each) | 4.5 / 35.5 / 15.3% | 3.4 / 38.6 / 26.2% | |

Corpus WER with FluidAudio's text normalization. Greek output writes a medial
sigma (σ) where the final form (ς) belongs; mapping word-final σ to ς brings
Greek to ~22% WER, so the 35.5% above is mostly that spelling.

## Published artifacts and conversion

The component set is hosted at
[ferdinandl007/phonon-2.5-ane-coreml](https://huggingface.co/ferdinandl007/phonon-2.5-ane-coreml/tree/a3de99843d5a0c69ea83ba83aa2ff60f28783da8),
pinned to revision `a3de99843d5a0c69ea83ba83aa2ff60f28783da8` (~358 MB total). The
preprocessor, decoder, joint and vocabulary are byte-identical to the earlier
[Muesli-HQ/phonon-2.5-coreml](https://huggingface.co/Muesli-HQ/phonon-2.5-coreml/tree/a042ef89966d289df295709b58ffdabb50bd2510)
set; only the encoder differs (321 MB `sparse-g8` five-value layout with exact sigmoid,
instead of the 253 MB dense LUT3 one). It uses its own cache folder `phonon-2.5`; the
revision marker makes an existing cache of the earlier set re-download. Original CC BY 4.0
weight license/notices and a per-file SHA256 manifest are retained in the artifact
repository. Hosting can be migrated once maintainers choose their preferred location.

Conversion and reproducible validation tools:
[FluidInference/mobius#113](https://github.com/FluidInference/mobius/pull/113)
plus the `--exact-sigmoid` option of `fivevalue_encoder.py`.

## Neural Engine validation

The ANE compiler rejects the dense LUT3 encoder's 3-bit indices, and the sparse encoder's
earlier ANE drift (NRMSE 0.0714 on M5) came from the ANE's built-in `silu`/`sigmoid`
approximation, not the weights. The encoder here writes both as `x / (1 + exp(-x))` and
`1 / (1 + exp(-x))`. Measured on an Apple M3 Max, macOS 26.6.2, FluidAudio 0.18.4:

| Encoder placement | Cosine vs fp32 | NRMSE vs fp32 | 15 s window |
|---|---:|---:|---:|
| Neural Engine (default) | 0.999996 | 0.0020 | 29 ms |
| GPU (`.cpuAndGPU`) | 0.999996 | 0.0022 | 50 ms |
| CPU (`.cpuOnly`) | 0.999940 | 0.0107 | 734 ms |
| Earlier dense LUT3, GPU | 0.999997 | 0.0012 | 37 ms |

On the 83 public smoke clips (LibriSpeech plus FLEURS en/fr/de/es) the Neural Engine
transcripts are identical word for word to the earlier GPU build's, at about 2.6–3.0 J per
minute of audio against 18–23 J for the GPU build (IOReport energy counters, idle
subtracted). One host and a smoke sample: other chips, iOS devices and full corpora have
not been re-measured with this encoder.

Ordinary tests cover registry, cache identity, v3-family routing, platform and
encoder-placement contracts without downloading model weights. To run real
integration, provide a dedicated managed model cache and public fixtures:

```bash
FLUIDAUDIO_PHONON25_MODELS=/path/to/models/phonon-2.5 \
FLUIDAUDIO_PHONON25_FIXTURES=/path/to/public-fixtures \
swift test --filter Phonon25Tests
```

The integration test uses the four filenames listed in `Phonon25Tests`: LibriSpeech
test-clean `1089-134686-0000` (converted to 16 kHz wav) and the google/fleurs test
clips with those ids, which are `fr_fr_0000`, `de_de_0000` and `es_419_0000` in
[FluidInference/fleurs](https://huggingface.co/datasets/FluidInference/fleurs). It tests
both exact-directory loading and the registered managed loader, with the default
Neural Engine placement and unchanged decoder/joint defaults. Do not point this test at
another application's active model cache, since managed cache repair can remove
mismatched entries.
