# TinyASR (Hindi, Marathi, Urdu)

Batch speech-to-text for Hindi, Marathi and Urdu with punctuation and word times, using the `hi-mr-ur` model of
[TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) converted to Core ML.

## Model

| File | Weights | Compute unit | Size | Role |
|------|---------|--------------|------|------|
| `encoder_int4.mlmodelc` | INT4 (published codes and scales, unchanged) | GPU | 34 MB | fbank → 25 Hz encoder output |
| `encoder_fp16.mlmodelc` | FP16 | Neural Engine | 116 MB | the same encoder, default |
| `decoder.mlmodelc` | INT8 (published) | CPU | 3.5 MB | stateless convolution + LSTM |
| `joint.mlmodelc` | INT8 (published) | CPU | 1.1 MB | token and duration log-probabilities |
| `vocab.json` | | | | SentencePiece pieces |

Only the encoder you ask for is downloaded. The default is `.fp16` (about 121 MB in all), which runs on the Neural Engine
and keeps working while an iOS app is in the background. `.int4` (about 39 MB in all) runs on the GPU and needs
macOS 15 / iOS 18.

## Pipeline

```
samples → Kaldi fbank (Accelerate) → encoder (fixed 15.1 s window, masked)
        → TDT beam search of width 4 (decoder + joint, batched) → text and token times
```

Each encoder window holds 14.3 s of audio followed by 0.8 s of silence. Longer audio is cut at the last sentence end in
the window, or at its longest pause, and continued from there. The next window hears 1 s (after a sentence) or 4 s
(after a pause) of the earlier audio again, and words from that part are dropped.

## Usage

```swift
let manager = try await TinyAsrManager.load()  // or load(precision: .int4)
let text = try await manager.transcribe(audioURL: url, language: .hindi)

let result = try await manager.transcribeDetailed(audio: samples, language: .urdu, beamWidth: 1)  // greedy
for word in result.wordTimings { print(word.startTime, word.word) }
```

The model does not detect the language. `.hindi` and `.marathi` write English words in Latin letters ("return flow");
`.hindiDevanagari` and `.marathiDevanagari` write everything in Devanagari ("रिटर्न फ्लो") and end sentences with `।`.

```bash
swift run -c release fluidaudiocli tinyasr-transcribe audio.wav --language hi --words
swift run -c release fluidaudiocli tinyasr-benchmark --audio-dir DIR --language mr   # name.wav + name.txt
```

## Accuracy

See [Benchmarks](../Benchmarks.md#tinyasr).

## Limits

- Batch only; no streaming API.
- Recordings are not passed through voice activity detection first. Remove long silent or music-only stretches with
  `VadManager` if the source has them.
