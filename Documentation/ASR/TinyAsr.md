# TinyASR

On-device speech-to-text with punctuation and word times, for recordings and live audio, using the language packs of
[TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) converted to Core ML. Each pack is a
separate model of 39 to 46 MB (INT4) or 121 to 134 MB (fp16).

| `TinyAsrPack` | Languages | End-of-turn model |
|---|---|---|
| `.englishRussianUkrainian` (`en-ru-uk`) | English, Russian, Ukrainian | yes |
| `.englishSpanishItalianPortuguese` (`en-es-it-pt`) | English, Spanish, Italian, Portuguese | yes |
| `.hindiMarathiUrdu` (`hi-mr-ur`) | Hindi, Marathi, Urdu | no |
| `.korean` (`ko`) | Korean | no |

TinyASR has more packs than these. They use the same Swift code: a pack's `pack.json` says what differs (languages,
decoder context, LSTM state, token durations, end-of-turn model).

## Usage

```swift
let manager = try await TinyAsrManager.load(pack: .englishRussianUkrainian)  // or precision: .int4
let text = try await manager.transcribe(audioURL: url, language: .english)

let result = try await manager.transcribeDetailed(audio: samples, language: .english, beamWidth: 1)  // greedy
for word in result.wordTimings { print(word.startTime, word.word) }
```

`.hindi` and `.marathi` write English words in Latin letters ("return flow"); `.hindiDevanagari` and
`.marathiDevanagari` write everything in Devanagari ("रिटर्न फ्लो") and end sentences with `।`.

### Live

`StreamingTinyAsrManager` is a `StreamingAsrManager`, used like the other live engines:

```swift
let live = StreamingTinyAsrManager(pack: .englishRussianUkrainian, language: .english)
try await live.loadModels()
await live.setPartialTranscriptCallback { print($0) }
await live.setEouCallback { print("finished:", $0) }

try await live.appendAudio(buffer)  // for each microphone buffer
try await live.processBufferedAudio()

let text = try await live.finish()
```

The encoder keeps no state, so the sentence being spoken is transcribed again as audio arrives and its words can still
change. `getFinalTranscript()` is the part that cannot. A sentence becomes final when the end-of-turn model says the
speaker has finished (0.25 to 0.5 s into a pause), after 3 s of silence, or once the next sentence has clearly started.
Packs without an end-of-turn model wait for about 1.8 s of silence.

### Which language is spoken

The language must be given. `TinyAsrLanguageDetector` tells which of 78 it is (a separate 16 MB model):

```swift
let detector = try await TinyAsrLanguageDetector.load()
let heard = try await detector.detect(audio: samples, candidates: ["en", "ru", "uk"])
let language = heard.flatMap { TinyAsrLanguage(rawValue: $0.code) }
```

List the languages your users speak: the answer is then always one of them. Languages that sound alike, such as Hindi and
Urdu, are often confused.

### Paragraphs

`TinyAsrManager.load(pack:withParagraphs: true)` and `StreamingTinyAsrManager(…, withParagraphs: true)` lay transcripts
of 300 characters or more out in paragraphs, from the text alone (a separate 3 MB model). Live text gets them in
`finish()`.

### Names and rare words

`setCustomVocabulary(_:)` on either manager uses the same decode-time boosting as the Parakeet and Nemotron engines. It
runs on greedy search, so `beamWidth` is ignored while a vocabulary is set. Keep the list short: it finds more of the
listed words, and now and then writes one that was not said. See [Benchmarks](../Benchmarks.md#tinyasr).

### Command line

```bash
swift run -c release fluidaudiocli tinyasr-transcribe audio.wav --pack en-ru-uk --language en --words
swift run -c release fluidaudiocli tinyasr-transcribe audio.wav --pack en-ru-uk --language en --live --paragraphs
swift run -c release fluidaudiocli tinyasr-language audio.wav --candidates en,ru,uk
swift run -c release fluidaudiocli tinyasr-benchmark --pack ko --audio-dir DIR --language ko   # name.wav + name.txt
```

## Models

| File | Weights | Compute unit | Role |
|------|---------|--------------|------|
| `encoder_fp16.mlmodelc` | FP16 | Neural Engine | fbank → 25 Hz encoder output, default |
| `encoder_int4.mlmodelc` | INT4 (published codes and scales, unchanged) | GPU | the same encoder |
| `decoder.mlmodelc`, `joint.mlmodelc` | INT8 (published) | CPU | token and duration log-probabilities |
| `end_of_turn.mlmodelc` | FP32 | CPU | whether the speaker has finished, in some packs |
| `pack.json`, `vocab.json` | | | the pack's settings and SentencePiece pieces |

Only the encoder you ask for is downloaded. The default is `.fp16`, on the Neural Engine, which iOS apps can keep using in
the background. `.int4` runs on the GPU and needs macOS 15 / iOS 18.

## Pipeline

```
samples → Silero VAD, long silences shortened → Kaldi fbank (Accelerate)
        → encoder (fixed 15.1 s window, masked) → transducer beam search of width 4 (decoder + joint, batched)
        → text and word times
```

As in TinyASR's own runtime, silence before the first speech is cut to 1 s and pauses over 1.6 s to 1.6 s, because long
silences make the model lose words or write words nobody said. All times refer to the original audio. The VAD is
FluidAudio's `VadManager` (about 1 MB, downloaded with the model).

The model writes a word about 0.3 s after its sound. `wordTimings` corrects for that and leaves out silence, by the rules
of TinyASR's own runtime. `tokenTimings` are the uncorrected times.

Each encoder window holds 14.3 s of audio followed by 0.8 s of silence. Longer audio is cut at the last sentence end in
the window, or at its longest pause, and continued from there. The next window hears 1 s (after a sentence) or 4 s
(after a pause) of the earlier audio again, and words from that part are dropped.

## Accuracy

See [Benchmarks](../Benchmarks.md#tinyasr).

## Limits

- TinyASR's own live session also has a separate low-latency pass, which is not ported.
- To skip the VAD, pass `vad: nil` to `TinyAsrManager(models:vad:)`. Do that only for audio without long silences.
