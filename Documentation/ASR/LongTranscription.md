# Long Transcription

This document explains the Parakeet TDT long-form batch path and the quality
issues that are easy to miss when testing only short clips.

## Overview

Parakeet TDT Core ML models accept a fixed encoder window of 240,000 samples
(15 seconds at 16 kHz). Longer files are split into overlapping chunks, decoded,
and merged back into one transcript.

Most long-transcription regressions happen at chunk seams. A short benchmark can
look healthy while a longer recording still loses words, repeats fragments, or
drifts into the wrong language after several boundaries. FLEURS is useful as a
multilingual smoke test, but most FLEURS samples are short read-speech clips, so
they do not exercise repeated seam behavior very much.

## Chunk Geometry

The numbers below come from `ASRConstants` and `ChunkProcessor`. They are not
configurable at runtime — they are derived from the encoder's frame rate and
the Core ML window size — so they are the same on every device.

| Quantity | Value | Source |
|---|---|---|
| Sample rate | 16,000 Hz | `ASRConstants.sampleRate` |
| Encoder window | 240,000 samples (≈ 15.00 s) | `ASRConstants.maxModelSamples` |
| Encoder frame | 1,280 samples (80 ms) | `ASRConstants.samplesPerEncoderFrame` |
| Mel hop | 160 samples (10 ms) | `ASRConstants.melHopSize` |
| Visible chunk | ≈ 14.96 s, frame-aligned | `ChunkProcessor.chunkSamples(...)` |
| Overlap target | 2.0 s, frame-aligned, capped at `chunkSamples / 2` | `ChunkProcessor.overlapSeconds` |
| Stride | `chunkSamples − overlap`, frame-aligned | `ChunkProcessor.strideSamples(...)` |
| Minimum seam overlap | 6 encoder frames (480 ms) | `silenceAlignedChunkStarts` |

`chunkSamples` is the *visible* window decoded into transcript tokens; it is
slightly smaller than `maxModelSamples` to reserve room for either an 80 ms
mel-context prepend (default path) or a 0–7 frame acoustic warmup prefix
(no-mel paths). Visible windows are always whole numbers of encoder frames, so
chunk timestamps land on frame boundaries.

## Failure Modes

When reviewing long-form ASR output, check the transcript for:

- boundary word drops, especially short function words or one-word clauses
- duplicated words or partial BPE fragments around overlaps
- glued words (two words joined without a space) or hybrid words stitched
  from both windows' segmentation of the same seam word — `"worksks"`,
  `"automoti"`, mid-word punctuation like `"ye,ah"` (issue #683)
- subword or word order scrambled *across* a seam — subwords of two
  adjacent words interleaved (`"im Frühjahr"` → `"imüh Frjahr"`), two words
  swapped (`"Für die"` → `"die Für"`), or a word's own pieces rearranged
  (`"Punkt"` → `"Pktun"`). Fixed in PR #830 — see "Token Order Is
  Authoritative" (issue #825)
- missing clauses or full sentences after a boundary
- wrong-language insertions in otherwise single-language audio
- wrong-script bursts on multilingual v3 audio
- sentence breaks or punctuation that move far enough to change readability
- real mixed-language switches being removed or delayed
- multi-second spans of clear speech missing at a seam whose overlap region
  is low-SNR — crosstalk, applause, soft speech (issue #758)
- trailing words missing entirely when the *final* window decodes to
  all-blank on quiet recordings — ends early with high confidence and no
  error (issue #747)

Aggregate WER can hide these problems. A transcript with a good average score
may still be unusable if a seam drops a sentence or inserts a wrong-language
phrase at the wrong point.

## Current Paths

| Path | Enabled by | Scope | Purpose |
|---|---|---|---|
| Mel-context | `ASRConfig.melChunkContext = true`, CLI `--mel-context` (default for models other than v3 and tdtJa) | Batch TDT long audio | Preserves the existing 80 ms left-context behavior for non-first chunks. |
| v3 no-mel | Default for v3 (`melChunkContext = nil`); explicit via `ASRConfig.melChunkContext = false`, CLI `--no-mel-context` | Parakeet TDT v3 batch long audio | Avoids the v3 multilingual drift introduced by prepending mel context at chunk boundaries (#594), and — via silence-aligned chunk starts — the quiet-speech drops near long mid-file silence runs (#803). |
| tdtJa no-mel | Default for tdtJa (`melChunkContext = nil`); explicit via `ASRConfig.melChunkContext = false`, CLI `--no-mel-context` | Japanese TDT batch long audio | Fixed-stride chunk starts without the mel prepend, which loses text at Japanese long-form seams (#1031). |
| v3 dual-decode arbitration | `ASRConfig.dualDecodeArbitration = true` on the v3 no-mel path, CLI `--dual-decode-arbitration` | Parakeet TDT v3 no-mel batch long audio | Opt-in quality mode for files where one boundary strategy is clearly safer than another. |
| Parallel chunk workers | `ASRConfig.parallelChunkConcurrency` (default `4`, clamped to `>= 1`) | Stateless chunked batch TDT (all of the above) | Decodes independent chunks concurrently across a worker pool of cloned `AsrManager` instances. |
| Post-merge repair pass | `ASRConfig.seamGapRepair = true` (default), CLI `--no-seam-gap-repair` | Multi-chunk batch TDT (all of the above) | Re-decodes suspicious inter-token gaps with fresh seam-free windows, splicing recovered tokens in. See "Post-Merge Repair Pass". |

### Choosing between mel-context and v3 no-mel

Neither v3 path is better on every recording (#954). Both decode each window
correctly in isolation; the windows simply start in different places, and v3
can decode the same word differently depending on where its window starts. On
an English conference talk (#954), the no-mel default lost "c3" from "501c3"
in a window starting 11 s before it; `--mel-context` and that word's own
single-window decode keep it. Dual-decode arbitration did not change it.

Measured on 2026-11-01 (`main` b20d2098, v3 defaults otherwise, macOS 27):

| Audio | v3 no-mel (default) | `--mel-context` |
|---|---|---|
| Earnings-22 subset10: 10 English calls, 11.1 h, Rev verbatim references | 13.09% WER | 12.72% WER |
| FLEURS long-form: 100 clips per language joined (~25 min), 25 languages, pooled | 16.35% WER | 17.45% WER |
| FLEURS long-form, languages where mel-context is worse | | 17 of 25 (fr +4.5, lv +10.0, sl +6.1 points) |

The default stays no-mel because it is the safer choice across languages. For
English conversational or interview recordings (calls, meetings, talks), set
`ASRConfig(melChunkContext: true)` or pass `--mel-context`. Numbers, names
and short words in hesitant speech are where the two paths differ most.

The dual-decode path probes the first few non-first chunks with three strategies:

- silence-aligned boundaries without warmup
- silence-aligned boundaries with a hidden short real-audio warmup prefix
- regular fixed-stride boundaries without warmup

After the probe, the whole file commits to one strategy; probe ties go to the
warmup-free path (the content-safer default). Per-file commitment keeps the
overlap merger from stitching together adjacent chunks decoded under different
boundary rules, which was one source of mid-word artifacts and clause loss.

The choice is based on decoder confidence, emitted-token counts, and agreement
between probe paths. It is meant to decide between chunking strategies, not to
rewrite transcript text. The mechanism is language-agnostic (no text
inspection, no vocabulary/script/token filtering, no language hints).
Off by default: the wins are quality-tier rather than correctness-tier, and
the probe adds a modest constant overhead (≈1.1–1.5× depending on file
length) over the regular `melChunkContext = false` path.

## Boundary Search

`ChunkProcessor` picks the start sample of each non-first chunk by one of two
strategies, selected from `melChunkContext` and `modelVersion`:

| Mode | When | Behavior |
|---|---|---|
| `regularChunkStarts` | Default mel-context path, or non-v3 models | Fixed stride: `start_i = i × strideSamples`. Cheap, predictable, but ignores acoustic content at the seam. |
| `silenceAlignedChunkStarts` | `melChunkContext = false` *and* model version is v3 | Searches for a low-energy frame near the target boundary and starts the chunk there. |

The silence-aligned search is two-tier:

1. **Silence pass.** Within `±4 s` of the target frame, score each candidate
   frame by mean-square energy in a `±80 ms` window (`boundaryEnergyScore`).
   A candidate is accepted as "near silence" if its score is at most
   `0.05 × medianScore` over the window. Adaptive thresholds let the search
   tolerate noisy recordings without re-tuning a hardcoded absolute energy.
2. **Valley fallback.** If no near-silence candidate is found, repeat the same
   search within `±0.5 s` and accept the best candidate if it scores below
   `0.35 × medianScore`. This catches inter-word valleys when the audio has
   no real silence near the target.
3. **Speech-tail check.** If using a silence boundary would force the *next*
   forced boundary (`candidate + chunkSamples − minOverlap`) into speech,
   fall back to the original target start. This prevents pulling a boundary
   too early when doing so would dump a speech-only tail onto the following
   chunk.

The search keeps at least 6 encoder frames (480 ms) of overlap with the
previous chunk so the overlap merger always has at least a handful of
candidate tokens to align on.

### Pause-Cut Windows (encoder ladder)

With a **multifunction encoder** (`AsrModels.encoderLadder`, functions
`enc_<ms>ms` for 5.04 / 10.16 / 15 s — Phonon-2 ships one) a window shorter
than 15 s costs less Neural Engine time, so the chunker switches to a
third strategy ahead of the two above: the window *ends* at the pause the
next window starts from, with no overlap at that seam.

- **Late-pause rule** (`latestPauseCut`). Frame energies are computed once
  for the whole recording (`frameEnergySums`). Within a window's last 5 s
  the rule takes the **latest run of at least 3 consecutive quiet frames**
  (240 ms) and cuts at its midpoint; quiet is the reference engines' gate,
  RMS below `0.18 ×` the window's peak frame RMS (floor 0.004), which admits
  breath pauses rather than only dead silence. The decision is marked
  `pauseCut`, and `process` trims the previous window's `audioEnd` to it.
  Without a qualifying run the window falls back to the overlap rules above
  and keeps its full length.
- **Why latest, not quietest.** Neural Engine time is quantized in 64-frame
  tiles of the encoder's time axis (10 s = 126 frames costs 12 ms, 11–15 s
  all cost ~19 ms on an M5 Pro), so the gain comes from *fewer* windows,
  not shorter ones: packing cuts toward 15 s turned a 3600 s file from 278
  overlapping windows into ~265 pause-cut ones. A 2-frame run cut later
  still but cost 0.3 WER points (more mid-phrase cuts) and probed more
  gaps; a 5 %-of-median energy gate only matched deep silence and cut
  *earlier* (308 windows).
- **Accuracy.** Cutting at a pause removes the seam merge there entirely;
  on the 1-hour Earnings-22 file WER improved 17.20 → 16.68 % with the
  ladder path (both probe sizes below beat the overlap path). Reducing the
  overlap *without* pause alignment is the opposite trade (1.0 s → 18.9 %,
  0.5 s → 22.6 %) and is not done.
- The strategy is gated on `AsrManager.hasEncoderLadder`: a single-shape
  encoder would pay a full 15 s pass for a shortened window and only lose
  the overlap, so it keeps the two-tier search unchanged.

## Warmup Prefix vs Mel Context

Non-first chunks always include some samples from before the visible window,
but the two mechanisms behave differently:

- **Mel context** (`melContextSamples`, 1 encoder frame / 80 ms). Prepended to
  the chunk so the FastConformer encoder's depthwise convolutions have stable
  left context for the first emitted frame. The decoder is told to *skip*
  those leading frames via `contextSamples`; they do not produce tokens.
  Enabled when `ASRConfig.melChunkContext` resolves to `true` (the default
  for non-v3 models; v3 defaults to the no-mel path).
- **Warmup prefix** (`warmupPrefixSamples`, 0–7 encoder frames). Real audio
  from before the chunk start, decoded normally from frame 0; emitted tokens
  are suppressed up to the chunk start via `emitTokensAfterFrame`. Used only
  by the v3 no-mel arbitration probe (path B); the default v3 no-mel path
  keeps `warmupPrefixFrames = 0`.

`shouldUseWarmupPrefix` further gates the warmup decision when a silence
boundary is available: if there is at least 200 ms of stable quiet audio in
the 500 ms lookahead from the boundary (`rms < 0.003`), warmup is skipped —
the encoder will see real silence anyway, so there is no language-prior
drift to warm out of.

## Why This Helps

The original long-form path (PR #264) used an 80 ms mel-context prepend so
non-first chunks had stable leading encoder frames. That helps avoid
blank-boundary failures on long English audio (where the encoder otherwise
emits nothing for the first few frames of a chunk).

Issue #594 surfaced a second, opposite failure on `parakeet-tdt-0.6b-v3-coreml`
multilingual audio: the 80 ms prepend can shift the encoder's first-frame
distribution enough that the SOS-primed TDT decoder drifts back to v3's
English prior. The visible symptom is usually not random noise; it is a
plausible-looking phrase in the *wrong* language near a seam (commonly
French → English, also observed Spanish → English).

The earlier attempt to fix that — persisting decoder state across chunks and
extending the audio prefix to 2.0 s of real audio (commit `eb9c19f7`) — was
correct in isolation but incompatible with parallel chunk decoding
(`fcd80f10`, PR #507): every chunk needs to start from a fresh
`TdtDecoderState` for the worker pool to be independent. The shipped fix
keeps decoding stateless per chunk and instead removes the shifting prepend
on v3, with the no-mel path preferring silence-aligned boundaries so the
encoder sees a natural acoustic onset rather than a discontinuity. The
arbitration mode adds a short probe for cases where different boundary
strategies preserve different content; committing globally to one strategy
favors consistency over per-chunk switching.

A third interacting issue from #594 — the decoder occasionally entering a
BLANK-trap after a sentence-final token — was masked by the per-chunk SOS
reset and re-surfaced briefly under persistent state. With stateless
per-chunk decoding restored, this trap is again not reachable through
chunked transcription; long-form streaming paths still guard against it
explicitly.

## Parallel Chunk Processing

Long files are split into independent chunks that share no decoder state across
seams, so chunk decoding parallelizes cleanly. `ChunkProcessor` runs a worker
pool of cloned `AsrManager` instances and merges results in chunk-emission
order, preserving the same overlap merge logic used by the single-worker path.

| Field | Default | Notes |
|---|---|---|
| `ASRConfig.parallelChunkConcurrency` | `4` | Number of chunks decoded concurrently. Clamped to `max(1, …)`. Applies only to stateless chunked transcription paths (long-form batch TDT). |

How it works:

- `ChunkProcessor.process(using:)` reads `manager.parallelChunkConcurrency` and
  builds a worker pool via `manager.makeWorkerClone()`. Each clone reuses the
  already-loaded encoder/decoder/joint Core ML models, so no model
  re-initialization happens per worker.
- Chunks are dispatched with `ThrowingTaskGroup`. The dispatch loop reuses an
  `availableWorkers` index list so the number of in-flight tasks never exceeds
  `parallelChunkConcurrency` (backpressure).
- Each task constructs a fresh `TdtDecoderState` (stateless per-chunk
  decoding), runs `transcribeChunk` against its assigned worker, and returns a
  `TaskResult { index, tokens, workerIndex }`. Results are gathered into a
  pre-sized `chunkOutputs` array indexed by chunk order, then merged exactly
  as the serial path did.
- Streaming and real-time paths
  (`StreamingAsrManager`, `SlidingWindowAsrManager`) are unaffected: they
  remain single-decoder and cache-aware, since they depend on persistent
  decoder/encoder state across windows.

Notes for tuning:

- Default `4` was selected from device-matrix testing; benchmarks on Apple M3
  with a 1-hour file show roughly 2.2–2.8× wall-clock speedup over the serial
  path across Parakeet v2/v3 variants, with about 19–31 MiB extra resident
  memory for the additional worker clones.
- Setting `parallelChunkConcurrency = 1` is the closest configuration to the
  pre-parallel behavior and is useful for A/B-ing transcripts against older
  output. It does not bypass `ChunkProcessor`; the worker pool collapses to a
  single worker that reuses the calling `AsrManager`.
- Word timings and per-chunk decoding are unchanged by the parallel path —
  the parallelization is in chunk dispatch, not in decoder behavior, and
  transcripts and timings remain identical to the serial version for the same
  inputs.

## Overlap Merge

After each chunk decodes independently, `ChunkProcessor.mergeChunks` stitches
adjacent chunks into a single token timeline. The merger never re-runs the
decoder and never invents tokens; it only chooses which side of the overlap
each token comes from. The strategy is a four-step ladder:

1. **Disjoint shortcut.** If the left chunk's last token ends before the
   right chunk's first token begins, concatenate without merging.
2. **Contiguous time-tolerant match.** Tokens in the overlap region are
   compared with a tolerance of `overlapSeconds / 2`. `SequenceMatcher`
   finds the longest contiguous run where the same token ID appears in both
   chunks within the tolerance window; if that run is at least half of the
   overlap, the merger splices both halves around it.
3. **LCS fallback.** If no good contiguous run exists, fall back to a
   longest-common-subsequence match over the same overlap window with the
   same tolerance, then splice using each LCS pair.
4. **Midpoint fallback.** If LCS also returns nothing, split at the midpoint
   of the overlap (`mergeByMidpoint`): keep left-chunk tokens before the
   midpoint and right-chunk tokens after it.

The matcher uses *token ID + frame-time tolerance* rather than text — so it
cannot collapse two different words that happen to share a substring, and it
is robust to small per-chunk timestamp jitter. The contiguous-match path
preserves order strictly; LCS is only entered when adjacent chunks disagree
enough that a contiguous run would be dishonest.

### Token Order Is Authoritative

Each merge step produces tokens in linear text order (left prefix, spliced
seam, right suffix), and `convertTokensToText` builds the transcript by
joining tokens in that array order. The merged order — not the frame
timestamps — is the source of truth for the text.

Frame timestamps are therefore **clamped monotonic, never sorted**
(`enforceMonotonicTimestamps`). A timestamp sort is unsafe as a final pass
because the key is both coarse and non-monotonic across a seam:

- TDT emits several tokens per 80 ms encoder frame, so many tokens share a
  timestamp; sorting on ties can reorder same-frame subwords.
- The two overlapping windows number frames from different global offsets
  (plus mel-context / warmup adjustments), so a token that linearly *follows*
  another can carry a numerically *smaller* timestamp. Sorting then pulls it
  ahead, interleaving subwords from the two windows.

Re-sorting the merged stream by timestamp produced the seam scrambles in
issue #825 (`"im Frühjahr"` → `"imüh Frjahr"`, `"Für die"` → `"die Für"`,
`"Punkt"` → `"Pktun"`) — it discarded the order the splice logic below had
carefully constructed. The clamp instead only raises any backward-stepping
timestamp to the running maximum, leaving token order untouched while keeping
the sequence non-decreasing for word timing, `collapseSeamWordDuplicates`,
and the post-merge repair pass (PR #830).

### Case-Folded Matching and Seam Word Duplicates

A window that begins mid-sentence biases the decoder to capitalize its first
word as a false sentence start. Exact-token-ID matching cannot align
`Meeting` with the previous window's `meeting`, which left duplicated,
mis-cased words at seams — `…the meeting Meeting was…` (issue #706). Two
merge-level fixes (PR #708, shared with the Unified path):

- **Case-folded overlap matching** — `caseVariantCanonicalIds` maps case-only
  token twins to one canonical ID so `tokenIdsMatch` aligns them at the
  seam; the word collapses to the left window's contextually correct casing.
  The all-lower-case variant is chosen as the canonical ID so the collapse
  can tell which copy of a seam duplicate to keep (the lower-cased one has
  real left context); only IDs with a genuine case twin enter the map, so
  exact-ID matching is unchanged for every other token.
- **`collapseSeamWordDuplicates`** — reconstructs SentencePiece *words* from
  the token stream and drops an adjacent case-only duplicate inside the
  overlap window. Word-level reconstruction matters for small subword
  vocabularies where a whole word spans several tokens. Genuine repeats
  ("that that"), same-case duplicates, and real sentence boundaries
  ("…thank you. You said…") are left untouched.

Silence-aligned chunk starts were prototyped for this artifact class and
dropped: on the 15 s offline encoder they measured as a ~1 WER point
regression (Earnings-22 long-form) with no artifact benefit — the fix
belongs in the merge, not the chunk grid.

### Word-Boundary Splice Repair

Matching alone does not make the *splice points* safe: the two windows
tokenize the same seam audio independently, and the right window often
segments its first word differently (frequently without the SentencePiece
`▁` word-start prefix, since for that decoder the word is utterance-initial).
Splicing a continuation piece from the right stream directly after a left
token decodes as a glued or hybrid word — `"work" + "ks"` → `"worksks"`
(issue #683).

To prevent this, `mergeChunks` derives a set of *splice-safe* token IDs from
the model vocabulary once per merge pass: pieces with a `▁`/space prefix or
punctuation-only pieces. Splices are then repaired at word granularity:

- **`mergeUsingMatches`** — when the post-match tail of the right stream
  starts with a continuation piece, the merger adopts the right window's
  segmentation of the entire seam word (the left chunk is typically the one
  cut mid-word). Only when the right stream itself begins mid-word — the
  construction that produced glued words — does the left window keep the
  seam word, with the right stream resuming at its next word-initial piece.
- **`mergeByMidpoint`** — the time cutoff is adjusted so the left stream
  finishes the word it started, and orphaned continuation pieces (whose
  word-initial piece was trimmed away) are dropped from the right stream's
  head.

The repair inspects only the tokenizer's own word-boundary marker, never
transcript text, so it is language-agnostic for scripts that mark word
starts. The guard is off for unspaced scripts (`tdtJa`): no piece is
word-initial there, so it would treat every piece as a mid-word continuation
and drop tokens up to the next punctuation mark. Without a vocabulary the
merge is byte-for-byte unchanged.

A follow-up (PR #759) closed three residual *drop* paths in these repairs,
where a seam with no splice-safe token available could silently discard
content instead of gluing it:

- the `mergeUsingMatches` tail fallback now appends the remaining
  continuation pieces when no word-initial resume point exists — a possible
  glue is strictly better than a lost word;
- `popSeamWord` no longer caps the seam-word scan at 12 pieces (the cap
  false-negatived on long agglutinative/Cyrillic BPE words, forcing the
  drop path above);
- the `mergeByMidpoint` right-scan no longer discards the entire right
  window when no safe token exists past the cutoff.

The rule those three share: **a seam may produce a glued word in the worst
case, but it must never delete real content.**

### Seam Timing

Token timestamps are emission frames, and they are not equally reliable
across the window. Decoding the same audio at many window positions and
comparing each word against the decodes that heard it mid-window:

| Position in a 14.88 s window | Start bias | End bias | Words off by > 160 ms |
|---|---|---|---|
| 0.5 s – 13 s | within ±20 ms | within ±20 ms | 0–2 % |
| 13 s – 14 s | ≈ −50 ms | ≈ −100 ms | 5–7 % |
| last ≈ 0.9 s | ≈ −190 ms | ≈ −300 ms | ≈ 55 % |

The first 0.5 s runs slightly late (≈ +70 to +100 ms); the last ≈ 1.4 s runs
early, and word *ends* suffer most because the decoder is running out of
right context. The curve was the same on English read speech, an English
conference talk, and a German interview.

The overlap exists so that each seam token is decoded twice, once in each
position — but the matched-token merge kept the left window's copy, timing
included, so the transcript carried the tail timings and discarded the good
ones. A word at the end of one window followed by a word from the next then
shows a gap that is not in the audio (`actually` 27.20–27.44, `go?` 28.16,
where the speech is continuous).

`mergeUsingMatches` now takes a matched token's `timestamp` and `duration`
from the right window when that copy is at least
`seamTimingHeadGuardFrames` (6 frames, 480 ms) past the right window's
*decode start* — the frame its decoder began at, warm-up prefix included,
since that is where the head bias begins — or, inside the guard, when the
right copy is farther from its window's head than the left copy is from its
window's end. The second clause is what a silence-aligned seam with only the
6-frame minimum overlap relies on: every right copy there is inside the
guard, and the rule still picks the copy decoded farther from an edge. The
token's identity — piece, casing, confidence — still comes from the left
window, which had real left context (see "Case-Folded Matching"). No audio
is re-decoded: both copies already exist.

Unmatched tokens between two matches move with the match before them (the
left-sourced ones by that match's delta) and are held between their two
neighbours, so the seam stays monotonic on its own; without this the clamp
in `enforceMonotonicTimestamps` would flatten such a token onto the previous
match, leaving a zero-length word and a wrong `gapStart` for the repair pass.

The rule runs on every path that merges windows: the TDT batch path, the
dual-decode arbitration path (`--dual-decode-arbitration`), and the Unified
offline batch path (`UnifiedConfig.seamTimingRealignment`). `mergeChunks`
takes the seam's windows as a required argument, so a caller that does not
realign says so with `nil` rather than by omission.

| Field | Default | Notes |
|---|---|---|
| `ASRConfig.seamTimingRealignment` | `true` | CLI: `--no-seam-timing-realignment` reproduces the previous timings exactly. |
| `UnifiedConfig.seamTimingRealignment` | `true` | Same rule on the Unified offline path; the bias there has not been measured separately. |

Measured on this branch (v0.17.7 base) on seam-tail words, against the
mid-window reference, on both long-form paths. "Interior" is every other
word under the same rule and is the floor the seam words are being brought
down to:

| Recording | Path | End off by > 160 ms, before | after | Interior words |
|---|---|---|---|---|
| English read speech (85 s, 6 seams) | v3 default (no mel, silence-aligned) | 50 % | 15 % | 3 % |
| | `--mel-context` (fixed 2 s overlap) | 50 % | 5 % | 4 % |
| English interview (304 s, 23 seams) | v3 default | 16 % | 10 % | 6 % |
| | `--mel-context` | 33 % | 10 % | 5 % |

Word starts move the same way (read speech, mel context: 18 % → 10 %;
interview: 23 % → 6 %). The v3 default path starts from a smaller bias on
conversational speech because its silence-aligned seams already fall at
pauses, where the tail has less to get wrong.

Limits:

- The rule does not touch token identity, but later passes read timestamps
  (`enforceMonotonicTimestamps`, `collapseSeamWordDuplicates`, the repair
  pass), so text can change at a seam. In the recordings above it removed
  one duplicated seam word (`along along`) on the read speech; the
  interview text was identical on both paths.
- The `mergeByMidpoint` fallback (too few tokens in the overlap to match)
  keeps its existing behavior.
- Gaps that open *inside* a window are a different failure and are not
  addressed here.

## End-Aligned Final Window (issue #747)

On quiet long-form audio the **final** window used to decode to all-blank
even though its audio held clear speech: a short trailing chunk was
zero-padded up to the model window, so the encoder saw a frame distribution
dominated by digital silence — on speech that is already near the noise
floor (the #747 reproducer peaks below 2 % FS), that was enough to push
every emission to blank. The transcript ended several words early with high
confidence and no error.

The fix is structural, not a repair: the final chunk **fills its window
backwards with real audio instead of zeros**
(`ChunkProcessor.lastChunkWarmupSamples`). The backfilled prefix rides the
existing warmup mechanics — decoded from frame 0, tokens before the
original chunk-start frame suppressed — so the emitted coverage, and
therefore the merge overlap with the previous chunk, is byte-identical to
the old layout. The model simply never sees a degenerate window. The
prepend also gives the final chunk real left acoustic context, replacing
the 80 ms mel-context prepend on that window.

The window ends at the **last speech-bearing frame**
(`speechEndSamples()`: EOF minus the trailing run of frames with RMS below
`speechRmsFloor`), not at EOF. Recordings often end in operator silence or
digital zeros, and the degenerate-decode pathology is not specific to
*padding*: a window that ends in an extended dead-silence run decodes
degenerately even when the silence is recorded. Measured on an Earnings-22
call whose recording ends with ~3 s of digital zeros: the 12 s-speech
window decoded perfectly alone, lost its first half with 1 s of the silent
tail appended, and decoded to **empty** with all 3 s — while the same
window trimmed to the last speech frame recovers everything, including the
"you may now disconnect" closer that the EOF-aligned window dropped.
Nothing transcribable is excluded: the trim threshold is the same
below-any-real-speech floor the repair gate uses. A final chunk whose
remaining audio is entirely sub-floor is skipped outright.

Ending short of EOF does not make it an interior window: the window whose
default span reaches EOF is the last one (`isFinalWindow`), decodes with
the last-window pending-token flush, and ends the plan. Until issue #1270
the planner tested the backfilled span against EOF instead, so audio ending
in digital zeros (system audio between turns) planned the window that ends
the speech as an interior one, with no quiet tail for the interior flush
(next section) to find, and the final sentence lost its mark. Measured on
75 multi-window clips with 0.1–3 s of zeros appended, texts ending with no
mark went from 13–18 to 2–5 per tail length on v3 and from 22–31 to 3–4 on
Ultra, the level of the same clips without a tail. The window keeps its
audio: its span ends on the frame grid just past the speech end, a full
window. Cutting it at the speech end itself, a partial frame shorter,
flipped one window into an all-caps decode.

Files shorter than one window are unaffected: they are the whole-file
single-chunk decode, where padding is unavoidable (and harmless — the
window is the file).

The backfill requires prefix suppression (`emitTokensAfterGlobalFrame`),
which only the V3 decoder implements — v3 and tdtJa models get the
end-aligned window; v2/tdtCtc110m keep the zero-padded layout
(`supportsSuppressedPrefix`).

## Pending-Token Flush on Pause-Ending Windows (issue #1110)

The TDT model emits a sentence-final mark late: not with the word it
closes but at the next speech onset, or at the end of the audio. Measured
on English narration, the mark sits a median 0.32 s after its word and up
to 3.3 s after it, always just before the next piece. Inside a window that
is harmless. At a window boundary it loses the mark: a window that ends in
the pause after a sentence never reaches the next onset, so the mark is
still pending when its frames run out, and the next window starts past
the sentence with nothing to attach a mark to. The transcript reads
`…let me just go into one here So this is a classic…` — the same loss on
both long-form paths and on every V3-family model.

`TdtDecoderV3` already handles the end-of-audio case: the **last** window's
decode ends with a flush that runs a few extra decoder steps at the final
frames and emits whatever the model was holding. The fix extends that flush
to an interior window **whose tail is a pause** (`flushesPendingTokens` /
`hasQuietTail`): the last six encoder frames (0.48 s) all below the
recording's adaptive speech threshold. Windows that end mid-speech do not
flush. Measured without that gate, the flushed pieces land in the overlap,
where a new match moves the splice and the gap rule (longer side wins)
changes which window's words survive: on a 36-minute interview, three
periods gained and one word lost plus two word-choice flips at mid-speech
seams. With the gate the same file changes only by the periods. The gate
is strict about the last frames too: allowing a frame or two of the next
onset at the very end recovered one more period on that interview but also
admitted a window ending in soft trailing speech on a quiet narration
(0.001–0.003 RMS against a 0.0046 gate), which moved a splice.

The flushed mark carries the window's last frame as its timestamp, as a
late in-window mark already does, so the closing word's span runs to the
window end. A flushed piece at the window's last frame survives only when
the right window has nothing before the left window ends — the pause — and
is dropped whenever the right window heard the same stretch
(`FlushedSeamTokenTests`). The flush is V3-family only; `TdtDecoderV2` has
none.

An interior window's flush emits only what the pause left pending: a
mark, or a piece that ends the word in progress
(`TdtDecoderV3.interiorFlushKeeps`). It stops at the first piece that
starts a new word, which has no audio under it at the window's last
frame: on the same MUSAN run, the second-to-last window of a recording ran
on past the end-aligned final window into digital silence and flushed
`▁n ine`, so the transcript ended `Ginger Cucolo nine`. The last window's
flush is unchanged.

Two merge rules limit what a flushed mark can cost the right window
(`mergeChunks` / `joinAtPause`). A mark has no extent in the
audio, but stamped at the last frame it can reach past the right window's
first token, which turned a plain join into a midpoint split: a 50-file
MUSAN run (v3, mel context) lost a word whose onset sat on that frame
(`Vakot Vihekhmi` → `Vakot.`) and both copies of a period the right window
had emitted itself (`amor. End` → `amor End`). So trailing marks that
reach past the right window's first token are dropped and the windows
join, provided the right window's first word starts at least the
matcher's tolerance (half the overlap) after the left window's last word.
Inside that tolerance it may be the same audio heard by both windows —
their timestamps drift by a few hundred ms — and joining there doubles a
word (`in Is dat`, `frío El frío`), so the seam merges as before. And when
two windows in a row close the same pause with the same mark, which
happens once both of them flush (`tadamine..`), the join keeps one. That
also removes the `..` main already produced at a few seams.

What it does not recover: a window that ends less than 0.48 s after the
word (the mark may still be pending, but the tail is too short to tell a
pause from an inter-word gap); a window that ends a frame or two into the
next onset (one such seam on the interview above); and the cases where the
model declines to close the sentence at an audio end that is seconds past
the word — v3 on one narration seam kept `here` open with a 2 s tail where
ultra closed it.

## Streaming Windows (issues #855, #897)

`SlidingWindowAsrManager` decodes overlapping windows (`[left 2 s | chunk |
right 2 s]`, so consecutive windows share 4 s of audio). Every window after
the first is decoded **from frame 0 on a fresh decoder state**
(`TdtDecoderState.make`, exactly as the batch chunker does for every chunk)
with an emission cutoff (`AsrManager.redecodePlan`): tokens for audio the
previous windows already emitted are suppressed at the source, minus a
5-frame jitter margin that dedup strips.

The original design entered each non-final window mid-way with the *carried*
decoder state so the overlap was not re-emitted. That entry is not safe
anywhere, and the failures are silent:

- **Blank-out after a sentence-final token.** The carried state, having
  already consumed the overlap, re-walks it and — typically right after a
  `.` — emits blanks at 0.98 confidence across the rest of the window. On a
  real recording at a 7 s chunk, window 2 emitted `s.` and then nothing for
  10 s of clear speech (`can you do me a favor and validate your findings
  with codex` lost); at 6 s and 8 s different spans of the same clip went
  missing. The short final flush window showed the same pathology first
  (#855, PR #861), and the fresh-state re-decode fixed it there (#895);
  entering *after* the overlap with the carried state instead of re-walking
  it does not help — the blank-out follows the next `.` just the same.
- **Re-segmented overlap duplicates.** When the re-walk did not stall, it
  re-emitted the overlap with a different segmentation that ID-based dedup
  cannot match (`environment.` → `air environment`), so both survived.

Two rules make the fresh-state re-decode safe:

- **Fresh decoder state.** Re-walking the overlap with the carried state is
  the failure above; a fresh state has the previous right context plus this
  window's left context (4 s) to re-establish itself before the cutoff.
- **Suppression, not dedup, handles the overlap.** A token-dense overlap can
  exceed dedup's bounded search; suppressing at the source keeps dedup's job
  to the jitter margin. For that reason the re-decode path also passes dedup a
  tolerance of twice the jitter margin (10 frames) instead of the legacy 2 s:
  with 2 s, a word repeated within 2 s of the seam (`the old code and the net
  new code`) matched its earlier copy and the bounded substring matcher chopped
  the whole re-decoded prefix.

**Seam reconciliation (#897).** The previous window's last word may be a
fragment cut by the window edge (`and an` for `and analyzing`), which dedup
can never repair: the fragment never equals the full word, a re-emitted single
token is below the substring matcher's two-token minimum, and a punctuation
token the decoder attaches at its emission start blocks the suffix–prefix
match. So the cutoff anchors at the previous window's *last word start*
(`lastWordStartFrame`), the window re-decodes that word in full, and
`AsrManager.reconcileFinalWindowSeam` retires the previous last word from the
accumulated tokens and text (`droppedPreviousTokens`) while stripping the
re-decode's seam artifacts: punctuation emitted at or before that word's
frame, and tokens duplicating a kept previous token inside the jitter region.
Clip 03 of the fixtures pins it: `code and an, and analyzing` → `code and
analyzing`, matching batch.

Two refinements the end-aligned window made necessary: the re-decode can
re-emit the word *before* the previous last word inside the jitter margin, so
re-emitted earlier words are consumed as whole words before the retire
decision; and the re-decode's copy of the last word can drift past the margin
(`out`@247 re-emitted at 253), so the same-word test compares word starts
within the duplicate tolerance. A genuine fast repetition inside that
tolerance (`go go again`) is told apart by evidence: the decoder reports the
tokens it consumed but suppressed before the cutoff, and when the previous
word is among them at its own frame, the visible copy is a second word and
stays. With vocabulary boosting the transcript text may hold a replacement
for the retired word rather than its raw token text, so the manager tracks
the rendered form of each window's last word and retires that.

**Unspaced scripts (#1118).** `tdtJa` emits a word-start piece only where a
window's decode begins, so the word rules above read the whole previous window
as its last word and retired it: 9 of 12 seams on a 142 s file, 68% of the
characters lost. For `tdtJa` the re-decoded unit is a time span instead: the
previous window's tokens within 1 s of its last token (`unspacedTailStart`),
where the decoder guesses at the window edge ("理解します。" ahead of
"スペイン語を…"). `reconcileUnspacedSeam` replaces that tail when the re-decode
emits inside it and reaches past it, and otherwise keeps it and drops the
re-decode's copy. The tail stays inside the previous window and never starts
within the new window's first second. Dedup matches runs of two or more
tokens, so a single re-emitted copy of the last kept token (`植植物`) is dropped
after it (`isUnspacedJitterCopy`); an equal character further back is the
re-decode's own (`多いといわれ`). No `tdtJa` window counts as opening mid-word,
and window texts join without a separator, since a seam can fall mid-sentence.
On the two FLEURS `ja_jp` files from the issue (142 s / 180 s) streaming CER
goes 67.4% / 38.7% → 3.4% / 6.4% (batch: 4.8% / 7.3%), and the 25 single clips
4.4% → 4.2%.

**Re-heard kept tokens (#1139).** The re-decode emits from 5 frames ahead of the
replaced tail, so it can also re-emit the last one or two kept tokens, often
segmented its own way: `心 的な` over a kept `心 的` read "自己中心的心的な", and
`的な` over a kept `的 で` read "自己中心的で的な". Dedup matches neither (a single
token, then a different id). `unspacedKeptCopyCount` drops the re-decode's leading
tokens that start inside a kept token — from 5 frames before it through the next
previous token's frame, where a merged `的な` often lands — and begin with the same
character, in order and once per kept token, so the second `こ` of `ここ` stays.
A token that begins like the retired token after it and is at least as close to it
is that token's early re-emission and stays (`でき` after a kept `で`). The
single-token jitter copies above are its special case.

**End-aligned final window.** A short final flush window (a 16.9 s clip at
an 8 s chunk leaves 0.9 s of new audio behind 2 s of left context) yields
nothing from a fresh state, dropping the last words — the dominant remaining
loss on long LibriSpeech files. The final window is therefore end-aligned to
span a full chunk plus the left context (`finalWindowStart`), the sample
buffer keeps that much audio behind the next window center, and the re-decode
cutoff suppresses what previous windows already emitted, as the batch path
does since #747.

Regression fixtures: `Tests/FluidAudioTests/ASR/Parakeet/SlidingWindow/Fixtures`
(three real recordings, cleared for release by the speaker), exercised by
`SlidingWindowFinalWindowRegressionTests` whenever the v3 models are cached.

## Empty-Window Recovery (issue #909)

Parakeet TDT v3 has input cuts on which it emits nothing: the joint predicts
blank at every frame from a fresh state, for 11–13 s of clear read speech.
It reproduces in batch on the exact span (`121-123859-0002` 0–13.0 s empty,
0–12.9 s and 0–14.0 s correct), flips with tenths of a second of length, and
the fp16 MLX port of the same checkpoint blanks on the same cuts — so this is
the model, not CoreML quantization. The output is on a knife edge with
respect to the length inputs: the mel normalization moves by about 1 %
between a 12 s and a 13 s input, and that is enough to flip the whole
sequence.

`AsrManager.executeMLInferenceWithTimings` (every decode path: single-shot,
batch chunks, streaming windows) therefore recovers an empty decode of a
window that carries speech (≥ 2 s, RMS ≥ −50 dBFS) by re-running with a
different length declaration, from a copy of the decoder state the first
attempt started from, and keeps the first non-empty result:

1. `.encoderFull` — `mel_length` set to the padded frame count, so the
   encoder treats the zero padding as valid audio (the decoder still stops
   at the real frames);
2. `.preprocessorFull` — `audio_length` set to the padded length, which
   also changes the mel normalization;
3. `.trimmedTail` — the audio declared 0.2 s shorter; the last resort, at
   the price of the final 0.2 s, which the next window's overlap covers
   everywhere but at the very end of the stream.

Each policy flips cuts the others do not; the ladder recovers ten of the
eleven reproduced spans. A good window is never touched: the ladder runs
only when the first decode produced nothing at all — not even tokens
suppressed before a streaming re-decode cutoff, which mean the window
decoded fine and its new audio was silent — at the cost of one extra
preprocessor + encoder + decoder pass per step. The energy gate is a
non-silence test, not a speech test, so a recovered hypothesis replaces the
empty decode only when it is credible (at least two tokens at a mean
confidence of 0.7; genuine recoveries score about 0.9). Every suspicious
window gets the whole ladder: a reduced ladder would lose for good a
one-off cut that only a later policy flips (the next window's overlap
covers only part of it, and single-shot decoding has no later chance), and
nothing cheaper than the model itself tells speech from music or noise
here. Music and noise decode to nothing on every window and pass the
energy gate, so non-speech audio pays the full ladder per window. Measured
on 30 s of MUSAN music on an M5 Pro, net of model load: batch 0.0 s → 0.5 s,
streaming at the default chunk 0.4 s → 1.0 s — still tens of times faster
than real time.
The recovery is enabled for `parakeet-tdt-0.6b-v3`, the model it was
demonstrated on.

## Post-Merge Repair Pass

Every fix in the earlier sections operates on tokens that *exist* in at
least one chunk's stream. One failure class survives all of them because
the dropped content never decodes into either chunk: the decoder itself
emits blank for audible speech at a seam. It leaves no error and high
confidence — the transcript simply has a hole. After the merge,
`ChunkProcessor` re-decodes the suspect audio with a fresh window in which
the seam does not exist (issue #758).

| Field | Default | Notes |
|---|---|---|
| `ASRConfig.seamGapRepair` | `true` | Gates the pass. CLI: `--no-seam-gap-repair` for A/B measurement. |
| `ASRConfig.seamGapRepairMinGapSeconds` | `0.5` (clamped to `>= 0.5`) | Minimum inter-word gap worth probing. CLI: `--seam-gap-min <seconds>`. |

The pass runs only for multi-chunk files (`chunkCount > 1`); a
single-window clip is never repaired.

### Seam-Gap Repair (issue #758, PR #761)

The merger can deterministically drop multi-second spans of clearly audible
speech at a seam when the overlap region is low-SNR (crosstalk, applause,
soft speech). Which seams fail depends on decoder state and shifts with
model recompilation — the same file drops *different* spans after an
e5rt/ANE recompile — so no chunk-layout or config change fixes the class
(`melChunkContext` relocates the failures rather than eliminating them).

`repairSeamGaps` walks inter-token gaps longer than the threshold whose
audio carries speech-level energy and re-decodes each with a single fresh
window:

- **Placement matters.** The probe window is the gap plus 0.8 s either
  side (`seamGapShortWindowPadSeconds`), padded to the model window by the
  encoder: the dropped phrase needs its immediate neighbours as context and
  nothing else. A full-length window cold-started at the gap, or centred on
  it, replays the same history as the original chunk and re-drops the same
  phrase; measured on Italian and German oral history the two full-length
  placements added only fragments ("S", "L", "papà não, não") on top of
  what the short window recovers. They remain as fallbacks for gaps of
  1.5 s and more (`seamGapFullWindowMinGapSeconds`), the multi-second
  seam-drop class the pass was built for and validated on, in the original
  order: cold-start **at the gap** (the decoder cold-starts directly on
  the dropped speech), then gap-centred.
- **Retry windows.** Whether a window decodes a span or blanks it turns on
  the exact cut (#909). A gap of 1.5 s or more that every placement above
  leaves empty is tried again with 0.24 s and 1.04 s either side
  (`seamGapRetryPadSeconds`). In #1250 a 14.8 s span was blank at 0, 0.4,
  0.56 and 0.8 s of padding and decoded in full at 0.24 and 1.04 s.
- **File edges.** On the v3 family the span before the first word (#1056)
  and the one after the last (#1250) are gaps too. The trailing span ends
  at the last speech-bearing frame (`speechEndSamples()`), and its windows
  start just before it, with one more over its last half window when the
  span is longer than the model window (`trailingGapProbePlacements`).
- A gap inside a word — between the pieces of "1929" spoken as "mille
  novecento … ventinove", or before a lone apostrophe — is skipped: there
  is nothing to splice there. A punctuation mark that trails by 1.5 s or
  more is not part of the word before it; it closed a phrase that was
  dropped (`"night." … ","`, #1250). That gap is probed, and the mark then
  closes the recovered run (`canSpliceBefore`).
- Without word boundaries (`tdtJa`'s unspaced vocabulary) a gap inside a
  word can't be told apart, and the short-window probes spliced re-heard
  neighbour text back in ("モデルモデル"). Those vocabularies probe only gaps
  of 1.5 s or more, whatever `seamGapRepairMinGapSeconds` says (#1031).
- Only words inside the gap are spliced in (`spliceCandidate`), starting at
  a word-initial piece (same rule as the seam merge, #683; except `tdtJa`,
  where the guard is off). A word the gap end cuts through ("Dicev" |
  "ano") is completed from the window's continuation pieces, clamped so it
  still sorts before the token after the gap; an apostrophe between a word
  start and a continuation piece ("l" "'" "in…") is part of the word. A
  completion that runs on past the gap end is the probe hearing the tail
  word's audio as a different word ("nasceamo" against "parliamo") and is
  dropped.
- Edge dedupe compares whole words (`neighborWord`), punctuation-, case-
  and diacritic-insensitively ("è" against "E'"), within 6 frames
  (0.48 s); anything starting within 2 frames of a bordering word is that
  word re-heard whatever its text ("Meu" for "Mio"). Genuine stutters
  ("I I") sit beyond the tolerance.
- A splice is accepted when the **median** token confidence is ≥ 0.7
  (`seamGapMinMedianConfidence`). Re-decoding noise hallucinates at
  0.1–0.5 across the run; genuine speech decodes at 0.6–1.0 with the odd
  weak function word ("a" at 0.38 inside "Are you ready? Just a little
  bit."), which a per-token floor would throw away whole.
- The scan iterates (max 3 rounds) so a partial recovery's residual gap
  gets its own probe; a probed-gap memo prevents re-probing silent pauses.
  The memo holds both ends of a gap: when a probe recovers only the back
  half, the front keeps its start but has a new end, and is probed again
  (#1250).
  The probe budget (`maxSeamGapRepairs`) scales with the audio — 12 per
  minute, at least 32 — since gap-heavy speech (Italian oral history: ~8
  speech-bearing gaps per minute) legitimately needs far more than a flat
  32 per file, and residual-gap iteration needs headroom beyond that.
- Genuine silence yields no in-gap tokens by construction and is left
  untouched.
- **Probes run across the worker pool.** The probes of a round are
  independent (each reads the round's starting token stream), so they are
  collected first and decoded on every worker (`recoverSeamGap`), then
  applied in gap order. On a 1-hour file this took the pass from 1.9 s to
  0.75 s with a byte-identical transcript.
- **Progress.** `AsrManager.setRepairHandler` reports each round's gap count
  before its first probe, then every finished gap. The window handler and
  `transcriptionProgressStream` cover the windows only, and on a recording
  with many pauses the pass can take longer than they do.
- **Probe window with an encoder ladder.** When the model has one, the probe
  runs on the ladder's *smallest* function (5.04 s for Phonon-2) rather
  than a full 15 s window: the splice keeps in-gap tokens only and a
  residual gap gets its own probe in the next round, so the short window
  recovers as much at a third of the encoder time (1-hour file: 5.53 s vs
  5.79 s, WER 16.68 vs 16.59 %). A window sized to each gap plus 2 s of
  context was tried and lost on both counts (5.75 s, 16.90 %).

### Adaptive Speech-Energy Gate

The pass gates probes on a per-frame RMS speech test
(`speechLikeSeconds`). The original gate was a fixed threshold (0.008),
which is structurally dead for quiet recordings: the #747 reproducer peaks
below 2% FS with tail-speech RMS around 0.001–0.003 — a gate tuned on
normal levels can never fire on quiet gaps. The threshold adapts
to the recording's own level:

```
threshold = min(0.008, max(0.0005, p75FrameRms × 0.3))
```

where `p75FrameRms` is the 75th-percentile per-frame RMS over the whole
file (robust to long pauses dominating the median), computed once per
transcription. Frames of exact digital silence are excluded from the
percentile: an all-zero frame is *no recording* (muted spans, inserted
gaps — real capture always carries dither/room tone), and counting them
drags the percentile to zero on silence-heavy files, collapsing the gate
to its floor. Quiet-but-nonzero frames stay in — excluding them would need
a silence threshold, which is the very thing being derived. A fully
digital-silent file falls back to the ceiling. Normal-level speech
clamps to the previous 0.008 ceiling — behavior there is unchanged — while
quiet recordings scale down to a floor that still excludes dither and
digital silence. A room-tone-only gap can trigger a probe that
recovers nothing; the cost is one wasted window decode and the stream is
unchanged.

The constants live on `ChunkProcessor` (`speechRms*`):

| Constant | Value | ≈ dBFS | Why this value |
|---|---|---|---|
| `speechRmsCeiling` | `0.008` | −42 | The pre-adaptive fixed gate, tuned on normal-level recordings. Clamping to it keeps every file loud enough to reach it byte-identical to the pre-#747 behavior (verified: 20-file LibriSpeech test-clean matches stock). The adaptive terms can only *lower* the bar, never raise it. |
| `speechRmsReferenceScale` | `0.3` | −10.5 below reference | Speech's internal dynamic range: trailing syllables, fricatives, and sentence-final decay sit ~6–12 dB below the voiced-vowel level the reference lands on, while noise floors sit 20–40 dB below it. 0.3 parks the gate in the valley between the two — low enough to admit a fading last word, high enough that room tone never passes. |
| `speechRmsFloor` | `0.0005` | −66 | Bounds the mostly-silence failure mode where the percentile itself lands on noise and `reference × scale` collapses toward zero. Sits above 16-bit dither/quantization (RMS ~1e-5–1e-4) and quiet room tone (< 3e-4), and below the quietest validated speech (#747 reproducer tail, RMS ≈ 0.001 — 2× headroom, the tightest margin in the formula). |
| `speechRmsReferencePercentile` | `0.75` | — | p50 lands on silence whenever pauses fill over half the file; p90+ converges on the max and is skewed by plosives, clicks, and clipping. p75 is the highest transient-robust percentile, assuming speech fills ≥ 25 % of the *recorded* (non-digital-zero) frames. |

None of these were swept over a corpus; they are dB-scale engineering
estimates validated by regression (reproducer recovers byte-exact,
normal-level corpus unchanged, clamp boundaries pinned by unit tests). The
design bet is that the clamp structure makes a wrong constant fail
*conservative*: the worst case is the repair not firing (pre-#747
behavior), never a new false positive on audio that already worked.
Crossover for reference: a file clamps to the ceiling once its p75 frame
RMS exceeds `0.008 / 0.3 ≈ 0.027`.

### Cost and Known Limitations

- Probes are extra window decodes: ~25–30 on a 30-minute applause-heavy
  conference file (~20% over baseline), near zero on clean audio.
- Seam **garbles** ("language in" → "languag ines") leave no token gap and
  are invisible to the pass — they need a fix in the merger itself. The
  *order-inversion* subclass of this (subwords/words reordered across a seam,
  issue #825) is fixed in the merger by keeping token order authoritative
  instead of re-sorting by timestamp (PR #830, see "Token Order Is
  Authoritative"). Garbles from the two windows tokenizing the same audio
  *differently* at the splice are a separate, still-open case.
- Edge re-hearings with different tokenization can occasionally duplicate a
  boundary word (~1 per 15–20 min of dense conference speech) — the same
  artifact class and rate the merger already produces. Deliberately not
  deduped harder: genuine stutters sit at the same time separations, so a
  wider net would delete real speech.
- The adaptive gate's reference level is whole-file: a loud-body recording
  with a quiet gap clamps to the ceiling, so that gap is gated as if the
  whole file were loud. A gap-local reference window would close this.
- The dead-silence-at-window-end pathology also afflicts **mid-file**
  windows on the mel-context path (issue #803; observed: a LibriVox
  recording whose quiet outro credit falls in such a window loses it).
  Snapping window ends to the last speech-bearing frame was tried twice and
  reverted both times — the failing window decodes all-blank even when
  trimmed and backfilled to end in speech, because the trigger is
  fixed-stride window *starts* landing mid-word on quiet speech, not the
  trailing silence. The v3 no-mel path's silence-aligned starts avoid the
  class (validated on the LibriVox case), which is why v3 now defaults to
  no-mel; the mel-context path retains the limitation.
- A sentence-final mark pending at a window that ends less than 0.48 s
  after its word is still lost (issue #1110's flush only runs on a tail
  long enough to be a pause); the pause-ending case is handled.
- Repair validation corpora are English conference and quiet dictation
  audio; multilingual and music-heavy content is less exercised.

## Streaming Threshold for Large Files

`ASRConfig` also exposes two knobs that are not about chunk boundary quality
but about memory pressure on very long files:

| Field | Default | Notes |
|---|---|---|
| `ASRConfig.streamingEnabled` | `true` | When `true`, files larger than `streamingThreshold` are read incrementally from disk by the chunked path instead of being loaded entirely into memory. |
| `ASRConfig.streamingThreshold` | `480_000` samples (≈ 30 s at 16 kHz) | Threshold above which `streamingEnabled` actually kicks in. Below this, the file is held in a single `[Float]` buffer. |

This pair affects which `AudioSampleSource` `ChunkProcessor` is constructed
with; it does not change chunk geometry or boundary search. For files
significantly longer than the threshold (an hour of audio is ≈ 57.6 M
samples) the streaming path is the difference between a few hundred MiB of
peak resident memory and a few hundred KiB. Both knobs are orthogonal to
`parallelChunkConcurrency` — worker pool size is bounded independently — but
the worker pool's clones each hold their own short-lived decoder/encoder
buffers, so for the most memory-constrained environments setting
`parallelChunkConcurrency = 1` and leaving streaming enabled is the lowest
high-water-mark configuration.

A 16-bit mono wav already at 16 kHz is mapped in place (`PcmWavLayout` +
`DiskBackedAudioSampleSource.pcm16`): no conversion pass and no temporary
float copy, so a 24-hour file opens in the time it takes to map it. Measured
on the 24-hour Earnings-22 file with Phonon-2: 142.1 s → 133.8 s
(608× → 646×), identical transcript, peak RSS 5.8 GB → 3.0 GB (the mapped
wav itself). Every other format still streams through `AVAudioConverter`
into a temporary float32 file.

## Validation Strategy

A long-transcription change should be checked with a fixed matrix, not only with
one successful clip. The matrix should include:

- issue-specific canaries that previously reproduced boundary drops or drift
- long single-language recordings with source text
- long multilingual recordings across several languages
- intentional mixed-language recordings where the real switch must remain
- short public benchmarks such as FLEURS to catch broad multilingual regressions

For each fixture, keep the transcript and compare it against the source text or
the best known baseline. The review should answer concrete questions:

- Did any word or clause disappear?
- Did the seam introduce a wrong-language phrase?
- Did a mixed-language switch remain at the right place?
- Did overlap merging duplicate or truncate words?
- Did punctuation move enough to make the sentence boundary wrong?

When adding a new fixture, record the language, approximate duration, reference
source, and the specific failure it is meant to catch. This makes future changes
auditable instead of relying on memory of why a clip was added.

### Seam Canary (required for boundary or merge changes)

Any change to `ChunkProcessor`'s boundary search or overlap merge must be
A/B'd against the baseline build on a seam-dense fixture before merging.
Short-clip WER is not a substitute: the issue #683 fix repaired six seam
artifacts in one hour of earnings audio while remaining exactly WER-neutral
on FLEURS — a merge bug can be invisible to the aggregate metric and still
make transcripts unusable.

The procedure:

1. Transcribe a long fixture with both builds. The cached
   `earnings22-1h/earnings22_top4_1h.wav` (~1 h, ~277 seams) is the standard
   choice; `swift run fluidaudiocli transcribe <file>` on each build.
2. Word-diff the two transcripts (`diff <(tr ' ' '\n' < a.txt) <(tr ' ' '\n'
   < b.txt)`). Inspect every diff individually — each one must be
   explainable as an intended repair. Do not accept a net count.
3. Scan both outputs for mechanical seam artifacts that need no reference
   transcript: mid-word punctuation (`grep -oE '[a-z],[a-z]+'`), and any
   diff hunk that concatenates two previously separate words.

### Invariants Must Be Executable

The history of this path is a caution: the overlap merge ladder shipped in
PR #177 (2025-11) and its first token-stream tests arrived with PR #604
(2026-05); issue #683's glued-word class survived that entire gap. The
failure mode was even listed in this document while the Overlap Merge
section asserted the matcher was safe — the claim was about the wrong
layer, and nothing executable connected the two.

The rules that follow from that:

- A safety claim about the merge belongs in a test, not (only) in this
  document. If a sentence here says the merger "cannot" do something,
  there must be a unit test that fails when it does.
- Merge unit tests must drive realistic token streams *with* a splice-safe
  vocabulary set (`mergeTokenWindowsForTesting(left:right:spliceSafeTokenIds:)`).
  Bare integer token IDs are structurally blind to word-level artifacts —
  that blindness is exactly why #683 was untestable before PR #688.
- Every seam-affecting invariant the code enforces today is listed here;
  keep this list in sync when adding one:
  - a splice from the right window never starts mid-word
    (`spliceSafeTokenIds` gating, issue #683)
  - the midpoint cutoff never strands a word's continuation pieces on the
    wrong side of the seam (`mergeByMidpoint`, issue #683)
  - a seam never *deletes* real content when no splice-safe token exists —
    the fallbacks glue rather than drop (PR #759)
  - chunk starts are always frame-aligned (`chunkLayout`)
  - at least 6 encoder frames of seam overlap are preserved
    (`silenceAlignedChunkStarts`)
  - the repair pass only ever *extends* the token stream inside a probed
    gap; it never rewrites existing tokens
    (`spliceCandidate` filtering, issue #758)
  - genuine silence yields no spliced tokens — probe placement plus in-gap
    filtering, exercised by `SeamGapRepairTests`
  - the final window is never zero-pad-dominated: a short last chunk
    backfills with real audio decoded as a suppressed prefix
    (`lastChunkWarmupSamples`, issue #747)
  - a piece flushed at an interior window's last frame survives the merge
    only across a pause — never when the right window heard the same
    stretch — and when the right window's first word is clear of the left
    window's last word, it costs the right window nothing
    (`FlushedSeamTokenTests`, issue #1110)
  - an interior window's flush never starts a new word: it emits marks and
    the end of the word in progress only (`interiorFlushKeeps`, issue #1110)

## How This Path Evolved

The long-form batch path accreted through a specific sequence of failures.
The commit history (`git log --follow -- …/TDT/ChunkProcessor.swift`) is the
authoritative record; the milestones:

| When | Change | Failure it addressed |
|---|---|---|
| 2025-08 (#77, #83) | v3 support; first overlap dedupe at chunk borders | duplicated words at seams. #83's PR text already flags the final chunk "may not have enough context and gets transcribed as blank" — the earliest sighting of what became #747, fixed eleven months later. |
| 2025-11 (#177) | Stateless per-chunk decoding; overlap merge ladder | decoder state corruption across chunks; enabled batching (and later parallelism). First merge token-stream tests only arrived with #604 (2026-05) — see the caution above. |
| 2025-12 (#212 → #223) | Frame-aligned 14.96 s chunks | integer-division remainder silently skipped audio between chunks on long files. |
| 2026-01 (#257) | Disk-backed streaming reads | memory blowup on hour-scale files. |
| 2026-01 (#264) | 80 ms mel-context prepend | non-first chunks decoding blank for their first frames (encoder convolutions lacked left context). |
| 2026-04 (#507) | Parallel chunk workers | wall-clock; required the statelessness from #177 — an earlier persistent-state fix (`eb9c19f7`) had to be abandoned for it. |
| 2026-04/05 (#594 → #604) | v3 no-mel path, silence-aligned boundaries, dual-decode arbitration | the #264 prepend shifting v3's first-frame distribution into English-prior drift at seams. |
| 2026-06 (#683 → #688) | Word-boundary-safe splices (`spliceSafeTokenIds`) | glued/hybrid seam words ("worksks", "ye,ah") from splicing mid-word. |
| 2026-06 (#706 → #708) | Case-folded matching + seam word-duplicate collapse | "…the meeting Meeting was…" false-sentence-start duplicates. |
| 2026-07 (#758 → #761) | Seam-gap repair pass | multi-second speech spans dropped at low-SNR seams — unfixable at the merge layer because the tokens never existed. |
| 2026-10 | Short-window gap probes | phrases dropped mid-window in 0.5–1.4 s gaps, mostly non-English (Italian 16 per ten minutes, German 5–14), that the 1.5 s threshold never probed and a full-length probe window re-dropped. |
| 2026-07 (#759) | Bound-safe fallbacks in merge repairs | three residual paths that dropped content when no splice-safe token existed. |
| 2026-07 (#747) | End-aligned final window + adaptive speech gate | final-window blank-out on quiet audio — a short last chunk zero-padded to the model window is a degenerate input; fixed structurally by backfilling with real audio. The adaptive gate replaced an absolute energy gate that was structurally dead on the quiet-audio class. |
| 2026-11 (#1110) | Pending-token flush on pause-ending interior windows | sentence-final marks lost at seams: the model emits them at the next speech onset, which a window ending inside the pause never reaches; the last window's flush now runs on any V3-family window whose tail is a pause. |
| 2026-07 (#825 → #830) | Merge order authoritative; clamp timestamps instead of re-sorting | subwords/words reordered across a seam ("im Frühjahr" → "imüh Frjahr", "Für die" → "die Für") — a final global timestamp sort scrambled the order the splice logic had built, because frame timestamps are coarse and don't co-register across a seam. |

Two recurring lessons in that table:

- **Fixes migrate down the stack.** Duplicates and glued words were merge
  bugs; dropped spans were decode bugs the merge could never see. When a
  transcript hole survives a merge-layer fix, suspect the decoder emitted
  blank and reach for a repair-pass-shaped fix instead.
- **Absolute thresholds age badly.** The frame-energy boundary search
  (#604) and the repair speech gate (#747) both started as fixed constants
  and both had to become adaptive (median-relative, p75-relative) the first
  time genuinely quiet or noisy field audio hit them.

## Relevant Code

- `Sources/FluidAudio/Shared/ASRConstants.swift`
  - `maxModelSamples`, `samplesPerEncoderFrame`, `melHopSize`,
    `secondsPerEncoderFrame` — fixed encoder geometry
- `Sources/FluidAudio/ASR/Parakeet/AsrTypes.swift`
  - `ASRConfig.melChunkContext`
  - `ASRConfig.dualDecodeArbitration`
  - `ASRConfig.parallelChunkConcurrency`
  - `ASRConfig.seamGapRepair` / `ASRConfig.seamGapRepairMinGapSeconds`
  - `ASRConfig.streamingEnabled` / `ASRConfig.streamingThreshold`
- `Sources/FluidAudio/ASR/Parakeet/AsrManager.swift`
  - `parallelChunkConcurrency` actor-isolated accessor
  - `makeWorkerClone()` factory used to populate the chunk worker pool
- `Sources/FluidAudio/ASR/Parakeet/SlidingWindow/TDT/AsrManager+Transcription.swift`
  - routes long audio through `ChunkProcessor`
- `Sources/FluidAudio/ASR/Parakeet/SlidingWindow/TDT/ChunkProcessor.swift`
  - `chunkLayout(...)` and `chunkSamples(...)` — frame-aligned chunk sizing
  - `regularChunkStarts(...)` / `silenceAlignedChunkStarts(...)` /
    `bestBoundaryCandidate(...)` — boundary search
  - `shouldUseWarmupPrefix(...)` / `wouldCompressSpeechTail(...)` — warmup
    gating
  - `mergeChunks(...)` / `mergeUsingMatches(...)` / `mergeByMidpoint(...)` —
    overlap merge ladder (contiguous → LCS → midpoint)
  - `spliceSafeTokenIds(vocabulary:)` / `isSpliceSafePiece(...)` —
    vocabulary-derived word-boundary gating for seam splices (issue #683)
  - `caseVariantCanonicalIds(...)` / `collapseSeamWordDuplicates(...)` —
    case-folded matching and seam word-duplicate collapse (issue #706)
  - `repairSeamGaps(...)` — post-merge gap re-decode pass (issue #758)
  - `lastChunkWarmupSamples(...)` — end-aligned final window (issue #747)
  - `flushesPendingTokens(...)` / `hasQuietTail(...)` — pending-token flush
    on pause-ending interior windows (issue #1110)
  - `spliceCandidate(...)` / `speechLikeSeconds(...)` /
    `adaptiveSpeechRmsThreshold(...)` — repair-pass machinery
  - `makeWorkerPool(...)` and the static `transcribeChunk(...)` task body
    used by the parallel dispatch loop
- `Sources/FluidAudio/ASR/Parakeet/TokenDeduplication/SequenceMatcher.swift`
  - `findContiguousMatches` and `findLongestCommonSubsequence` used by the
    overlap merger
- `Sources/FluidAudio/ASR/Parakeet/SlidingWindow/TDT/DualDecodeArbitration.swift`
  - opt-in v3/no-mel arbitration path
- `Sources/FluidAudio/ASR/Parakeet/SlidingWindow/TDT/Decoder/TdtDecoderV3.swift`
  - token emission gates and decoder state behavior
- `Sources/FluidAudioCLI/Commands/ASR/Parakeet/SlidingWindow/TranscribeCommand.swift`
  - CLI flags for local reproduction

## Focused Tests

Unit tests catch chunking and decoder invariants, but they do not replace a
source-backed transcript matrix for long-form quality.

Useful focused checks:

```bash
swift test --filter ChunkProcessorTests
swift test --filter ChunkProcessorSeamResidualTests   # PR #759 drop-path fallbacks
swift test --filter SeamGapRepairTests                # issue #758 gap splice + energy gate
swift test --filter RepairProgressTests               # repair-pass progress, needs cached v3 models
swift test --filter ChunkProcessorUnspacedScriptTests # tdtJa: splice guard off
swift test --filter SlidingWindowUnspacedScriptTests  # tdtJa: streaming seam re-decodes a time tail (#1118)
swift test --filter EndAlignedFinalWindowTests        # issue #747 final-window backfill
swift test --filter FlushedSeamTokenTests             # issue #1110 flush gate + merge of a flushed piece
swift test --filter TdtRefactoredComponentsTests
swift test --filter TdtDecoderV2Tests
swift test --filter ASRConfigTests   # covers parallelChunkConcurrency default, clamping, override
```

`ChunkProcessorTests` includes word-boundary splice tests that pass a
splice-safe token set. When adding merge tests, do the same: a merge test
without one exercises only the token-ID layer and cannot catch glued or
hybrid words (see "Invariants Must Be Executable" above).
