# CTC Vocabulary Boosting Pipeline

This document describes FluidAudio's CTC-based custom vocabulary boosting system, which enables accurate recognition of domain-specific terms (company names, technical jargon, proper nouns) without retraining the ASR model.

## Research Foundation

This implementation is based on the NVIDIA NeMo paper:

> **"CTC-based Word Spotter"**
> arXiv:2406.07096
> https://arxiv.org/abs/2406.07096

The paper introduces a dynamic programming algorithm for CTC-based keyword spotting that:
- Scores vocabulary terms against CTC log-probabilities
- Enables "shallow fusion" rescoring without beam search
- Provides acoustic evidence for vocabulary term matching

## Quick Start: Which Approach Do I Need?

| Your TDT Model | Use This Approach | Speed | Memory |
|----------------|-------------------|-------|--------|
| TDT-CTC-110M | Approach 1 (Standalone CTC Head) | 70x real-time | ~67 MB |
| Parakeet TDT 0.6B v2/v3 | Approach 2 (Separate CTC Encoder) | 26x real-time | ~130 MB |

Both approaches achieve identical 99.4% accuracy. Approach 1 is faster but only works with TDT-CTC-110M because that model has a built-in CTC head. Approach 2 works with any TDT model but loads a separate CTC encoder.

Both CTC models are English-only. For other languages, v3-family models (v3, Ultra, Redux, ...) can bias
decoding directly, without a CTC model: `await asrManager.setCustomVocabulary([CustomVocabularyTerm(text: "Giano")])`.
This applies the Nemotron engine (`NemotronVocabularyBias`, see [NemotronMultilingual.md](NemotronMultilingual.md))
to the joint's top-64 logits in the greedy decode; like there, an over-fire cannot be undone.

## Optional preflight for transcript-only consumers

A prepared `VocabularyBoostingSession` can check whether a transcript has any
candidate requiring CTC evidence before running acoustic rescoring:

```swift
if session.hasCTCRescoringCandidates(
    text: result.text,
    tokenTimings: result.tokenTimings ?? []
) {
    let rescored = await session.rescore(
        text: result.text,
        tokenTimings: result.tokenTimings ?? [],
        audioSamples: audio
    )
    // Use rescored.text when a replacement was applied.
}
// Otherwise keep result.text.
```

This uses the same aliases, compounds, similarity thresholds and safety rules as
rescoring. It performs no CTC inference. An empty vocabulary or timing list
returns `false`. When acoustic rescue is enabled on the term-centric path and the
vocabulary size is at or below `ContextBiasingConstants.largeVocabThreshold`,
nonempty input returns `true` conservatively: the spotter can find a term even
when text matching cannot. Larger vocabularies and the experimental BK-tree path
use text candidate discovery because acoustic rescue does not run there.
Disabling rescue changes recognition behavior; choose that policy separately
from whether to use preflight.

Use this only when consuming transcript replacements. Applications that also
need `detectedTerms` must still run `rescore`: keyword detections can exist
without a text replacement candidate. The existing `rescore` API retains that
behavior. Callers managing their own CTC head can use
`VocabularyRescorer.hasCTCRescoringCandidates` with the same `minSimilarity` they
pass to `ctcTokenRescore`.

## Model Compatibility

FluidAudio supports two ASR models with different architectures:

| Model | Size | Architecture | Built-in CTC? |
|-------|------|--------------|---------------|
| **TDT-CTC-110M** | 110M params | Hybrid: shared encoder + dual heads (TDT + CTC) | ✅ Yes (1MB projection) |
| **Parakeet TDT 0.6B v2/v3** | 600M params | Pure TDT: encoder + TDT decoder only | ❌ No |

The TDT-CTC-110M model has a single encoder with **two output heads**: a TDT decoder for transcription and a CTC projection for vocabulary boosting. The Parakeet 0.6B models only have TDT decoders.

## Architecture Overview

FluidAudio supports two approaches for CTC-based custom vocabulary boosting:

### Approach 1: Standalone CTC Head (Beta)

```
                  ┌─────────────────────────────────────────┐
                  │            Audio Input                  │
                  │           (16kHz, mono)                 │
                  └─────────────────┬───────────────────────┘
                                    │
                                    ▼
                          ┌─────────────────┐
                          │  TDT-CTC-110M   │
                          │  Preprocessor   │
                          │ (fused encoder) │
                          └────────┬────────┘
                                   │
                          encoder output [1, 512, T]
                                   │
                    ┌──────────────┴──────────────┐
                    │                             │
                    ▼                             ▼
          ┌─────────────────┐           ┌─────────────────┐
          │   TDT Decoder   │           │    CTC Head     │
          │  + Joint Network│           │ (1MB, beta)     │
          └────────┬────────┘           └────────┬────────┘
                   │                             │
                   ▼                    ctc_logits [1, T, 1025]
          ┌─────────────────┐                    │
          │   Raw Transcript│                    ▼
          │  "in video corp"│           ┌─────────────────┐
          └────────┬────────┘  Custom   │ Keyword Spotter │
                   │         Vocabulary►│   (DP Algorithm) │
                   │                    └────────┬────────┘
                   └──────────────┬──────────────┘
                                  ▼
                        ┌─────────────────┐
                        │   Vocabulary    │
                        │    Rescorer     │
                        └────────┬────────┘
                                 │
                                 ▼
                        ┌─────────────────┐
                        │ Final Transcript│
                        │   "NVIDIA Corp" │
                        └─────────────────┘
```

The standalone CTC head is a single linear projection (512 → 1025) that's built into the hybrid TDT-CTC-110M model. It reuses the TDT encoder output, requiring only ~1MB of additional model weight and no second encoder pass.

**Model Requirement:** TDT-CTC-110M only. The 0.6B models don't have a built-in CTC head.

### Approach 2: Separate CTC Encoder (Stable)

```
                  ┌─────────────────────────────────────────┐
                  │            Audio Input                  │
                  │           (16kHz, mono)                 │
                  └─────────────────┬───────────────────────┘
                                    │
              ┌─────────────────────┴─────────────────────────┐
              │                                               │
              ▼                                               ▼
    ┌─────────────────┐                             ┌─────────────────┐
    │   TDT Encoder   │                             │   CTC Encoder   │
    │  (Any TDT model)│                             │ (Parakeet 110M) │
    └────────┬────────┘                             └────────┬────────┘
             │                                               │
             ▼                                               ▼
    ┌─────────────────┐                             ┌─────────────────┐
    │   TDT Decoder   │                             │  CTC Log-Probs  │
    │    (Greedy)     │                             │   [T, V=1024]   │
    └────────┬────────┘                             └────────┬────────┘
             │                                               │
             ▼                                               ▼
    ┌─────────────────┐             Custom          ┌─────────────────┐
    │   Raw Transcript│           Vocabulary ──────►│ Keyword Spotter │
    │  "in video corp"│                             │   (DP Algorithm)│
    └────────┬────────┘                             └────────┬────────┘
             │                                               │
             └───────────────────────┬───────────────────────┘
                                     │
                                     ▼
                            ┌─────────────────┐
                            │   Vocabulary    │
                            │    Rescorer     │
                            └────────┬────────┘
                                     │
                                     ▼
                            ┌─────────────────┐
                            │ Final Transcript│
                            │   "NVIDIA Corp" │
                            └─────────────────┘
```

**Model Requirement:** Works with any TDT model (TDT-CTC-110M, Parakeet TDT 0.6B v2/v3). Loads a separate 97.5MB Parakeet CTC 110M encoder.

### Approach Comparison

| | Standalone CTC Head (Approach 1) | Separate CTC Encoder (Approach 2) |
|---|---|---|
| **Works with TDT-CTC-110M** | ✅ Yes (recommended) | ✅ Yes |
| **Works with Parakeet 0.6B v2/v3** | ❌ No | ✅ Yes |
| **Additional model size** | 1 MB | 97.5 MB |
| **Second encoder pass** | No (reuses TDT encoder) | Yes (separate CTC encoder) |
| **RTFx (earnings benchmark)** | 70.29x | 25.98x |
| **Dict Recall** | 99.4% | 99.4% |
| **Peak Memory** | ~67 MB | ~130 MB |
| **Status** | Beta | Stable |

### Which Approach Should I Use?

**If using TDT-CTC-110M:**
- Use Approach 1 (standalone head) for maximum speed and minimal memory overhead
- The CTC head is already built into the model - it's essentially "free"

**If using Parakeet TDT 0.6B v2/v3:**
- Must use Approach 2 (separate encoder) - the 0.6B models don't have a built-in CTC head
- Requires loading an additional 97.5MB CTC encoder, but 25.98x RTFx is still fast enough for real-time

**Why the limitation?**
The standalone CTC head only works with TDT-CTC-110M because that model has a hybrid architecture where the TDT and CTC heads share the same encoder. The 0.6B models use pure TDT architecture with no CTC capability.

## Encoder Alignment

### Separate CTC Encoder (Approach 2)

When using Approach 2, the system uses two independent neural network encoders that process the same audio in parallel:

#### TDT Encoder (Primary Transcription)
- **Model**: Any TDT model (TDT-CTC-110M or Parakeet TDT 0.6B v2/v3)
- **Architecture**: Token Duration Transducer with FastConformer
- **Output**: High-quality transcription with word timestamps
- **Frame Rate**: ~40ms per frame

#### CTC Encoder (Keyword Spotting)
- **Model**: Parakeet CTC 110M (110M parameters, loaded separately)
- **Architecture**: FastConformer with CTC head
- **Output**: Per-frame log-probabilities over 1024 tokens
- **Frame Rate**: ~40ms per frame (aligned with TDT)

Both encoders use the same audio preprocessing (mel spectrogram with identical parameters), producing frames at the same rate. This enables direct timestamp comparison between:
- TDT decoder word timestamps
- CTC keyword detection timestamps

```
Audio:     |-------- 15 seconds --------|
TDT Frames: [0] [1] [2] ... [374] (375 frames @ 40ms)
CTC Frames: [0] [1] [2] ... [374] (375 frames @ 40ms)
                    ↑
            Aligned timestamps
```

#### Memory Usage

The memory footprint depends on which approach you use:

| Configuration | Peak RAM | Approach |
|---------------|----------|----------|
| TDT encoder only | ~66 MB | No vocabulary boosting |
| TDT + CTC head | ~67 MB | Approach 1 (TDT-CTC-110M only) |
| TDT + CTC encoders | ~130 MB | Approach 2 (any TDT model) |

*Measured on iPhone 17 Pro. Memory settles after initial model loading.*

**Memory optimization strategies:**
- **Approach 1 (TDT-CTC-110M)**: Adds negligible memory (~1MB) since it reuses the existing encoder output
- **Approach 2 (any TDT model)**: Adds ~64MB for the separate CTC encoder. For memory-constrained scenarios:
  - Load the CTC encoder on-demand rather than at startup
  - Unload the CTC encoder after transcription completes
  - Use vocabulary boosting only for files where domain terms are expected

## Pipeline Components

### 1. CtcTokenizer (`WordSpotting/CtcTokenizer.swift`)

Converts vocabulary terms to CTC token ID sequences using the HuggingFace tokenizer (loaded from `tokenizer.json`).

```swift
// Example: tokenizing a vocabulary term
let tokenizer = try await CtcTokenizer.load()
let tokenIds = tokenizer.encode("NVIDIA")
// Result: [42, 156, 89, 23] (subword token IDs)
```

**Why this matters**: The CTC model outputs probabilities over its learned vocabulary. To match custom terms, we must convert them to the same token space.

### 2. CtcKeywordSpotter (`WordSpotting/CtcKeywordSpotter.swift`, `+Inference.swift`)

Runs CTC model inference and implements the NeMo CTC word spotting algorithm.

**Inference pipeline** (`+Inference.swift`):
1. Audio → MelSpectrogram model (always on the CPU; on the Neural Engine its features made every frame blank, #1074) → mel features
2. Mel features → AudioEncoder model (CPU + Neural Engine) → CTC logits
3. Logits → log-softmax → log-probabilities `[T, V]`
4. For long audio (>15s), processes in overlapping chunks and averages log-probs at boundaries

**Keyword spotting** (`CtcKeywordSpotter.swift`):
- `spotKeywordsWithLogProbs()` — public API that returns detections + cached log-probs
- Delegates DP work to `CtcDPAlgorithm`
- Returns `SpotKeywordsResult` with detections (scores, frame ranges, timestamps) and reusable log-probs

### 3. CtcDPAlgorithm (`WordSpotting/CtcDPAlgorithm.swift`)

Pure dynamic programming algorithms for CTC keyword spotting. No CoreML dependency — operates on raw `[[Float]]` log-prob matrices.

**Algorithm Overview** (per arXiv:2406.07096):

```
For each vocabulary term with token sequence [t₁, t₂, ..., tₙ]:

1. Initialize DP table: dp[frame][token_position]
2. For each CTC frame f:
   - dp[f][i] = max(
       dp[f-1][i] + log_prob[f][blank],      // Stay (emit blank)
       dp[f-1][i-1] + log_prob[f][tᵢ]        // Advance (emit token)
     )
3. Score = dp[T][n] (final frame, all tokens consumed)
```

**Entry points**:
- `fillDPTable()` — core DP table construction shared by all variants
- `ctcWordSpotConstrained()` — find best alignment within a time window (used by rescorer to score original words)
- `ctcWordSpotMultiple()` — find ALL occurrences above a threshold with local-max detection and overlap merging

Score normalization uses `nonWildcardCount(_:)` to handle wildcard tokens correctly.

### 4. VocabularyRescorer (`Rescorer/VocabularyRescorer.swift` + extensions)

Performs principled comparison between original transcript words and vocabulary terms using a three-pass algorithm.

**Pass 1 — Keyword Spotting**: Calls `spotKeywordsWithLogProbs()` to run CTC inference and find all vocabulary term detections with scores and frame ranges.

**Pass 2 — Alignment**: Maps each transcript word to overlapping keyword detections by timestamp. Groups consecutive words into multi-word spans to match multi-word vocabulary terms (e.g., "in video" → "NVIDIA").

**Pass 3 — Evaluation**: For each candidate replacement:

1. Compute string similarity (Levenshtein-based) between original word and vocabulary term
2. Check similarity meets minimum threshold
3. Apply guards:
   - **Length ratio guard** — if original is much shorter than vocab term (e.g., "and" vs "Andre"), require higher similarity
   - **Short word guard** — words ≤4 chars with low length ratio need ≥80% similarity
   - **Stopword guard** — spans containing "the", "and", "or" etc. need ≥85% similarity
4. Score the original words against CTC log-probs using constrained DP alignment, both as written and without
   the punctuation around them, keeping the better score. The transcript's punctuation is not speech: CTC emits
   a mark at some pauses and not at others, and an unspoken `.` lowers the per-token average enough that
   `brands.` lost to `Beads` (#1151)
5. Compare: replacement score (detection score + CBW boost) vs original score
6. Replace only when vocabulary term has stronger acoustic evidence

**Rescorer files**:
- `VocabularyRescorer.swift` — struct definition, Config, result types, word timing builder
- `VocabularyRescorer+TokenRescoring.swift` — three-pass orchestration (`ctcTokenRescore()`)
- `VocabularyRescorer+TokenEvaluation.swift` — per-candidate scoring and guard logic
- `VocabularyRescorer+SpanProtection.swift` — recognized spans, acoustic search boundaries and possessive preservation
- `VocabularyRescorer+Utilities.swift` — string similarity, normalization, token boundary helpers

#### Preserving recognized words and inflections

Canonical vocabulary phrases already present in the transcript are protected, including
possessives such as `Quilter's`, `Quilter’s` and `Jones'`. Other candidates cannot consume
part of those phrases: a correction may include a recognized phrase only if its letters survive
in the replacement on the same side of the other words, such as `John Collar` → `John Collier`
or `Open AI` → `OpenAI` when `John` or `AI` is also listed, but not `in Envious Labs` →
`Envious Labs`. Corrections to misspelled names preserve a possessive in both scoring and
replacement text, unless the apostrophe split the term's own final `s` (`Envious Lab's` →
`Envious Labs`) or belongs to a neighbouring word in the span.

A hyphenated name may occupy fewer timing words than its canonical phrase.
Shorter spans are considered only when their hyphen-separated component count
matches a canonical form or alias. The multi-word similarity floor still applies.
This lets a correction retain the next ordinary word instead of consuming it to
reach the canonical word count. Partial-word replacements remain unsupported.

With disjoint timestamps (compared with a 1 ms tolerance, so rounding noise does not count as
overlap), the CTC search margin for the term stops at other recognized occurrences of it, and at
a recognized listed term the correction would duplicate (a listed surname after a misheard full
name that ends with it, or a first name before one that starts with it). The original phrase is
still scored over its full span plus margin. A weak textual match
creating a nearby adjacent duplicate must beat the original without a positive context-bias
bonus. One-edit name spellings and registered aliases retain their normal bonus. Coarse
overlapping timestamps do not establish acoustic ownership and leave the normal search and
bias intact.

Candidate selection rejects a replacement whose CTC alignment lies outside its own source
span and overlaps an alignment already applied for the same term. A candidate whose alignment
lies inside its own words is never rejected for this; it replaces an earlier applied borrower
of that alignment, so the result does not depend on which is considered first. Coarse source
timings that contain the alignment remain eligible, preserving genuine repetitions. Other
similarity thresholds and bias settings remain unchanged.

#### Non-Mutating Candidate Evidence

`ctcTokenRescore()` remains the compatibility API for callers that want FluidAudio to apply its
existing replacement decision. Call `ctcTokenEvaluateCandidates()` instead when the application
needs to preserve the decoder transcript and make the final replacement decision itself:

```swift
let output = rescorer.ctcTokenEvaluateCandidates(
    transcript: baseTranscript,
    tokenTimings: tokenTimings,
    logProbs: ctcLogProbs,
    frameDuration: 0.04
)

// Always identical to the supplied decoder transcript.
let untouchedText = output.baseText
print(output.baseWords) // Exact source-word sequence indexed by every wordRange.

for candidate in output.candidates {
    print(candidate.candidateID, candidate.origin)
    print(candidate.basePhrase, candidate.canonicalTerm, candidate.matchedAlias as Any)
    print(candidate.rawOriginalCTCScore, candidate.rawVocabularyCTCScore)
    print(candidate.effectiveBoost as Any, candidate.comparisonPassed)
    print(candidate.legacyOutcome, candidate.wordRange, candidate.tokenRange as Any)
    print(candidate.baseTextUTF8Range as Any)
}
```

The candidate API runs the same discovery, guards, and CTC comparison as legacy rescoring, but it
returns every comparison evaluation without rewriting `baseText`. Each candidate identifies the
canonical term, the configured alias that produced the best string-similarity score (or `nil` when
the canonical form produced it), string similarity, raw CTC scores before context biasing, and the
effective boost. `matchedAlias` identifies the winning configured form even when the match was
fuzzy; its presence does not prove that the alias was spoken exactly. Consumers that need to
distinguish exact from fuzzy scorer results can use `similarity == 1.0`. That score reflects the
discovery path's normalized scorer input: compound matching may concatenate adjacent words, and
normalization may ignore case or punctuation. It therefore does not assert raw-text equality or
determine whether applying the vocabulary replacement is semantically safe. Clients implementing
custom arbitration must make that policy decision themselves.

`comparisonPassed` reports only the numeric, pre-arbitration comparison: boosted vocabulary score
greater than original score. `legacyOutcome` reports what the compatibility `ctcTokenRescore()`
path finally did after overlap arbitration:

- `applied` — comparison passed and the candidate was written to the legacy transcript.
- `rejectedByComparison` — the legacy floating-point comparison ran and rejected the candidate.
- `unavailableEvidence` — the comparison could not run, for example because tokenizer evidence was
  unavailable, or the span holds a word from the term's `neverReplace` list.
- `supersededByOverlap` — comparison passed, but a selected candidate overlapped its word span, or it
  borrowed another occurrence's CTC alignment for the same term (see "Preserving recognized words").

`comparisonPassed` and `legacyOutcome` preserve the comparison FluidAudio actually performed. A
raw score remains `nil` when the underlying scorer produced a non-finite diagnostic value, but that
does not retroactively turn a completed legacy comparison into `unavailableEvidence`. In that case
the structured outcome remains authoritative and the display reason omits non-finite score text.

`candidateID` is a non-negative correlation identifier unique only within one
`CandidateEvidenceOutput`. It connects an evaluated row to its final overlap outcome; callers must
not compare its numeric value across outputs or repeated evaluations. Duplicate-looking rows are
intentional: separate word-centric, term-centric-single-word, term-centric-multiword, and
spotter-rescue evaluations retain distinct IDs and `origin` values so diagnostics can attribute
their discovery paths.

`wordRange` is a half-open range into the returned `output.baseWords` array exactly as FluidAudio
built it from token timings. It does not index a whitespace split or another caller-derived view of
`baseText`. `tokenRange` is a half-open range into the supplied `tokenTimings`; it is `nil` when the
source tokens are not contiguous.

`baseTextUTF8Range` is a half-open UTF-8 byte range into untouched `baseText`. FluidAudio emits it
only when the complete `baseWords` sequence has one byte-exact ordered alignment, the candidate span
lands on valid String boundaries, and the aligned substring normalizes to `basePhrase`. Recognized
quotation wrappers and recognized terminal punctuation remain outside the range; technical boundary
operators, currency signs, and punctuation such as `+`, `#`, `@`, `$`, and a leading `.` remain
inside it. Unrelated symbols such as emoji and trademarks, plus ambiguous edge syntax, produce `nil`
instead of a guessed span, while punctuation and separators inside a multiword span are preserved.
A `nil` range is explicit missing provenance: callers must not guess a replacement span or mutate
text through a fabricated range.

Scores and timestamps are likewise optional rather than sentinel values when evidence is
unavailable. Downstream applications should apply their own candidate policy using the structured
evidence. They must not replay every `comparisonPassed` row, infer missing scores/ranges, or treat
candidate array order as a stable identity.

### 5. CustomVocabularyContext (`CustomVocabularyContext.swift`)

Defines vocabulary terms to boost:

```swift
let vocabulary = CustomVocabularyContext(terms: [
    CustomVocabularyTerm(text: "NVIDIA"),
    CustomVocabularyTerm(text: "PyTorch"),
    CustomVocabularyTerm(text: "TensorRT"),
])
```

Terms without `ctcTokenIds` are tokenized with the CTC tokenizer when boosting is configured (`configureVocabularyBoosting` on any engine, or `VocabularyBoostingSession.init`), so the plain `CustomVocabularyTerm(text:)` form above works as written. Pre-tokenized terms (from `loadWithCtcTokens(from:)`, or an explicit `ctcTokenIds:`) are used as-is; a term that encodes to nothing is dropped with a warning. Boosting reads `tokenizer.json` from the folder the CTC models were loaded from (`CtcModels.directory`, or the default cache folder when that is `nil`), so CTC models kept in your own folder need their `tokenizer.json` beside them (#1114). Each term is then scored against CTC log-probabilities, and high-scoring terms correct the transcript. (Before #851 this path was a silent no-op: untokenized terms were skipped without any log.)

**Streaming (`SlidingWindowAsrManager`).** Every window is rescored, including windows that are still volatile (a clip shorter than `minContextForConfirmation`, a low-confidence window, the final flush) — confirmation only governs display promotion, and a window's text is promoted verbatim later.

#### Alias Support

Vocabulary terms can include aliases to handle common misspellings or phonetic variations:

```swift
let vocabulary = CustomVocabularyContext(terms: [
    CustomVocabularyTerm(
        text: "Häagen-Dazs",           // Canonical form (used in output)
        aliases: ["Haagen-Dazs", "Hagen-Das", "Hagen Daz"]  // Recognized variants
    ),
    CustomVocabularyTerm(
        text: "macOS",
        aliases: ["Mac OS", "Mac O S", "Macos"]
    ),
])
```

**How aliases work**:
- The rescorer checks similarity against both the canonical term and all aliases
- When a match is found (via canonical or alias), the **canonical form** is used in the output
- Aliases are useful for terms with accented characters, hyphens, or common ASR mishearings

#### Vocabulary file fields

`CustomVocabularyContext.load(from:)` (and the CLI's `--custom-vocab`) reads a JSON file. Not every field is read by every path (#1193):

| Field | CTC rescoring (`VocabularyBoostingSession`, `configureVocabularyBoosting`, CLI) | Decode-time bias (`setCustomVocabulary`) |
|---|---|---|
| `terms[].text`, `terms[].aliases` | yes | yes |
| `terms[].weight` | no | yes: the boost; 0 or less turns the term off, above 6.0 falls back to the default 4.5 |
| `terms[].minSimilarity` | yes: replaces the vocabulary's value for that term | no |
| `terms[].ctcTokenIds` | yes: used as given instead of tokenizing `text` | no |
| `terms[].neverReplace` | yes: a span holding one of these words or phrases is never replaced by the term | no |
| `minSimilarity` | yes: a floor, so it raises a lower override or size default | no |
| `minTermLength` (default 3) | yes: shorter terms are skipped | no |

`alpha`, `minCtcScore` and `minCombinedConfidence` are decoded but no path reads them today.

`neverReplace` lists ordinary words a term is mistaken for. A candidate span that contains one of them as whole
words, ignoring case and punctuation, keeps its transcribed text, so `мы` blocks `Мы могли,` but not `мыло`:

```json
{"terms": [{"text": "MyRemotely", "aliases": ["My Remotely"], "neverReplace": ["мы могли", "мы можем"]}]}
```

To find what to list, run the batch CLI with `--vocab-report report.json`. It writes every candidate the rescorer
weighed, as `ctcTokenEvaluateCandidates` returns it: the term and alias, similarity, raw CTC scores, boost,
outcome and reason, next to the transcript before and after rescoring. With `--files-from` and more than one file,
the path is a directory and each file gets its own report.

## Frame-Level Scoring Details

### CTC Log-Probability Extraction

```swift
// CTC model output shape: [1, T, V] where:
// - T = number of frames (~375 for 15s audio)
// - V = vocabulary size (1024 for Parakeet CTC)

let logProbs: [[Float]] = extractLogProbs(ctcOutput)
// logProbs[frame][tokenId] = log probability of token at frame
```

### Keyword Score Computation

For a keyword with tokens `[t₁, t₂, t₃]`:

```
Frame 0:  log_prob[0][t₁] = -2.3
Frame 1:  log_prob[1][blank] = -0.5 (stay on t₁)
Frame 2:  log_prob[2][t₂] = -1.8
Frame 3:  log_prob[3][t₃] = -2.1
          ─────────────────────────
          Total Score: -6.7
```

### Detection Thresholds

| Parameter | Default | Description |
|-----------|---------|-------------|
| `defaultMinSpotterScore` | -15.0 | Minimum CTC score for keyword spotting detections |
| `defaultMinVocabCtcScore` | -12.0 | Minimum CTC score for vocabulary context matching |
| `defaultCbw` (CBW) | 3.0 | Context-biasing weight boost applied to vocabulary terms |
| `minSimilarityFloor` | 0.50 | Absolute minimum string similarity for any match |
| `defaultMinSimilarity` | 0.52 | Default minimum similarity for vocabulary matching |
| `shortWordSimilarity` | 0.80 | Similarity required for short words (≤4 chars) with low length ratio |
| `stopwordSpanSimilarity` | 0.85 | Similarity required when stopwords are present in span |

All constants are defined in `ContextBiasingConstants.swift`.

### Vocabulary-Size-Aware Tuning

`minSimilarity` is the primary lever for the precision/recall trade-off,
and the optimal value depends on **distractor density** — how many
vocabulary terms are confusable with each other. The rescorer picks the
threshold automatically based on vocabulary size:

| Vocab size | `minSimilarity` | Rationale |
|------------|-----------------|-----------|
| ≤ 10 terms | 0.50 | Small vocabularies have low collision risk; permissive gate maximizes recall |
| 11–100 terms | 0.55 | Medium vocabularies need a tighter gate to filter weak matches |
| > 100 terms | 0.60 | Large vocabularies (e.g. drug lists with biotech distractors) require strict gating to suppress false-positive replacements between similar terms |

Tuning was performed on three benchmarks after the blank-aware DP fix:

- **Small (earnings22 KWS, ≤9 terms/file):** `cbw` sweep showed F-score
  plateaus at `cbw ≈ 4.5`. Below 3.5 each step costs 1–5 TPs; above 4.5
  the curve is flat.
- **Large (FDA-approved-drugs KWS, 37–55 terms/file):** `minSimilarity`
  peaks at 0.50–0.55 (TP=218, FP=0, F=96.0). The earlier 0.60 default
  left 5 TPs on the table.
- **Extra-large (FDA-extended, ~670 terms/file with 600+ Purple Book
  biologic distractors that never appear in the audio):**
  `minSimilarity=0.55` produced 33 FPs (precision 86.2%); raising to
  0.60 cut FPs to 8 (precision 96.3%) at the cost of just 1 TP.

`cbw` had no measurable effect on either large-vocab benchmark
(precision was already ceiling-bound), so all three buckets converge
on `cbw=4.5`.

The thresholds, the size buckets (`largeVocabThreshold = 10`,
`extraLargeVocabThreshold = 100`), and the dispatch logic live in
`ContextBiasingConstants.rescorerConfig(forVocabSize:)`.

#### Overriding the thresholds (#967)

These defaults favour recall: they were tuned on the keyword-spotting benchmarks above, which count how
many spoken terms are recovered. In dictation most listed terms are not in any given sentence, and a wrong
replacement of a correctly heard word costs more than a miss. `VocabularyBoostingSession.Thresholds`
overrides them; `nil` keeps the size default:

| Field | Default | Meaning |
|---|---|---|
| `cbw` | size default (4.5) | Added to the term's per-token CTC score before it is compared with the transcribed words' own score. `0` = the term must win on acoustics alone; negative = it must win by that margin |
| `minSimilarity` | size default (0.50 / 0.55 / 0.60) | String-similarity floor; the vocabulary's own `minSimilarity` still applies when stricter |
| `marginSeconds` | 0.5 | Audio searched on each side of a span for both sides of the comparison |
| `detectionMinScore` | −6.5 | Per-token spotter score a term needs to be listed in `detectedTerms` (reporting only) |

```swift
let session = try await VocabularyBoostingSession(
    vocabulary: vocabulary, ctcModels: ctcModels,
    thresholds: .init(cbw: 0, minSimilarity: 0.7))
```

The managers' `configureVocabularyBoosting(vocabulary:ctcModels:config:thresholds:)` take the same value.
On the #967 reporter's 13 dictation clips (12-term list, this release), the defaults replaced three
correctly heard words (`twist` → `Tuist` in "a twist of lime", `analytics` → `Qualtrics`, `Xcode` → `Codex`);
`cbw: 0, minSimilarity: 0.7` replaced none and kept three of the nine corrections the defaults made.

`detectedTerms` used to list every term on any speech: the spotter's own floor is −15 per token. With the
−6.5 default (pairs of clip and term):

| Data | Spoken terms listed | Unspoken terms listed | Junk term listed |
|---|---|---|---|
| #967 dictation clips (13 clips, 12 terms) | 16/16, including the misheard ones | 40/140 (was 140/140) | 0/13 |
| LibriSpeech test-clean (40 utterances) | 141/141 | 13/160 (was 159/160) | 0/40 |

Most unspoken terms that remain are sound-alikes at real locations (`Sora` inside "Saurabh", `Codex` on
"Xcode", `Qualtrics` on "analytics"), which score like spoken terms, so no score floor removes them.

### Short-Term Over-Fire Controls (#702)

The blank-aware DP score is a per-token average log-prob. A **short** keyword
(few tokens) can free-start align to its single best-matching frame-run and
score close to zero per token, so it can beat a correctly transcribed common
word. With vocabularies of short terms that collide acoustically with ordinary
English (`CRAN`~"ran", `Snyk`~"sync", a 3-letter acronym ~ a function word),
the rescorer over-fires — replacing ordinary words that are none of the
keywords.

Benchmarking shows the over-fire and the genuine KWS recall on
distinctive-name vocabularies (earnings22) come from the *same* mechanisms
(the flat `cbw` boost and the acoustic spotter-rescue), and neither string
similarity nor token length separates them — gating hard enough to suppress
the false positives also costs recall. The taper is therefore **opt-in and
defaults to disabled**. The spotter floors are **on by default** since #1151
(see [Rescue similarity floors](#rescue-similarity-floors-702-899-1151)):

| `VocabularyRescorer.Config` field | CLI flag | Env | Default | Recommended (short-vocab) |
|---|---|---|---|---|
| `shortTermCbwTaperPivot` | `--vocab-short-term-taper-pivot` | `FLUID_CBW_TAPER_PIVOT` | `1` (off) | `5` |
| `shortTermCbwTaperExponent` | — | `FLUID_CBW_TAPER_EXP` | `2.0` | `2.0` |
| `spotterRescueMinSimilarity` | `--vocab-spotter-min-sim` | `FLUID_SPOTTER_MIN_SIM` | `0.30` (`0.0` = off) | `0.30` |
| `spotterRescueMultiWordMinSimilarity` | `--vocab-spotter-min-sim-multi` | `FLUID_SPOTTER_MIN_SIM_MULTI` | `0.50` (`0.0` = off) | `0.50` |

The taper scales the `cbw` boost down for terms with fewer than `pivot` tokens
(`cbw * (tokenCount / pivot) ** exponent`). The spotter floors require a
minimum string similarity before the acoustic-only rescue path may fire
(higher for multi-word spans, which are the most error-prone).

#### When to enable

Turn the taper on when **all** of the following hold; otherwise leave it off:

- the vocabulary is small and made of **short** terms (≤ ~5 chars / a few
  CTC tokens), and
- those terms **collide acoustically with ordinary English** (brand names,
  acronyms, function-word homophones), and
- you observe ordinary words being replaced by keywords that were not spoken.

For vocabularies of long, distinctive names (company/drug names, the
earnings22 profile) leave it **off** — enabling it costs KWS recall
(see below).

#### Enabling

```bash
# CLI (batch) — recommended short-vocab settings (the spotter floors are already on)
fluidaudio transcribe audio.wav \
    --custom-vocab short_terms.txt \
    --vocab-short-term-taper-pivot 5
```

```swift
// API — pass an opt-in Config to the rescorer
let config = VocabularyRescorer.Config(
    shortTermCbwTaperPivot: 5  // taper boost for terms < 5 tokens; the spotter floors default to 0.30 / 0.50
)
// Through a session (or any manager's configureVocabularyBoosting(vocabulary:ctcModels:config:)):
let session = try await VocabularyBoostingSession(
    vocabulary: vocabulary, ctcModels: ctcModels, config: config)
```

```bash
# Env overrides (handy for parameter sweeps; apply to any entry point)
export FLUID_CBW_TAPER_PIVOT=5
export FLUID_SPOTTER_MIN_SIM=0.30        # the default; 0 turns the floor off
export FLUID_SPOTTER_MIN_SIM_MULTI=0.50  # the default; 0 turns the floor off
```

#### Measured effect

Repro: 8 short brand/acronym distractors (none spoken) over one minute of
ordinary speech, plus the earnings22-kws KWS set (200 files) as the recall
guard.

| Setting | distractor false positives | earnings22 recall |
|---|---|---|
| all off (the default before #1151) | 12 | 95.7% |
| pivot 5, floors 0.30 / 0.50 | **0** | (lower — only enable the taper for short-vocab KWS) |

The taper only changes scoring when enabled. The floors are on by default
since #1151.

### Disabling the Acoustic Spotter-Rescue (opt-in, #724)

The biggest single lever for short-keyword over-firing is the **spotter-anchored
acoustic rescue** — a pass that proposes a vocabulary term when the CTC keyword
spotter detects it acoustically, even if string similarity to the transcript is
low (it exists to recover brand names TDT mangles past the similarity gate, e.g.
`DiaSorin` → `the solar`). On short terms that collide with common English it is
the dominant false-positive source. It was added on top of the pre-0.14.5
pipeline; turning it off reproduces the older, much-lower over-fire behavior.

| `VocabularyRescorer.Config` field | CLI flag | Env | Default |
|---|---|---|---|
| `spotterRescueEnabled` | `--vocab-disable-spotter-rescue` | `FLUID_SPOTTER_RESCUE` (`0` disables) | `true` (on) |

The rescue only runs for vocabularies of at most `ContextBiasingConstants.largeVocabThreshold` (10) terms on
the default term-centric path. Above that, `spotterRescueEnabled` and the spotter-rescue similarity floors
have no effect.

```swift
// Disable the acoustic rescue for short-keyword KWS:
let config = VocabularyRescorer.Config(spotterRescueEnabled: false)
```

```bash
fluidaudio transcribe audio.wav --custom-vocab short_terms.txt \
    --vocab-disable-spotter-rescue
```

**When to disable:** small vocabularies of short terms that collide with ordinary
English (brand names, acronyms). **When to keep on (default):** distinctive-name
vocabularies (company/drug names) where the acoustic rescue recovers
heavily-mangled terms that string matching misses.

#### Measured effect

Repro: 8 short brand/acronym distractors (none spoken) across a 90-clip,
3-voice ordinary-speech set, plus a 100-pair distinctive-name biasing set as the
recall guard.

| Setting | distractor false positives | biasing recall |
|---|---|---|
| **on (default)** | ~94 | 0.92 |
| `spotterRescueEnabled = false` | **~19** | **0.97** |

For short colliding vocabularies, disabling the rescue both **lowers over-fire**
and (because spurious replacements no longer clobber correct words) **raises**
recall — it reproduces the pre-rescue scoring. This is a bigger, cleaner lever
than the per-term floors above for the short-vocab case; the floors (on by
default since #1151) *keep* the rescue but gate its lowest-similarity firings.
The rescue itself stays on by default.

## Usage Example

Batch transcription with Parakeet TDT, then rescoring with `VocabularyBoostingSession`:

```swift
// 1. Load models
let asrModels = try await AsrModels.downloadAndLoad(version: .v3)
let asr = AsrManager(config: .default)
try await asr.loadModels(asrModels)
let ctcModels = try await CtcModels.downloadAndLoad(variant: .ctc110m)

// 2. Define the vocabulary (terms built in code are tokenized by the session)
let vocabulary = CustomVocabularyContext(terms: [
    CustomVocabularyTerm(text: "NVIDIA"),
    CustomVocabularyTerm(text: "TensorRT"),
])
let session = try await VocabularyBoostingSession(vocabulary: vocabulary, ctcModels: ctcModels)

// 3. Transcribe, then rescore against the same audio (16 kHz mono)
var state = TdtDecoderState.make(decoderLayers: await asr.decoderLayerCount)
let result = try await asr.transcribe(audioSamples, decoderState: &state)
let output = await session.rescore(
    text: result.text, tokenTimings: result.tokenTimings ?? [], audioSamples: audioSamples)
let text = output?.text ?? result.text  // nil: nothing replaced and nothing detected

// output?.replacements: the replacements that were applied; each one's `tokenRange`
//   indexes the `tokenTimings` passed in, and its `wordRange` the words
//   `buildWordTimings(from:)` groups from them (counted before any replacement)
// output?.detectedTerms: terms the spotter found above `thresholds.detectionMinScore`
```

The managers run the same session internally after `configureVocabularyBoosting(vocabulary:ctcModels:)`:

| Manager | What the rescoring reports |
|---|---|
| `SlidingWindowAsrManager` | Each update carries `ctcDetectedTerms`, `ctcAppliedTerms` and `ctcReplacements` |
| `UnifiedAsrManager` | `transcribeDetailed(_:)` returns them on the `ASRResult`; `transcribe(_:)` returns text only |
| `StreamingUnifiedAsrManager` | Applied replacements via `consumeVocabularyReplacements()`; no detected terms |

`ASRResult` and `SlidingWindowTranscriptionUpdate` replacements index that result's or update's own `tokenTimings`. `StreamingUnifiedAsrManager` replacements index the segment they were rescored in, not the stream.

## Streaming Mode Limitations

> **Note**: Vocabulary boosting with streaming mode (`--streaming`) has limitations.

When using `--custom-vocab` with `--streaming`, be aware of the following constraints:

| Feature | File Mode | Streaming Mode |
|---------|-----------|----------------|
| Multi-word compounds | Fully supported | Limited |
| Cross-chunk detection | N/A | Not supported |
| Rescoring accuracy | Optimal | Reduced |

**Why streaming is limited**:
- Vocabulary rescoring requires the complete CTC log-probability matrix for accurate scoring
- In streaming mode, audio is processed in small chunks (~1-2 seconds)
- Keywords that span chunk boundaries may not be detected
- The rescorer cannot look ahead to future frames for optimal alignment

**Recommendations**:
- For maximum vocabulary boosting accuracy, use file-based transcription
- If streaming is required, prefer single-word vocabulary terms over multi-word phrases
- Consider post-processing the streaming transcript with vocabulary boosting on the complete audio

### Rescue similarity floors (#702, #899, #1151)

The spotter-anchored rescue pass can replace a word with a term on CTC evidence alone, even when
the two spellings share almost nothing. Two similarity floors gate it: `0.30` for a single word and
`0.50` for a multi-word span, on by default since #1151 in `VocabularyRescorer.Config.default` and
in the Unified engines' `VocabularyBoostingSession.itnDefaultConfig`. With floors on, the rescue
pass no longer fires on unrelated speech, but it also stops recovering some brand names that TDT
mangles past the similarity gate (`NVS Visper` → `EnviousWispr`, similarity 0.42). Measured on main
b3eda843 (before #1100), streaming `SlidingWindowAsrManager` with the CLI's default `--streaming`
config:

| | No vocabulary | Floors off | Floors on |
|---|---|---|---|
| Earnings-22 keyword clips (772): keyword TP/FP/FN | 581/0/693 | 1220/4/54 | 1082/2/192 |
| Earnings-22: WER | 21.71% | 26.10% | 19.68% |
| FLEURS en_us (200 clips) with an unrelated Earnings-22 term list: false term insertions | 0 | 332 | 40 |
| FLEURS: WER | 6.09% | 24.41% | 6.91% |

Since then, the confident-word guard (#1100, #967) has lowered floors-off false insertions on the
FLEURS set from 332 to 220 (WER 15.52%), at 1218/4/56 on Earnings-22.

The keyword counts above credit a term wherever it appears in the transcript. Aligned word by
word with the reference instead, turning the floors off adds 51 terms at the right position and
730 at a wrong one, such as `…around the Michael. Was it Michael book at 1175 Michael…` for a chunk
that says "Michael" once. `ctc-earnings-benchmark` (batch, TDT v2 + CTC 110M) on 599
earnings22-kws chunks, each with its own term list (#1151, measured with #1153):

| | No vocabulary | Floors off | Floors on (default) |
|---|---|---|---|
| Listed terms at the reference position (of 1,056) | 529 | 994 | 943 |
| Listed terms written anywhere else | 4 | 797 | 67 |
| Benchmark's own keyword TP/FP/FN | 487/1/481 | 937/5/31 | 874/5/94 |
| WER (benchmark average) | 16.14% | 18.47% | 13.70% |

To trade that precision back for recall, for vocabularies the speech is known to use, turn the
floors off:

```swift
try await manager.configureVocabularyBoosting(
    vocabulary: vocabulary,
    ctcModels: ctcModels,
    config: VocabularyRescorer.Config(
        spotterRescueMinSimilarity: 0,
        spotterRescueMultiWordMinSimilarity: 0
    )
)
```

The same `config:` applies to `VocabularyBoostingSession` in batch mode, which showed the same keyword-count
trade-off before #1100 (Earnings-22 TP/FP/FN 1211/4/63 floors off, 1100/2/174 floors on).

#### Spotter score floor

A rescue also needs a spotter hit of at least −6.5 per token, the score at which a session lists a term in
`detectedTerms`. This floor is fixed; `Thresholds.detectionMinScore` still changes only what is reported.
Weaker hits are partial matches on other words. In "Police superintendent Chandra Shekhar Solanki said…",
TDT heard "Shanra Shankhar Solansky". With `Solanki` listed, the spotter also matched both other names at
−7.0, and the transcript read "Solanki Solanki Solanki". The spotter still searches down to −10 (relaxed
for longer terms), and only the hits that anchor a rescue need −6.5. Same benchmark and alignment as above,
on main e05cb637:

| Rescue floor | −10, relaxed (before) | −8.5 | −7.5 | −6.5 (default) |
|---|---|---|---|---|
| Listed terms at the reference position | 936 | 935 | 933 | 930 |
| Listed terms written anywhere else | 66 | 61 | 55 | 38 |
| WER (benchmark average) | 13.70% | 13.70% | 13.69% | 13.65% |

On LibriSpeech test-clean (2,620 utterances, TDT v3), every utterance listed the same 8 terms that none of
them says (`Tuist`, `Sora`, `Codex`, `Qualtrics`, `Matterport`, `Shelby`, `Solanki`, `NVIDIA`). False insertions
fell from 353 to 162 and WER (benchmark average) from 3.30% to 2.86%; no utterance got worse.

## BK-Tree Approximate String Matching (Experimental)

The rescorer supports an optional **BK-tree** (Burkhard-Keller tree) for efficient approximate string matching. When enabled, the rescorer switches from the default term-centric algorithm to a **word-centric** algorithm.

### How It Works

| Algorithm | Approach | Complexity | Default |
|-----------|----------|------------|---------|
| **Term-centric** | For each vocab term, scan all TDT words | O(V × W) | Yes |
| **Word-centric** | For each TDT word, query BK-tree for candidates | O(W × log V) | No |

The BK-tree organizes vocabulary terms by edit distance, enabling O(log V) fuzzy lookups per word instead of O(V) linear scans. This is beneficial for large vocabularies (100+ terms).

### Enabling BK-Tree

The BK-tree is controlled by `ContextBiasingConstants.useBkTree` (default: `false`). The maximum edit distance for queries is `ContextBiasingConstants.bkTreeMaxDistance` (default: `3`).

### Candidate Matching

When BK-tree is enabled, the word-centric rescorer finds candidates via `findCandidateTermsForWord()`:

1. **Single word match** — query BK-tree with the normalized TDT word
2. **Two-word compound** — concatenate adjacent words (e.g., "Liv" + "Mali" → "livmali" matches "Livmarli")
3. **Three-word compound** — for longer terms (≥6 chars)
4. **Multi-word phrase** — space-separated phrases for multi-word vocabulary terms

All candidates are sorted by similarity (descending) then span length (descending).

### Status

The BK-tree path is experimental. In benchmarks, the default term-centric algorithm produces slightly better results. The BK-tree is primarily useful for very large vocabularies where O(W × log V) lookup provides meaningful speedup over O(V × W) linear scan.

## Vocabulary Size Guidelines

| Vocabulary Size | Performance | Notes |
|-----------------|-------------|-------|
| 1-50 terms | Excellent | Typical use case (company names, products) |
| 50-100 terms | Good | No noticeable latency impact |
| 100-230 terms | Tested | Validated with domain-specific term lists |

**Recommendations**:
- Keep vocabularies focused on domain-specific terms that ASR commonly misrecognizes
- Avoid adding common words that the ASR already handles well
- Terms should be at least 4 characters (configurable via `minTermLength`)
- The system automatically skips stopwords (a, the, and, etc.) to prevent false matches. A lone stopword that exactly matches a registered alias (e.g. `say` for `Sie`) is still scored, and replaced only if the CTC comparison favors the term

## File Reference

```
CustomVocabulary/
├── ContextBiasingConstants.swift              — All numeric constants and thresholds
├── CustomVocabularyContext.swift               — Vocabulary term data model and tokenization
├── BKTree/
│   ├── BKTree.swift                           — Burkhard-Keller tree for approximate string matching (experimental)
│   └── VocabularyRescorer+CandidateMatching.swift — Word-centric candidate finding via BK-tree or linear scan
├── Rescorer/
│   ├── VocabularyRescorer.swift               — Core struct, Config, result types, word timing builder
│   ├── VocabularyRescorer+TokenRescoring.swift — Rescoring orchestration (term-centric + word-centric)
│   ├── VocabularyRescorer+TokenEvaluation.swift— Per-candidate scoring and guard logic
│   └── VocabularyRescorer+Utilities.swift     — String similarity, normalization, token boundary helpers
└── WordSpotting/
    ├── CtcDPAlgorithm.swift                   — Pure DP algorithms (no CoreML dependency)
    ├── CtcKeywordSpotter.swift                — Public spotting API and result types
    ├── CtcKeywordSpotter+Inference.swift       — CoreML inference pipeline (audio → log-probs)
    ├── CtcModels.swift                        — CTC model downloading and loading
    └── CtcTokenizer.swift                     — Text → token ID encoding
```

## References

1. **NeMo CTC Word Spotter**: arXiv:2406.07096 - "Fast Context-Biasing for CTC and Transducer ASR with CTC-based Word Spotter"
2. **Parakeet TDT**: NVIDIA NeMo Parakeet TDT 0.6B - Token Duration Transducer
3. **Parakeet CTC**: NVIDIA NeMo Parakeet CTC 110M - CTC-based encoder
4. **HuggingFace Tokenizers**: swift-transformers for BPE tokenization
