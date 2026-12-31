import Foundation

struct ChunkProcessor {
    let sampleSource: AudioSampleSource
    let totalSamples: Int
    /// The caller's recording-scoped window cache (`BatchWindowReuseContext`), if any.
    let reuse: BatchWindowReuseCache?

    private let logger = AppLogger(category: "ChunkProcessor")
    typealias TokenWindow = (token: Int, timestamp: Int, confidence: Float, duration: Int)
    private struct TaskResult: Sendable {
        let index: Int
        let tokens: [TokenWindow]
        let workerIndex: Int
    }
    private struct IndexedToken {
        let index: Int
        let token: TokenWindow
        let start: Double
        let end: Double
    }
    struct ChunkStartDecision {
        let start: Int
        let useWarmupPrefix: Bool
        /// The start sits in a pause (near-silence boundary), so the window
        /// before it can end here instead of running its full length when
        /// shorter windows are cheaper (`AsrManager.hasEncoderLadder`).
        var pauseCut: Bool = false
    }

    // Stateless chunking aligned with CoreML reference:
    // - process ~14.96s of audio per window (frame-aligned) to stay under encoder limit
    // - 2.0s overlap (frame-aligned) to give the decoder slack when merging windows
    let overlapSeconds: Double = 2.0

    /// Frames a token must sit past the right window's decode start before
    /// its timing is trusted outright over the left window's copy (6 frames
    /// = 480 ms). Emission times are stable from about 0.5 s into a window
    /// and run early in its last ~1.4 s — see "Seam Timing" in
    /// Documentation/ASR/LongTranscription.md. Inside the guard the copy
    /// farther from its own window's edge wins, so a seam with only the
    /// minimum overlap still gets the better of the two.
    static let seamTimingHeadGuardFrames: Int = 6

    /// A decoded window's extent in global encoder frames: where its decoder
    /// started (warm-up prefix included — that is where the head bias
    /// begins, not the first emitted frame) and where the audio it saw ended.
    struct WindowFrames: Equatable {
        let decodeStart: Int
        let end: Int
    }

    /// The two windows either side of a seam, for the seam timing rule in
    /// `mergeUsingMatches`. `nil` at a call site means the rule is off.
    struct SeamWindows: Equatable {
        let left: WindowFrames
        let right: WindowFrames
    }

    /// 80ms prepend from the previous chunk so the encoder's convolutions
    /// have left context (blank-first-frames fix, PR #264). Opt out via
    /// `ASRConfig.melChunkContext` for v3 multilingual drift (issue #594) —
    /// see "Current Paths" in Documentation/ASR/LongTranscription.md.
    private let melContextSamples: Int = ASRConstants.samplesPerEncoderFrame  // 1280 samples = 80ms

    /// Default v3/no-mel path warmup size. v42 intentionally keeps the
    /// non-arbitrated path warmup-free; the opt-in arbitration path's path B
    /// owns the explicit 7-frame warmup probe.
    private let noMelWarmupPrefixFrames: Int = 0

    private var maxModelSamples: Int { ASRConstants.maxModelSamples }

    private var noMelWarmupPrefixSamples: Int {
        noMelWarmupPrefixFrames * ASRConstants.samplesPerEncoderFrame
    }

    /// Effective per-chunk mel-context size based on the runtime flag.
    private func effectiveMelContextSamples(melChunkContext: Bool) -> Int {
        melChunkContext ? melContextSamples : 0
    }

    private func effectiveWarmupPrefixSamples(melChunkContext: Bool, modelVersion: AsrModelVersion?) -> Int {
        guard !melChunkContext, modelVersion?.isV3Family == true else { return 0 }
        return noMelWarmupPrefixSamples
    }

    /// Frame-aligned chunk size that reserves space for the context prepend
    /// (or fills the encoder window when context is disabled).
    private func chunkSamples(melChunkContext: Bool, modelVersion: AsrModelVersion?) -> Int {
        let reserved = effectiveMelContextSamples(melChunkContext: melChunkContext)
        let maxActualChunk = maxModelSamples - reserved
        let raw = max(maxActualChunk - ASRConstants.melHopSize, ASRConstants.samplesPerEncoderFrame)
        return raw / ASRConstants.samplesPerEncoderFrame * ASRConstants.samplesPerEncoderFrame
    }

    private func overlapSamples(forChunkSamples chunkSamples: Int) -> Int {
        let requested = Int(overlapSeconds * Double(ASRConstants.sampleRate))
        let capped = min(requested, chunkSamples / 2)
        return capped / ASRConstants.samplesPerEncoderFrame * ASRConstants.samplesPerEncoderFrame
    }

    private func strideSamples(forChunkSamples chunkSamples: Int) -> Int {
        let raw = max(chunkSamples - overlapSamples(forChunkSamples: chunkSamples), ASRConstants.samplesPerEncoderFrame)
        return raw / ASRConstants.samplesPerEncoderFrame * ASRConstants.samplesPerEncoderFrame
    }

    /// End-align the final window (issue #747): fill a short last chunk
    /// backwards with real audio (decoded as a suppressed warmup prefix)
    /// instead of zero-padding, ending at `speechEndSamples` — the last
    /// speech-bearing frame, not EOF, because a window that ends in an
    /// extended dead-silence run decodes degenerately. See "End-Aligned
    /// Final Window" in Documentation/ASR/LongTranscription.md.
    /// Non-final chunks, already-full windows, and single-chunk files pass
    /// `defaultWarmupSamples` through unchanged.
    static func lastChunkWarmupSamples(
        chunkStart: Int,
        defaultWarmupSamples: Int,
        chunkSamples: Int,
        totalSamples: Int,
        speechEndSamples: Int
    ) -> Int {
        let frameSamples = ASRConstants.samplesPerEncoderFrame
        let isLastChunk = isFinalWindow(
            chunkStart: chunkStart, defaultWarmupSamples: defaultWarmupSamples,
            chunkSamples: chunkSamples, totalSamples: totalSamples)
        let remaining = min(speechEndSamples, totalSamples) - chunkStart
        guard isLastChunk, remaining > 0, chunkStart > 0 else { return defaultWarmupSamples }
        // Frame-aligned so the suppression boundary maps to an exact frame.
        let fill = (chunkSamples - remaining) / frameSamples * frameSamples
        guard fill > 0 else { return defaultWarmupSamples }
        let available = chunkStart / frameSamples * frameSamples
        return max(defaultWarmupSamples, min(available, fill))
    }

    /// Whether the window at `chunkStart` is the last one: its visible span
    /// under the default warmup reaches EOF. This is the window
    /// `lastChunkWarmupSamples` end-aligns, and it stays the last one after
    /// the backfill. When the recording ends in a sub-floor tail, the
    /// backfilled span stops at the speech end, short of EOF; the window
    /// still has to decode as the last one, with the pending-token flush
    /// that emits the final sentence's mark (issue #1270).
    static func isFinalWindow(
        chunkStart: Int,
        defaultWarmupSamples: Int,
        chunkSamples: Int,
        totalSamples: Int
    ) -> Bool {
        let defaultVisible = max(ASRConstants.samplesPerEncoderFrame, chunkSamples - defaultWarmupSamples)
        return chunkStart + defaultVisible >= totalSamples
    }

    /// One window of the dispatch plan: everything `process()` needs to
    /// read, decode, and report a chunk. The plan is fixed before any task
    /// is dispatched, so it is the single source of truth for which windows
    /// decode and for the `windowCount` the host sees.
    struct PlannedWindow: Equatable {
        let index: Int
        /// First sample the window emits tokens for.
        let start: Int
        /// Real-audio prefix decoded with its tokens suppressed (v3 no-mel
        /// warmup, or the end-aligned backfill of a short final window).
        let warmupSamples: Int
        /// Mel/STFT context the decoder skips (default path only).
        let contextSamples: Int
        /// Where the window's visible span ends (drives host progress).
        let chunkEnd: Int
        /// Last sample fed to the encoder: `chunkEnd`, cut back to the last
        /// speech-bearing frame on the final window or to the next pause.
        let audioEnd: Int
        let isLastChunk: Bool

        var contextStart: Int { start - max(warmupSamples, contextSamples) }
        var chunkStartOffset: Int { warmupSamples > 0 ? contextStart : start }
        var emitTokensAfterFrame: Int? {
            warmupSamples > 0 ? start / ASRConstants.samplesPerEncoderFrame : nil
        }
        var frames: WindowFrames {
            WindowFrames(
                decodeStart: chunkStartOffset / ASRConstants.samplesPerEncoderFrame,
                end: audioEnd / ASRConstants.samplesPerEncoderFrame)
        }
    }

    /// Lay out every window `process()` will decode. Follows `chunkStarts`
    /// while they last, then keeps striding until a window's visible span
    /// reaches EOF (that window is end-aligned and is the last one). Stops
    /// early only when a window would hold no audio: a final window that
    /// starts past the last speech-bearing frame, or a pause-cut window
    /// that would end where it starts.
    static func planWindows(
        chunkStarts: [ChunkStartDecision],
        chunkSamples: Int,
        strideSamples: Int,
        warmupPrefixSamples: Int,
        melContextSamples: Int,
        totalSamples: Int,
        speechEnd: Int,
        endAligned: Bool,
        pauseCutWindows: Bool
    ) -> [PlannedWindow] {
        var plan: [PlannedWindow] = []
        var decision = chunkStarts.first ?? ChunkStartDecision(start: 0, useWarmupPrefix: false)
        var chunkStart = decision.start
        var chunkIndex = 0

        while chunkStart < totalSamples {
            let defaultWarmupSamples =
                chunkIndex > 0 && decision.useWarmupPrefix
                ? min(warmupPrefixSamples, chunkStart) : 0
            // A short final chunk fills its window backwards with real
            // audio instead of zero padding (issue #747); V2-family
            // decoders can't suppress the prefix and keep the old layout.
            let warmupSamples =
                endAligned
                ? lastChunkWarmupSamples(
                    chunkStart: chunkStart,
                    defaultWarmupSamples: defaultWarmupSamples,
                    chunkSamples: chunkSamples,
                    totalSamples: totalSamples,
                    speechEndSamples: speechEnd)
                : defaultWarmupSamples
            let visibleChunkSamples = max(
                ASRConstants.samplesPerEncoderFrame,
                chunkSamples - warmupSamples
            )
            let candidateEnd = chunkStart + visibleChunkSamples
            let reachesEOF = candidateEnd >= totalSamples
            let chunkEnd = reachesEOF ? totalSamples : candidateEnd
            // Also the last window when the backfill stops its span at the
            // speech end, short of a sub-floor tail (issue #1270).
            let isLastChunk = isFinalWindow(
                chunkStart: chunkStart, defaultWarmupSamples: defaultWarmupSamples,
                chunkSamples: chunkSamples, totalSamples: totalSamples)

            if chunkEnd <= chunkStart {
                break
            }
            // The final window's audio stops at the last speech-bearing
            // frame — a window ending inside a dead-silence run decodes
            // degenerately. A backfilled span already ends there, on the
            // frame grid. A pure-silence tail has nothing to decode.
            var audioEnd = reachesEOF && endAligned ? min(chunkEnd, speechEnd) : chunkEnd
            if pauseCutWindows, !isLastChunk, chunkIndex + 1 < chunkStarts.count,
                chunkStarts[chunkIndex + 1].pauseCut
            {
                audioEnd = min(audioEnd, chunkStarts[chunkIndex + 1].start)
            }
            if audioEnd <= chunkStart {
                break
            }

            // In the default path, contextSamples means mel/STFT context
            // and is skipped by the decoder. In v3/no-mel mode, the
            // warmup prefix is decoded from frame 0 and only its emitted
            // tokens are suppressed.
            let contextSamples = warmupSamples > 0 ? 0 : (chunkIndex > 0 ? melContextSamples : 0)
            plan.append(
                PlannedWindow(
                    index: chunkIndex,
                    start: chunkStart,
                    warmupSamples: warmupSamples,
                    contextSamples: contextSamples,
                    chunkEnd: chunkEnd,
                    audioEnd: audioEnd,
                    isLastChunk: isLastChunk))
            chunkIndex += 1

            if isLastChunk {
                break
            }
            if chunkIndex < chunkStarts.count {
                decision = chunkStarts[chunkIndex]
                chunkStart = decision.start
            } else {
                chunkStart += strideSamples
                decision = ChunkStartDecision(start: chunkStart, useWarmupPrefix: false)
            }
        }
        return plan
    }

    /// Last speech-bearing sample of the recording: `totalSamples` minus
    /// the trailing run of frames whose RMS sits below `speechRmsFloor` —
    /// below the quietest real speech, so nothing transcribable is
    /// excluded. A window that ends inside a dead-silence run *within its
    /// declared audio length* decodes degenerately (zero padding beyond
    /// the length is masked and safe) — see "End-Aligned Final Window" in
    /// LongTranscription.md. Returns `totalSamples` for an all-sub-floor
    /// file (leave the layout untouched).
    func speechEndSamples() throws -> Int {
        let frameSamples = ASRConstants.samplesPerEncoderFrame
        var end = totalSamples
        while end > 0 {
            let frameStart = max(0, end - frameSamples)
            let samples = try readSamples(offset: frameStart, count: end - frameStart)
            var sum: Float = 0
            for sample in samples {
                sum += sample * sample
            }
            if sqrt(sum / Float(samples.count)) >= Self.speechRmsFloor {
                return end
            }
            end = frameStart
        }
        return totalSamples
    }

    /// Whether a window's decode ends with the pending-token flush. The last
    /// window always flushes. An interior window flushes too, on the V3
    /// family, when its tail is a pause (issue #1110): the model holds a
    /// sentence-final mark until the next speech onset, so a window that
    /// ends inside the pause after a sentence never reaches that onset and
    /// would drop the mark — and the next window, starting past the
    /// sentence, has nothing to attach it to. The flush gives the deferred
    /// mark the audio end it needs. A window that ends mid-speech does not
    /// flush: the flushed pieces land in the overlap, where a new match
    /// can move the splice and change which window's words survive, and
    /// the right window hears that stretch in full anyway. `TdtDecoderV2`
    /// has no flush, so V2-family windows are unchanged.
    static func flushesPendingTokens(isLastChunk: Bool, modelVersion: AsrModelVersion?, quietTail: Bool) -> Bool {
        isLastChunk || (quietTail && supportsSuppressedPrefix(modelVersion))
    }

    /// Frames of sub-threshold audio a window must end with to count as
    /// ending in a pause. Six frames (0.48 s) is longer than the model's
    /// usual mark latency after a word (median 0.32 s on English narration)
    /// and well past an inter-word gap, so a mid-phrase window keeps
    /// today's decode.
    static let quietTailFrames = 6

    /// Whether the last `quietTailFrames` encoder frames of `samples` all sit
    /// below `rmsThreshold`. Strict on purpose: admitting a frame or two of
    /// the next onset at the very end would also admit a window whose tail
    /// is soft trailing speech on a quiet recording (measured: a mumbled
    /// "twenty-five years" at 0.001–0.003 RMS against a 0.0046 gate), and
    /// that is a mid-speech seam, where a flushed piece moves the splice.
    static func hasQuietTail(_ samples: [Float], rmsThreshold: Float) -> Bool {
        let frameSamples = ASRConstants.samplesPerEncoderFrame
        guard samples.count >= quietTailFrames * frameSamples else { return false }
        var end = samples.count
        for _ in 0..<quietTailFrames {
            let start = end - frameSamples
            var sum: Float = 0
            for sample in samples[start..<end] {
                sum += sample * sample
            }
            if sqrt(sum / Float(frameSamples)) >= rmsThreshold {
                return false
            }
            end = start
        }
        return true
    }

    /// Prefix suppression (`emitTokensAfterGlobalFrame`) is a V3-decoder
    /// feature; `TdtDecoderV2` ignores it, which would emit the backfilled
    /// prefix twice. V2-family models keep the zero-padded final window.
    static func supportsSuppressedPrefix(_ version: AsrModelVersion?) -> Bool {
        switch version {
        case .v3, .redux, .ultra, .phonon2, .phonon25, .bark3, .bark3Clean, .tdtJa: return true
        default: return false
        }
    }

    func chunkLayout(
        melChunkContext: Bool,
        modelVersion: AsrModelVersion?
    ) -> (
        chunkSamples: Int,
        strideSamples: Int,
        melContextSamples: Int,
        warmupPrefixSamples: Int
    ) {
        let chunkSamples = self.chunkSamples(melChunkContext: melChunkContext, modelVersion: modelVersion)
        let warmupPrefixSamples = effectiveWarmupPrefixSamples(
            melChunkContext: melChunkContext,
            modelVersion: modelVersion
        )
        let stride = strideSamples(forChunkSamples: chunkSamples)
        return (
            chunkSamples: chunkSamples,
            strideSamples: stride,
            melContextSamples: effectiveMelContextSamples(melChunkContext: melChunkContext),
            warmupPrefixSamples: warmupPrefixSamples
        )
    }

    private func chunkStarts(
        warmupPrefixSamples: Int,
        chunkSamples: Int,
        strideSamples: Int,
        preferSilenceAlignment: Bool,
        preferLatePause: Bool = false
    ) throws -> [ChunkStartDecision] {
        guard preferSilenceAlignment || warmupPrefixSamples > 0 else {
            return regularChunkStarts(strideSamples: strideSamples)
        }
        return try silenceAlignedChunkStarts(
            chunkSamples: chunkSamples,
            strideSamples: strideSamples,
            canUseWarmupPrefix: warmupPrefixSamples > 0,
            preferLatePause: preferLatePause
        )
    }

    func regularChunkStarts(strideSamples: Int) -> [ChunkStartDecision] {
        var starts = [ChunkStartDecision(start: 0, useWarmupPrefix: false)]
        var start = strideSamples
        while start < totalSamples {
            starts.append(ChunkStartDecision(start: start, useWarmupPrefix: false))
            start += strideSamples
        }
        return starts
    }

    /// Earliest cut of the late-pause rule, before the window's end (10 s of a
    /// 15 s window): a pause-cut window is encoded at its own length, so the
    /// later the cut the fewer windows the recording takes.
    static let latePauseBandSeconds: Double = 5.0

    /// The window's latest pause: the midpoint of the last run of at least
    /// `latePauseMinimumFrames` consecutive quiet frames inside the band's
    /// final `latePauseBandSeconds`. Quiet is the reference engines' gate,
    /// RMS below 0.18 × the window's peak frame RMS (and a −48 dBFS floor),
    /// which admits breath pauses, not only dead silence. `nil` when the band
    /// has no such run; the caller then falls back to the overlap rule.
    static let latePauseMinimumFrames = 3
    static let latePauseGateRatio: Float = 0.18
    static let latePauseFloorRMS: Float = 0.004

    /// Sum of squares of every 80 ms encoder frame of the recording, one
    /// pass over the audio. `boundaryEnergyScore(centeredAt: f × frame,
    /// halfWindowSamples: frame)` is the mean of frames f-1 and f.
    func frameEnergySums() throws -> [Float] {
        let frameSamples = ASRConstants.samplesPerEncoderFrame
        let frameCount = (totalSamples + frameSamples - 1) / frameSamples
        var sums = [Float](repeating: 0, count: frameCount)
        let blockFrames = 256
        var frame = 0
        while frame < frameCount {
            let frames = min(blockFrames, frameCount - frame)
            let offset = frame * frameSamples
            let samples = try readSamples(offset: offset, count: min(frames * frameSamples, totalSamples - offset))
            samples.withUnsafeBufferPointer { buffer in
                for index in 0..<frames {
                    let start = index * frameSamples
                    let end = min(start + frameSamples, buffer.count)
                    var sum: Float = 0
                    for sample in buffer[start..<end] { sum += sample * sample }
                    sums[frame + index] = sum
                }
            }
            frame += frames
        }
        return sums
    }

    func latestPauseCut(previousStart: Int, chunkSamples: Int, frameEnergySums sums: [Float]) -> Int? {
        let frameSamples = ASRConstants.samplesPerEncoderFrame
        let windowEnd = min(previousStart + chunkSamples, totalSamples) - frameSamples
        let bandStart = max(
            previousStart + frameSamples,
            previousStart + chunkSamples - Int(Self.latePauseBandSeconds * Double(ASRConstants.sampleRate)))
        guard windowEnd > bandStart else { return nil }
        // Frame energies over the whole window set the gate; only the band is cut.
        // The score at a frame boundary is the mean energy of the two frames around it.
        var energies: [(start: Int, energy: Float)] = []
        var frame = (previousStart + frameSamples) / frameSamples
        while frame * frameSamples <= windowEnd, frame < sums.count {
            energies.append((frame * frameSamples, (sums[frame - 1] + sums[frame]) / Float(2 * frameSamples)))
            frame += 1
        }
        guard let peak = energies.map(\.energy).max(), peak > 0 else { return nil }
        let gateRMS = max(Self.latePauseFloorRMS, Self.latePauseGateRatio * peak.squareRoot())
        let gate = gateRMS * gateRMS
        let band = energies.filter { $0.start >= bandStart }
        guard band.count >= Self.latePauseMinimumFrames else { return nil }
        // Walk back from the end of the band to the last quiet run.
        var runEnd = band.count - 1
        while runEnd >= 0 {
            guard band[runEnd].energy <= gate else {
                runEnd -= 1
                continue
            }
            var runStart = runEnd
            while runStart > 0, band[runStart - 1].energy <= gate {
                runStart -= 1
            }
            if runEnd - runStart + 1 >= Self.latePauseMinimumFrames {
                return band[(runStart + runEnd) / 2].start
            }
            runEnd = runStart - 1
        }
        return nil
    }

    func silenceAlignedChunkStarts(
        chunkSamples: Int,
        strideSamples: Int,
        canUseWarmupPrefix: Bool,
        preferLatePause: Bool = false
    ) throws -> [ChunkStartDecision] {
        let frameSamples = ASRConstants.samplesPerEncoderFrame
        let silenceSearchRadiusFrames = max(1, Int((4.0 * Double(ASRConstants.sampleRate)) / Double(frameSamples)))
        let valleySearchRadiusFrames = max(1, Int((0.5 * Double(ASRConstants.sampleRate)) / Double(frameSamples)))
        let halfEnergyWindowSamples = frameSamples
        let minimumOverlapSamples = frameSamples * 6

        var starts = [ChunkStartDecision(start: 0, useWarmupPrefix: false)]
        var previousStart = 0
        var target = strideSamples

        let frameEnergySums = preferLatePause ? try frameEnergySums() : []
        while target < totalSamples {
            if preferLatePause,
                let cut = latestPauseCut(
                    previousStart: previousStart, chunkSamples: chunkSamples, frameEnergySums: frameEnergySums)
            {
                starts.append(ChunkStartDecision(start: cut, useWarmupPrefix: false, pauseCut: true))
                previousStart = cut
                target = cut + strideSamples
                continue
            }
            let targetFrame = target / frameSamples
            let latestCoveredStart = previousStart + chunkSamples - minimumOverlapSamples
            let targetStart = min(max(targetFrame * frameSamples, previousStart + frameSamples), latestCoveredStart)

            let silenceCandidate = try bestBoundaryCandidate(
                targetFrame: targetFrame,
                searchRadiusFrames: silenceSearchRadiusFrames,
                previousStart: previousStart,
                latestCoveredStart: latestCoveredStart,
                halfEnergyWindowSamples: halfEnergyWindowSamples
            )
            let foundNearSilence = isNearSilenceBoundary(silenceCandidate)

            var bestStart: Int
            var useWarmupPrefix = false
            var pauseCut = false
            if foundNearSilence {
                let shouldWarmup =
                    canUseWarmupPrefix ? (try shouldUseWarmupPrefix(at: silenceCandidate.start)) : false
                let compressesSpeechTail: Bool
                if shouldWarmup && silenceCandidate.start < targetStart {
                    compressesSpeechTail = try wouldCompressSpeechTail(
                        candidateStart: silenceCandidate.start,
                        targetStart: targetStart,
                        chunkSamples: chunkSamples,
                        minimumOverlapSamples: minimumOverlapSamples,
                        medianScore: silenceCandidate.medianScore,
                        halfEnergyWindowSamples: halfEnergyWindowSamples
                    )
                } else {
                    compressesSpeechTail = false
                }
                if compressesSpeechTail {
                    bestStart = targetStart
                } else {
                    bestStart = silenceCandidate.start
                    useWarmupPrefix = shouldWarmup
                    pauseCut = true
                }
            } else {
                let valleyCandidate = try bestBoundaryCandidate(
                    targetFrame: targetFrame,
                    searchRadiusFrames: valleySearchRadiusFrames,
                    previousStart: previousStart,
                    latestCoveredStart: latestCoveredStart,
                    halfEnergyWindowSamples: halfEnergyWindowSamples
                )
                bestStart = isUsableValleyBoundary(valleyCandidate) ? valleyCandidate.start : targetStart
            }

            if bestStart <= previousStart {
                bestStart = min(previousStart + strideSamples, totalSamples)
                pauseCut = false
            }

            starts.append(
                ChunkStartDecision(
                    start: bestStart,
                    useWarmupPrefix: useWarmupPrefix,
                    pauseCut: pauseCut
                )
            )
            previousStart = bestStart
            target += strideSamples
        }

        return starts
    }

    private func bestBoundaryCandidate(
        targetFrame: Int,
        searchRadiusFrames: Int,
        previousStart: Int,
        latestCoveredStart: Int,
        halfEnergyWindowSamples: Int
    ) throws -> (start: Int, score: Float, medianScore: Float) {
        let frameSamples = ASRConstants.samplesPerEncoderFrame
        let lowerFrame = max(1, targetFrame - searchRadiusFrames)
        let upperFrame = min((totalSamples - 1) / frameSamples, targetFrame + searchRadiusFrames)
        let targetStart = min(max(targetFrame * frameSamples, previousStart + frameSamples), latestCoveredStart)

        var bestStart = targetStart
        var bestScore = Float.greatestFiniteMagnitude
        var scores: [Float] = []

        if lowerFrame <= upperFrame {
            for frameIndex in lowerFrame...upperFrame {
                let candidate = frameIndex * frameSamples
                if candidate <= previousStart { continue }
                if candidate > latestCoveredStart { continue }
                let score = try boundaryEnergyScore(
                    centeredAt: candidate,
                    halfWindowSamples: halfEnergyWindowSamples
                )
                scores.append(score)
                if score < bestScore {
                    bestScore = score
                    bestStart = candidate
                }
            }
        }

        guard !scores.isEmpty else {
            return (targetStart, Float.greatestFiniteMagnitude, 0)
        }

        let sortedScores = scores.sorted()
        let medianScore = sortedScores[sortedScores.count / 2]
        return (bestStart, bestScore, medianScore)
    }

    private func isNearSilenceBoundary(_ candidate: (start: Int, score: Float, medianScore: Float)) -> Bool {
        candidate.score <= adaptiveBoundaryThreshold(medianScore: candidate.medianScore, ratio: 0.05)
    }

    private func isUsableValleyBoundary(_ candidate: (start: Int, score: Float, medianScore: Float)) -> Bool {
        candidate.score <= adaptiveBoundaryThreshold(medianScore: candidate.medianScore, ratio: 0.35)
    }

    private func adaptiveBoundaryThreshold(medianScore: Float, ratio: Float) -> Float {
        guard medianScore > 0 else { return 0 }
        return medianScore * ratio
    }

    private func wouldCompressSpeechTail(
        candidateStart: Int,
        targetStart: Int,
        chunkSamples: Int,
        minimumOverlapSamples: Int,
        medianScore: Float,
        halfEnergyWindowSamples: Int
    ) throws -> Bool {
        guard medianScore > 0 else { return false }

        let forcedNextBoundary = candidateStart + chunkSamples - minimumOverlapSamples
        guard forcedNextBoundary < totalSamples else { return false }

        let speechLikeThreshold = medianScore * 0.8
        let targetScore = try boundaryEnergyScore(
            centeredAt: targetStart,
            halfWindowSamples: halfEnergyWindowSamples
        )
        let forcedScore = try boundaryEnergyScore(
            centeredAt: forcedNextBoundary,
            halfWindowSamples: halfEnergyWindowSamples
        )
        return targetScore > speechLikeThreshold && forcedScore > speechLikeThreshold
    }

    private func shouldUseWarmupPrefix(at centerSample: Int) throws -> Bool {
        let lookaheadSamples = Int(0.5 * Double(ASRConstants.sampleRate))
        let minimumStableQuietSamples = Int(0.2 * Double(ASRConstants.sampleRate))
        let windowSamples = max(1, ASRConstants.sampleRate / 50)  // 20ms
        let quietRmsThreshold: Float = 0.003

        var offset = 0
        var quietSamples = 0

        while offset < lookaheadSamples {
            let start = centerSample + offset
            guard start < totalSamples else { break }

            let count = min(windowSamples, totalSamples - start, lookaheadSamples - offset)
            guard count > 0 else { break }

            let samples = try readSamples(offset: start, count: count)
            var sum: Float = 0
            for sample in samples {
                sum += sample * sample
            }
            let rms = sqrt(sum / Float(samples.count))
            guard rms < quietRmsThreshold else { break }

            quietSamples += samples.count
            if quietSamples >= minimumStableQuietSamples {
                return false
            }
            offset += samples.count
        }

        return true
    }

    private func boundaryEnergyScore(centeredAt centerSample: Int, halfWindowSamples: Int) throws -> Float {
        let start = max(0, centerSample - halfWindowSamples)
        let end = min(totalSamples, centerSample + halfWindowSamples)
        let count = end - start
        guard count > 0 else { return 0 }

        let samples = try readSamples(offset: start, count: count)
        var sum: Float = 0
        for sample in samples {
            sum += sample * sample
        }
        return sum / Float(count)
    }

    #if DEBUG
    internal func chunkLayoutForTesting(
        melChunkContext: Bool,
        modelVersion: AsrModelVersion?
    ) -> (
        chunkSamples: Int,
        strideSamples: Int,
        melContextSamples: Int,
        warmupPrefixSamples: Int
    ) {
        chunkLayout(melChunkContext: melChunkContext, modelVersion: modelVersion)
    }

    internal func chunkStartsForTesting(
        melChunkContext: Bool,
        modelVersion: AsrModelVersion?
    ) throws -> [Int] {
        try chunkStartDecisionsForTesting(
            melChunkContext: melChunkContext,
            modelVersion: modelVersion
        ).map(\.start)
    }

    internal func chunkStartDecisionsForTesting(
        melChunkContext: Bool,
        modelVersion: AsrModelVersion?
    ) throws -> [(start: Int, useWarmupPrefix: Bool)] {
        let layout = chunkLayout(melChunkContext: melChunkContext, modelVersion: modelVersion)
        return try chunkStarts(
            warmupPrefixSamples: layout.warmupPrefixSamples,
            chunkSamples: layout.chunkSamples,
            strideSamples: layout.strideSamples,
            preferSilenceAlignment: !melChunkContext && modelVersion?.isV3Family == true
        ).map { ($0.start, $0.useWarmupPrefix) }
    }

    /// The windows `process()` would dispatch for this audio, laid out the
    /// same way `process()` does it (same chunk starts, end alignment and
    /// speech-end rule).
    internal func plannedWindowsForTesting(
        melChunkContext: Bool,
        modelVersion: AsrModelVersion?,
        pauseCutWindows: Bool = false
    ) throws -> [PlannedWindow] {
        let layout = chunkLayout(melChunkContext: melChunkContext, modelVersion: modelVersion)
        let chunkStarts = try chunkStarts(
            warmupPrefixSamples: layout.warmupPrefixSamples,
            chunkSamples: layout.chunkSamples,
            strideSamples: layout.strideSamples,
            preferSilenceAlignment: !melChunkContext && modelVersion?.isV3Family == true,
            preferLatePause: pauseCutWindows
        )
        let endAligned = Self.supportsSuppressedPrefix(modelVersion)
        return Self.planWindows(
            chunkStarts: chunkStarts,
            chunkSamples: layout.chunkSamples,
            strideSamples: layout.strideSamples,
            warmupPrefixSamples: layout.warmupPrefixSamples,
            melContextSamples: layout.melContextSamples,
            totalSamples: totalSamples,
            speechEnd: endAligned ? try speechEndSamples() : totalSamples,
            endAligned: endAligned,
            pauseCutWindows: pauseCutWindows
        )
    }

    internal func mergeTokenWindowsForTesting(
        left: [(token: Int, timestamp: Int, confidence: Float, duration: Int)],
        right: [(token: Int, timestamp: Int, confidence: Float, duration: Int)],
        spliceSafeTokenIds: Set<Int>? = nil,
        caseVariantIds: [Int: Int]? = nil,
        punctuationTokenIds: Set<Int>? = nil,
        seam: SeamWindows? = nil
    ) -> [(token: Int, timestamp: Int, confidence: Float, duration: Int)] {
        mergeChunks(
            left, right, spliceSafeTokenIds: spliceSafeTokenIds, caseVariantIds: caseVariantIds,
            punctuationTokenIds: punctuationTokenIds, seam: seam)
    }
    #endif

    /// Initialize with a streaming audio sample source for memory-efficient processing.
    init(sampleSource: AudioSampleSource, reuse: BatchWindowReuseCache? = nil) {
        self.sampleSource = sampleSource
        self.totalSamples = sampleSource.sampleCount
        self.reuse = reuse
    }

    /// Convenience initializer for in-memory audio samples.
    init(audioSamples: [Float], reuse: BatchWindowReuseCache? = nil) {
        self.init(sampleSource: ArrayAudioSampleSource(samples: audioSamples), reuse: reuse)
    }

    func process(
        using manager: AsrManager,
        startTime: Date,
        progressHandler: ((Double) async -> Void)? = nil,
        language: Language? = nil
    ) async throws -> ASRResult {
        let requestedConcurrency = max(1, await manager.parallelChunkConcurrency)
        let workers = await makeWorkerPool(using: manager, count: requestedConcurrency) ?? [manager]
        let decoderLayers = await manager.decoderLayerCount
        let maxModelSamples = self.maxModelSamples
        // Issue #594: opt-out of PR #264's 80ms mel-context prepend. For v3,
        // no-mel uses real-audio warmup plus silence-aligned chunk starts.
        let melChunkContext = await manager.melChunkContext
        let modelVersion = await manager.modelVersion
        let dualDecodeArbitration = await manager.dualDecodeArbitration
        let reuse = self.reuse

        // Dual-decode opt-in (only effective for v3 + no-mel; other paths
        // are not changed by the flag).
        if dualDecodeArbitration, !melChunkContext, modelVersion?.isV3Family == true {
            return try await processWithDualDecodeArbitration(
                using: manager,
                workers: workers,
                decoderLayers: decoderLayers,
                maxModelSamples: maxModelSamples,
                modelVersion: modelVersion,
                startTime: startTime,
                progressHandler: progressHandler,
                language: language
            )
        }

        let layout = chunkLayout(melChunkContext: melChunkContext, modelVersion: modelVersion)
        let melContextSamples = layout.melContextSamples
        let warmupPrefixSamples = layout.warmupPrefixSamples
        let chunkSamples = layout.chunkSamples
        let strideSamples = layout.strideSamples
        // With a ladder encoder a window that ends at the pause the next one
        // starts from costs only the audio it holds, and the pause makes the
        // overlap unnecessary at that seam.
        let pauseCutWindows = await manager.hasEncoderLadder
        let chunkStarts = try self.chunkStarts(
            warmupPrefixSamples: warmupPrefixSamples,
            chunkSamples: chunkSamples,
            strideSamples: strideSamples,
            preferSilenceAlignment: !melChunkContext && modelVersion?.isV3Family == true,
            preferLatePause: pauseCutWindows
        )

        let endAligned = Self.supportsSuppressedPrefix(modelVersion)
        // The final window must end at the last speech-bearing frame, not
        // EOF — see `speechEndSamples()`.
        let speechEnd = endAligned ? try speechEndSamples() : totalSamples
        // An interior window whose tail is a pause flushes its pending
        // tokens like the last window (issue #1110); the gate is the
        // recording-level speech threshold the repair pass uses.
        let flushRmsThreshold = endAligned ? try adaptiveSpeechRmsThreshold() : nil
        // Fixed before any task starts, so `windowCount` is the number of
        // windows that decode rather than the number of planned starts.
        let plan = Self.planWindows(
            chunkStarts: chunkStarts,
            chunkSamples: chunkSamples,
            strideSamples: strideSamples,
            warmupPrefixSamples: warmupPrefixSamples,
            melContextSamples: melContextSamples,
            totalSamples: totalSamples,
            speechEnd: speechEnd,
            endAligned: endAligned,
            pauseCutWindows: pauseCutWindows
        )

        var chunkOutputs: [[TokenWindow]?] = Array(repeating: nil, count: plan.count)
        // Each chunk's window in global frames, kept in step with
        // `chunkOutputs` for the seam timing rule in the merge.
        let chunkWindows = plan.map(\.frames)
        let seamTimingRealignment = await manager.seamTimingRealignment
        var availableWorkers = Array(workers.indices)
        var inFlight = 0

        func collectNextResult(
            _ group: inout ThrowingTaskGroup<TaskResult, Error>
        ) async throws {
            guard inFlight > 0 else { return }
            guard let finished = try await group.next() else { return }
            chunkOutputs[finished.index] = finished.tokens
            availableWorkers.append(finished.workerIndex)
            inFlight -= 1
            let window = chunkWindows[finished.index]
            await manager.reportWindow(
                index: finished.index, windowCount: plan.count,
                startFrame: window.decodeStart, endFrame: window.end,
                tokenIds: finished.tokens.map(\.token))
        }

        try await withThrowingTaskGroup(of: TaskResult.self) { group in
            for window in plan {
                try Task.checkCancellation()
                let chunkSamplesArray = try readSamples(
                    offset: window.contextStart, count: window.audioEnd - window.contextStart)

                if availableWorkers.isEmpty {
                    try await collectNextResult(&group)
                }
                if availableWorkers.isEmpty {
                    availableWorkers.append(0)
                }

                let workerIndex = availableWorkers.removeFirst()
                let worker = workers[workerIndex]

                group.addTask {
                    let (windowTokens, windowTimestamps, windowConfidences, windowDurations) =
                        try await Self
                        .transcribeChunk(
                            samples: chunkSamplesArray,
                            contextSamples: window.contextSamples,
                            chunkStart: window.chunkStartOffset,
                            isLastChunk: window.isLastChunk,
                            flushPendingTokens: Self.flushesPendingTokens(
                                isLastChunk: window.isLastChunk,
                                modelVersion: modelVersion,
                                quietTail: flushRmsThreshold.map {
                                    Self.hasQuietTail(chunkSamplesArray, rmsThreshold: $0)
                                } ?? false),
                            using: worker,
                            decoderLayers: decoderLayers,
                            maxModelSamples: maxModelSamples,
                            language: language,
                            emitTokensAfterFrame: window.emitTokensAfterFrame,
                            initialTimeIndexOverride: window.emitTokensAfterFrame == nil ? nil : 0,
                            reuse: reuse
                        )

                    guard
                        windowTokens.count == windowTimestamps.count
                            && windowTokens.count == windowConfidences.count
                    else {
                        throw ASRError.processingFailed("Token, timestamp, and confidence arrays are misaligned")
                    }

                    let durations =
                        windowDurations.count == windowTokens.count
                        ? windowDurations : Array(repeating: 0, count: windowTokens.count)

                    let windowData: [TokenWindow] = zip(
                        zip(zip(windowTokens, windowTimestamps), windowConfidences), durations
                    ).map {
                        (token: $0.0.0.0, timestamp: $0.0.0.1, confidence: $0.0.1, duration: $0.1)
                    }

                    return TaskResult(index: window.index, tokens: windowData, workerIndex: workerIndex)
                }
                inFlight += 1

                if let progressHandler, !window.isLastChunk {
                    let progress = min(1.0, max(0.0, Double(window.chunkEnd) / Double(totalSamples)))
                    await progressHandler(progress)
                }

                if availableWorkers.isEmpty && inFlight > 0 {
                    try await collectNextResult(&group)
                }
            }

            while inFlight > 0 {
                try Task.checkCancellation()
                try await collectNextResult(&group)
            }
        }

        // Every slot is filled once the group has drained, so the outputs
        // and `chunkWindows` share their indices.
        let orderedChunkOutputs = chunkOutputs.compactMap { $0 }

        guard var mergedTokens = orderedChunkOutputs.first else {
            return await manager.processTranscriptionResult(
                tokenIds: [],
                timestamps: [],
                confidences: [],
                encoderSequenceLength: 0,
                audioSampleCount: totalSamples,
                processingTime: Date().timeIntervalSince(startTime)
            )
        }

        if orderedChunkOutputs.count > 1 {
            let vocabulary = await manager.vocabulary
            let spliceSafeTokenIds = Self.spliceSafeTokenIds(vocabulary: vocabulary, modelVersion: modelVersion)
            let caseVariantIds = Self.caseVariantCanonicalIds(vocabulary: vocabulary)
            let punctuationTokenIds = Self.punctuationTokenIds(vocabulary: vocabulary)
            for (index, chunk) in orderedChunkOutputs.enumerated().dropFirst() {
                mergedTokens = mergeChunks(
                    mergedTokens,
                    chunk,
                    spliceSafeTokenIds: spliceSafeTokenIds,
                    caseVariantIds: caseVariantIds,
                    punctuationTokenIds: punctuationTokenIds,
                    seam: seamTimingRealignment
                        ? SeamWindows(left: chunkWindows[index - 1], right: chunkWindows[index]) : nil
                )
            }
            // The pairwise merges above already yield tokens in linear (text)
            // order. Do NOT re-sort by timestamp: frame timestamps are coarse
            // (TDT emits several tokens per 80 ms frame, so many are equal) and
            // the two overlapping windows' frame indices don't co-register
            // across a seam, so a timestamp sort reorders same-frame subwords
            // and interleaves subwords from the two windows — the token-order
            // inversion in issue #825 ("Für die" -> "die Für", "im Frühjahr"
            // -> "imüh Frjahr", "Punkt" -> "Pktun"). Preserve the merge order
            // and only clamp timestamps to be non-decreasing so downstream word
            // timing and the seam-gap repair pass stay monotonic.
            mergedTokens = Self.enforceMonotonicTimestamps(mergedTokens)
            mergedTokens = collapseSeamWordDuplicates(mergedTokens, vocabulary: vocabulary)
        } else {
            // Single window: tokens are already emitted in time order; clamp is
            // a no-op but keeps the invariant explicit.
            mergedTokens = Self.enforceMonotonicTimestamps(mergedTokens)
        }

        // Post-merge repair pass re-decodes seam gaps the merger dropped
        // (issue #758) — see "Post-Merge Repair Passes" in
        // Documentation/ASR/LongTranscription.md.
        if orderedChunkOutputs.count > 1, !mergedTokens.isEmpty, await manager.seamGapRepair {
            let vocabulary = await manager.vocabulary
            let spliceSafeTokenIds = Self.spliceSafeTokenIds(vocabulary: vocabulary, modelVersion: modelVersion)
            let minGapSeconds = await manager.seamGapRepairMinGapSeconds
            // Already measured for the pause-ending flush gate on the V3 family.
            let speechRmsThreshold = try flushRmsThreshold ?? adaptiveSpeechRmsThreshold()

            mergedTokens = try await repairSeamGaps(
                in: mergedTokens,
                using: workers,
                decoderLayers: decoderLayers,
                maxModelSamples: maxModelSamples,
                ladderSeconds: await manager.encoderLadderSeconds,
                minGapSeconds: minGapSeconds,
                speechRmsThreshold: speechRmsThreshold,
                spliceSafeTokenIds: spliceSafeTokenIds,
                vocabulary: vocabulary,
                language: language,
                repairHandler: await manager.repairHandler
            )
        }

        let allTokens = mergedTokens.map { $0.token }
        let allTimestamps = mergedTokens.map { $0.timestamp }
        let allConfidences = mergedTokens.map { $0.confidence }
        let allDurations = mergedTokens.map { $0.duration }

        return await manager.processTranscriptionResult(
            tokenIds: allTokens,
            timestamps: allTimestamps,
            confidences: allConfidences,
            tokenDurations: allDurations,
            encoderSequenceLength: 0,  // Not relevant for chunk processing
            audioSampleCount: totalSamples,
            processingTime: Date().timeIntervalSince(startTime)
        )
    }

    private func makeWorkerPool(using manager: AsrManager, count: Int) async -> [AsrManager]? {
        guard count > 0 else { return nil }
        var workers: [AsrManager] = [manager]
        if count == 1 {
            return workers
        }
        let vocabularyTerms = await manager.customVocabularyTerms
        for _ in 1..<count {
            guard let clone = await manager.makeWorkerClone() else {
                return nil
            }
            if !vocabularyTerms.isEmpty { await clone.adoptCustomVocabulary(vocabularyTerms) }
            workers.append(clone)
        }
        logger.debug("ChunkProcessor using worker pool of size \(workers.count)")
        return workers
    }

    func readSamples(offset: Int, count: Int) throws -> [Float] {
        var buffer = [Float](repeating: 0, count: count)
        try buffer.withUnsafeMutableBufferPointer { pointer in
            try sampleSource.copySamples(into: pointer.baseAddress!, offset: offset, count: count)
        }
        return buffer
    }

    static func transcribeChunk(
        samples: [Float],
        contextSamples: Int,
        chunkStart: Int,
        isLastChunk: Bool,
        flushPendingTokens: Bool? = nil,
        using manager: AsrManager,
        decoderLayers: Int,
        maxModelSamples: Int,
        language: Language? = nil,
        emitTokensAfterFrame: Int? = nil,
        initialTimeIndexOverride: Int? = nil,
        reuse: BatchWindowReuseCache? = nil
    ) async throws -> (tokens: [Int], timestamps: [Int], confidences: [Float], durations: [Int]) {
        guard !samples.isEmpty else { return ([], [], [], []) }
        try Task.checkCancellation()
        // Keyed by the loaded encoder too: a context passed after a model reload never matches.
        // Decode-time vocabulary biasing changes the tokens but not the key, so it bypasses reuse.
        let biased = reuse == nil ? false : !(await manager.customVocabularyTerms.isEmpty)
        let encoder = reuse == nil || biased ? nil : await manager.loadedEncoderIdentity
        let cache = encoder == nil ? nil : reuse
        let key = encoder.map { encoder in
            BatchWindowReuseCache.Key(
                model: encoder, samples: samples, contextSamples: contextSamples,
                chunkStart: chunkStart, isLastChunk: isLastChunk, flushPendingTokens: flushPendingTokens,
                maxModelSamples: maxModelSamples, language: language,
                emitTokensAfterFrame: emitTokensAfterFrame, initialTimeIndex: initialTimeIndexOverride)
        }
        if let cache, let key, let value = await cache.value(for: key) {
            try Task.checkCancellation()
            return (value.tokens, value.timestamps, value.confidences, value.durations)
        }

        // Each window starts with fresh decoder state. Cache hits need no Core ML arrays.
        var decoderState = TdtDecoderState.make(decoderLayers: decoderLayers)
        let paddedChunk = manager.padAudioIfNeeded(samples, targetLength: maxModelSamples)

        // Calculate frame count for the ACTUAL audio (excluding prepended context)
        let actualAudioSamples = samples.count - contextSamples
        let actualFrameCount = ASRConstants.calculateEncoderFrames(from: actualAudioSamples)

        // Global frame offset is based on original chunkStart (not context-adjusted start)
        let globalFrameOffset = chunkStart / ASRConstants.samplesPerEncoderFrame

        // Context frame adjustment tells decoder to skip the prepended context frames
        let contextFrames = contextSamples / ASRConstants.samplesPerEncoderFrame

        let (hypothesis, encoderSequenceLength) = try await manager.executeMLInferenceWithTimings(
            paddedChunk,
            originalLength: samples.count,  // Full length including context
            actualAudioFrames: actualFrameCount,  // Only actual audio frames (excluding context)
            decoderState: &decoderState,
            contextFrameAdjustment: contextFrames,  // Skip context frames in decoder
            isLastChunk: isLastChunk,
            flushPendingTokens: flushPendingTokens,
            globalFrameOffset: globalFrameOffset,
            language: language,
            emitTokensAfterGlobalFrame: emitTokensAfterFrame,
            initialTimeIndexOverride: initialTimeIndexOverride
        )

        try Task.checkCancellation()
        // An empty decode is still a successful result for this exact window.
        let value: BatchWindowReuseCache.Value
        if hypothesis.isEmpty || encoderSequenceLength == 0 {
            value = .init(tokens: [], timestamps: [], confidences: [], durations: [])
        } else {
            value = .init(
                tokens: hypothesis.ySequence, timestamps: hypothesis.timestamps,
                confidences: hypothesis.tokenConfidences, durations: hypothesis.tokenDurations)
        }
        if let cache, let key {
            await cache.store(value, for: key)
        }

        return (value.tokens, value.timestamps, value.confidences, value.durations)
    }

    /// Token IDs that may safely start a seam splice: word-initial (`▁`) or
    /// punctuation-only pieces (issue #683). Nil for an empty vocabulary.
    static func spliceSafeTokenIds(vocabulary: [Int: String]) -> Set<Int>? {
        guard !vocabulary.isEmpty else { return nil }
        var ids = Set<Int>()
        for (id, piece) in vocabulary where isSpliceSafePiece(piece) {
            ids.insert(id)
        }
        return ids
    }

    /// The splice guard for one model. Japanese is written without word spaces, so no piece marks a word
    /// start: the guard would read every piece as a mid-word continuation and drop tokens up to the next
    /// punctuation mark ("愛をつかいます。" became "愛をつ。"). Nil merges by time and token match alone, which
    /// is correct for an unspaced script (a token is never split across a seam).
    static func spliceSafeTokenIds(vocabulary: [Int: String], modelVersion: AsrModelVersion?) -> Set<Int>? {
        if modelVersion == .tdtJa { return nil }
        return spliceSafeTokenIds(vocabulary: vocabulary)
    }

    /// Maps token IDs with a case-only twin to a shared canonical ID so the
    /// overlap matcher aligns `▁Meeting`/`▁meeting` at seams (issue #706) —
    /// see "Case-Folded Matching" in Documentation/ASR/LongTranscription.md.
    /// Nil for an empty vocabulary.
    static func caseVariantCanonicalIds(vocabulary: [Int: String]) -> [Int: Int]? {
        guard !vocabulary.isEmpty else { return nil }
        var groups: [String: [Int]] = [:]
        for (id, piece) in vocabulary {
            groups[piece.lowercased(), default: []].append(id)
        }
        var canon: [Int: Int] = [:]
        for (folded, ids) in groups where ids.count > 1 {
            // Lower-case variant is canonical so the collapse knows which
            // copy of a seam duplicate to keep.
            let canonical = ids.first { vocabulary[$0] == folded } ?? ids.min()!
            for id in ids { canon[id] = canonical }
        }
        return canon.isEmpty ? nil : canon
    }

    /// Drops an adjacent case-only duplicate of a seam word ("…have Have a…")
    /// left by a false sentence start, at word granularity (issue #706) — see
    /// "Case-Folded Matching" in Documentation/ASR/LongTranscription.md for
    /// the collapse conditions and what is deliberately left alone.
    /// Make token timestamps non-decreasing *without reordering* the stream.
    /// The merged token order is the source of truth for the transcript text
    /// (`convertTokensToText` joins tokens in array order); frame timestamps
    /// are metadata that can be locally out of order across a chunk seam.
    /// Each token that would step backwards in time is clamped up to the
    /// running maximum, so word timing and the seam-gap repair pass see a
    /// monotonic sequence while the text order the merger produced is kept
    /// intact (issue #825).
    static func enforceMonotonicTimestamps(_ tokens: [TokenWindow]) -> [TokenWindow] {
        guard tokens.count > 1 else { return tokens }
        var result = tokens
        var lastTimestamp = result[0].timestamp
        for index in 1..<result.count {
            if result[index].timestamp < lastTimestamp {
                result[index].timestamp = lastTimestamp
            } else {
                lastTimestamp = result[index].timestamp
            }
        }
        return result
    }

    func collapseSeamWordDuplicates(
        _ tokens: [TokenWindow],
        vocabulary: [Int: String]
    ) -> [TokenWindow] {
        guard !vocabulary.isEmpty, tokens.count > 1 else { return tokens }
        let overlapFrames = Int((overlapSeconds / ASRConstants.secondsPerEncoderFrame).rounded())

        func piece(_ id: Int) -> String { vocabulary[id] ?? "" }
        func startsWord(_ id: Int) -> Bool {
            let p = piece(id)
            return p.hasPrefix(ASRConstants.sentencePieceWordBoundary) || p.hasPrefix(" ")
        }

        struct Word {
            var tokens: [TokenWindow]
            var core: String
            var startTimestamp: Int
            var endsSentence: Bool
        }

        // Segment the token stream into words on word-initial pieces.
        var words: [Word] = []
        for token in tokens {
            if words.isEmpty || startsWord(token.token) {
                words.append(Word(tokens: [token], core: "", startTimestamp: token.timestamp, endsSentence: false))
            } else {
                words[words.count - 1].tokens.append(token)
            }
        }

        let strippable = CharacterSet.punctuationCharacters.union(.whitespaces)
        for index in words.indices {
            var text = ""
            for token in words[index].tokens {
                text += stripWordBoundaryPrefix(piece(token.token))
            }
            words[index].core = text.trimmingCharacters(in: strippable)
            if let last = text.last { words[index].endsSentence = ".?!:".contains(last) }
        }

        var keep = [Bool](repeating: true, count: words.count)
        var lastKept = -1
        for index in words.indices {
            guard lastKept >= 0 else {
                lastKept = index
                continue
            }
            let previous = words[lastKept]
            let current = words[index]
            let previousCore = previous.core
            let currentCore = current.core

            let isSeamDuplicate =
                !previousCore.isEmpty && !currentCore.isEmpty
                && previousCore != currentCore
                && previousCore.lowercased() == currentCore.lowercased()
                && currentCore.first?.isLetter == true
                && !previous.endsSentence
                && current.startTimestamp - previous.startTimestamp <= overlapFrames

            guard isSeamDuplicate else {
                lastKept = index
                continue
            }

            // Keep the lower-cased copy; if neither is lower-case keep the
            // earlier (left-context) one.
            if currentCore == currentCore.lowercased(), previousCore != previousCore.lowercased() {
                keep[lastKept] = false
                lastKept = index
            } else {
                keep[index] = false
            }
        }

        var result: [TokenWindow] = []
        result.reserveCapacity(tokens.count)
        for index in words.indices where keep[index] {
            result.append(contentsOf: words[index].tokens)
        }
        return result
    }

    /// A piece is splice-safe when decoding it right after another word does
    /// not glue two words together: it either starts a new word (`▁`/space
    /// prefix) or is pure punctuation/symbols.
    static func isSpliceSafePiece(_ piece: String) -> Bool {
        guard !piece.isEmpty else { return false }
        if isWordBoundary(piece) { return true }
        return piece.unicodeScalars.allSatisfy { scalar in
            CharacterSet.punctuationCharacters.contains(scalar)
                || CharacterSet.symbols.contains(scalar)
        }
    }

    /// `seam` has no default: a caller that does not realign seam timing
    /// says so with `nil` rather than opting out by omission.
    func mergeChunks(
        _ left: [TokenWindow],
        _ right: [TokenWindow],
        spliceSafeTokenIds: Set<Int>? = nil,
        caseVariantIds: [Int: Int]? = nil,
        punctuationTokenIds: Set<Int>? = nil,
        seam: SeamWindows?
    ) -> [TokenWindow] {
        if left.isEmpty { return right }
        if right.isEmpty { return left }

        let frameDuration = ASRConstants.secondsPerEncoderFrame
        let overlapDuration = overlapSeconds
        let halfOverlapWindow = overlapDuration / 2

        func startTime(of token: TokenWindow) -> Double {
            Double(token.timestamp) * frameDuration
        }

        func endTime(of token: TokenWindow) -> Double {
            startTime(of: token) + frameDuration
        }

        let leftEndTime = endTime(of: left.last!)
        let rightStartTime = startTime(of: right.first!)

        if leftEndTime <= rightStartTime {
            return joinAtPause(left, right, punctuationTokenIds: punctuationTokenIds)
        }

        if let punctuationTokenIds,
            let lastWord = left.lastIndex(where: { !punctuationTokenIds.contains($0.token) }),
            let firstWord = right.first(where: { !punctuationTokenIds.contains($0.token) })
        {
            // A mark flushed at the left window's last frame (issue #1110) has
            // no extent in the audio. When only trailing marks reach the right
            // window's first token, and the right window's first word is too far
            // from the left window's last word to be the same audio (the
            // matcher's tolerance), the right window heard that stretch: drop
            // the marks and join, as if the left window had not flushed.
            var end = left.count
            while end > lastWord + 1, endTime(of: left[end - 1]) > rightStartTime {
                end -= 1
            }
            if end < left.count, endTime(of: left[end - 1]) <= rightStartTime,
                startTime(of: firstWord) - endTime(of: left[lastWord]) >= halfOverlapWindow
            {
                return joinAtPause(Array(left[..<end]), right, punctuationTokenIds: punctuationTokenIds)
            }
        }

        let overlapLeft: [IndexedToken] = left.enumerated().compactMap { offset, token in
            let start = startTime(of: token)
            let end = start + frameDuration
            guard end > rightStartTime - overlapDuration else { return nil }
            return IndexedToken(index: offset, token: token, start: start, end: end)
        }

        let overlapRight: [IndexedToken] = right.enumerated().compactMap { offset, token in
            let start = startTime(of: token)
            guard start < leftEndTime + overlapDuration else { return nil }
            return IndexedToken(index: offset, token: token, start: start, end: start + frameDuration)
        }

        guard overlapLeft.count >= 2 && overlapRight.count >= 2 else {
            return mergeByMidpoint(
                left: left, right: right, leftEndTime: leftEndTime, rightStartTime: rightStartTime,
                frameDuration: frameDuration, spliceSafeTokenIds: spliceSafeTokenIds)
        }

        let minimumPairs = max(overlapLeft.count / 2, 1)

        // EXTRACTED: Contiguous matching using SequenceMatcher
        let timeTolerantMatcher: (IndexedToken, IndexedToken) -> Bool = { [self] l, r in
            tokensMatch(l, r, tolerance: halfOverlapWindow, caseVariantIds: caseVariantIds)
        }

        let contiguousMatches = SequenceMatcher.findContiguousMatches(
            left: overlapLeft,
            right: overlapRight,
            matcher: timeTolerantMatcher
        )

        // Convert SequenceMatch results to index pairs
        let contiguousPairs = contiguousMatches.map { ($0.leftStartIndex, $0.rightStartIndex) }

        if contiguousPairs.count >= minimumPairs {
            return mergeUsingMatches(
                matches: contiguousPairs,
                overlapLeft: overlapLeft,
                overlapRight: overlapRight,
                left: left,
                right: right,
                spliceSafeTokenIds: spliceSafeTokenIds,
                seam: seam
            )
        }

        // EXTRACTED: LCS fallback using SequenceMatcher
        let lcsMatches = SequenceMatcher.findLongestCommonSubsequence(
            left: overlapLeft,
            right: overlapRight,
            matcher: timeTolerantMatcher
        )

        guard !lcsMatches.isEmpty else {
            return mergeByMidpoint(
                left: left, right: right, leftEndTime: leftEndTime, rightStartTime: rightStartTime,
                frameDuration: frameDuration, spliceSafeTokenIds: spliceSafeTokenIds)
        }

        // Map LCS matches directly to pairs (no consolidation)
        // mergeUsingMatches requires one pair per matched element to function correctly
        let lcsPairs = lcsMatches.map { ($0.leftStartIndex, $0.rightStartIndex) }

        return mergeUsingMatches(
            matches: lcsPairs,
            overlapLeft: overlapLeft,
            overlapRight: overlapRight,
            left: left,
            right: right,
            spliceSafeTokenIds: spliceSafeTokenIds,
            seam: seam
        )
    }

    /// `left + right` for windows that share no speech. A mark both windows
    /// closed the same pause with (each flushed its own) is kept once.
    private func joinAtPause(
        _ left: [TokenWindow],
        _ right: [TokenWindow],
        punctuationTokenIds: Set<Int>?
    ) -> [TokenWindow] {
        guard let punctuationTokenIds, let last = left.last, let first = right.first,
            last.token == first.token, punctuationTokenIds.contains(first.token)
        else { return left + right }
        return left + right.dropFirst()
    }

    private func tokensMatch(
        _ left: IndexedToken,
        _ right: IndexedToken,
        tolerance: Double,
        caseVariantIds: [Int: Int]? = nil
    ) -> Bool {
        guard tokenIdsMatch(left.token.token, right.token.token, caseVariantIds: caseVariantIds) else {
            return false
        }
        let timeDifference = abs(left.start - right.start)
        return timeDifference < tolerance
    }

    /// Token IDs match when equal or case-only variants of the same piece
    /// (issue #706), so a falsely capitalized seam word still anchors.
    private func tokenIdsMatch(_ left: Int, _ right: Int, caseVariantIds: [Int: Int]?) -> Bool {
        if left == right { return true }
        guard let caseVariantIds, let lhs = caseVariantIds[left], let rhs = caseVariantIds[right] else {
            return false
        }
        return lhs == rhs
    }

    private func mergeUsingMatches(
        matches: [(Int, Int)],
        overlapLeft: [IndexedToken],
        overlapRight: [IndexedToken],
        left: [TokenWindow],
        right: [TokenWindow],
        spliceSafeTokenIds: Set<Int>?,
        seam: SeamWindows?
    ) -> [TokenWindow] {
        let leftIndices = matches.map { overlapLeft[$0.0].index }
        let rightIndices = matches.map { overlapRight[$0.1].index }

        // Both windows decoded each matched token. The left copy sits in the
        // tail of its window, where emission times run early; once the right
        // copy is clear of its own window's head its timing is the reliable
        // one, and inside the head the copy farther from its window's edge
        // is the better bet. Identity (piece, casing, confidence) stays with
        // the left window, which had real left context — see "Seam Timing"
        // in Documentation/ASR/LongTranscription.md. Resolved up front so the
        // unmatched tokens between two matches can be moved with them.
        let resolved: [TokenWindow] = (0..<matches.count).map { idx in
            var merged = left[leftIndices[idx]]
            guard let seam else { return merged }
            let rightCopy = right[rightIndices[idx]]
            let framesIntoRightHead = rightCopy.timestamp - seam.right.decodeStart
            let framesFromLeftTail = seam.left.end - merged.timestamp
            if framesIntoRightHead >= Self.seamTimingHeadGuardFrames || framesIntoRightHead > framesFromLeftTail {
                merged.timestamp = rightCopy.timestamp
                merged.duration = rightCopy.duration
            }
            return merged
        }

        var result: [TokenWindow] = []

        if let firstLeft = leftIndices.first, firstLeft > 0 {
            result.append(contentsOf: left[..<firstLeft])
        }

        for idx in 0..<matches.count {
            let leftIndex = leftIndices[idx]
            let rightIndex = rightIndices[idx]
            result.append(resolved[idx])

            guard idx < matches.count - 1 else { continue }

            let nextLeftIndex = leftIndices[idx + 1]
            let nextRightIndex = rightIndices[idx + 1]

            let gapLeft = nextLeftIndex > leftIndex + 1 ? Array(left[(leftIndex + 1)..<nextLeftIndex]) : []
            let gapRight = nextRightIndex > rightIndex + 1 ? Array(right[(rightIndex + 1)..<nextRightIndex]) : []

            var gap = gapRight.count > gapLeft.count ? gapRight : gapLeft
            if seam != nil {
                // The matches either side may have moved to the right
                // window's clock. Left-sourced gap tokens move with the
                // match before them, and every gap token is held between
                // its neighbours so the seam stays monotonic without the
                // later clamp flattening a word to zero length.
                let shift = gapRight.count > gapLeft.count ? 0 : resolved[idx].timestamp - left[leftIndex].timestamp
                let lower = resolved[idx].timestamp
                let upper = resolved[idx + 1].timestamp
                for gapIndex in gap.indices {
                    gap[gapIndex].timestamp = min(max(gap[gapIndex].timestamp + shift, lower), upper)
                }
            }
            result.append(contentsOf: gap)
        }

        if let lastRight = rightIndices.last, lastRight + 1 < right.count {
            let tail = right[(lastRight + 1)...]
            if let safeIds = spliceSafeTokenIds,
                let firstTail = tail.first,
                !safeIds.contains(firstTail.token)
            {
                // Issue #683: the splice lands mid-word — re-splice at a word
                // boundary so exactly one window segments the seam word. See
                // "Word-Boundary Splice Repair" in LongTranscription.md.
                if let wordStart = wordInitialIndex(in: right, endingAt: lastRight, safeIds: safeIds),
                    popSeamWord(from: &result, safeIds: safeIds)
                {
                    // Right heard the seam word from its start — adopt its
                    // segmentation of the whole word.
                    result.append(contentsOf: right[wordStart...])
                } else {
                    // Right begins mid-word: left owns the seam word; resume
                    // right at its next word-initial piece instead of gluing.
                    if let lastLeft = leftIndices.last {
                        var cursor = lastLeft + 1
                        while cursor < left.count, !safeIds.contains(left[cursor].token) {
                            result.append(left[cursor])
                            cursor += 1
                        }
                    }
                    if let resume = tail.firstIndex(where: { safeIds.contains($0.token) }) {
                        result.append(contentsOf: tail[resume...])
                    } else {
                        // No word-initial piece in the tail: keep it verbatim
                        // — a possible glue beats dropping a word (PR #759).
                        result.append(contentsOf: tail)
                    }
                }
            } else {
                result.append(contentsOf: tail)
            }
        }

        return result
    }

    /// Index of the word-initial (or punctuation) piece starting the word
    /// that contains `anchor`, or nil when the stream begins mid-word.
    private func wordInitialIndex(
        in stream: [TokenWindow],
        endingAt anchor: Int,
        safeIds: Set<Int>
    ) -> Int? {
        var index = anchor
        while index >= 0 {
            if safeIds.contains(stream[index].token) { return index }
            index -= 1
        }
        return nil
    }

    /// Remove the trailing seam word from `result` so the right window's
    /// segmentation can replace it; false (untouched) when `result` has no
    /// word-initial piece. Unbounded scan — a piece cap false-negatives on
    /// long seam words (PR #759).
    private func popSeamWord(from result: inout [TokenWindow], safeIds: Set<Int>) -> Bool {
        var cursor = result.count - 1
        while cursor >= 0 {
            if safeIds.contains(result[cursor].token) {
                result.removeLast(result.count - cursor)
                return true
            }
            cursor -= 1
        }
        return false
    }

    private func mergeByMidpoint(
        left: [TokenWindow],
        right: [TokenWindow],
        leftEndTime: Double,
        rightStartTime: Double,
        frameDuration: Double,
        spliceSafeTokenIds: Set<Int>?
    ) -> [TokenWindow] {
        let cutoff = (leftEndTime + rightStartTime) / 2
        // Token streams are emitted in timestamp order, so the cutoff filter
        // is equivalent to a prefix/suffix split.
        var leftEnd = left.firstIndex { Double($0.timestamp) * frameDuration >= cutoff } ?? left.count
        var rightStart = right.firstIndex { Double($0.timestamp) * frameDuration >= cutoff } ?? right.count
        if let safeIds = spliceSafeTokenIds {
            // Issue #683: a pure time cutoff can split a word — let left
            // finish its word, drop orphaned continuation pieces from right.
            if leftEnd > 0 {
                while leftEnd < left.count, !safeIds.contains(left[leftEnd].token) {
                    leftEnd += 1
                }
            }
            // Adopt the advanced cutoff only if a splice-safe token exists
            // ahead — otherwise the whole right window would be discarded
            // (PR #759); fall back to the cutoff-based split.
            var scanIndex = rightStart
            while scanIndex < right.count, !safeIds.contains(right[scanIndex].token) {
                scanIndex += 1
            }
            if scanIndex < right.count {
                rightStart = scanIndex
            }
        }
        return Array(left[..<leftEnd]) + Array(right[rightStart...])
    }

    // MARK: - Seam-gap repair (issue #758)

    /// Probe budget — backstop against pathological inputs. Scales with the
    /// audio: gap-heavy non-English speech (Italian oral history measured at
    /// ~8 speech-bearing gaps per minute) needs far more than a flat 32 per
    /// file, while the floor keeps short files fully covered.
    private var maxSeamGapRepairs: Int {
        let minutes = Double(totalSamples) / Double(ASRConstants.sampleRate) / 60
        return max(32, Int(minutes * Double(Self.seamGapRepairsPerMinute)))
    }

    static let seamGapRepairsPerMinute = 12

    /// Audio replayed either side of a gap in the short probe window. The
    /// dropped phrase needs its immediate neighbours as context and nothing
    /// else: a full-length window cold-started at the gap, or centred on it,
    /// re-drops the same phrase (measured on Italian/German oral history),
    /// while ±0.8 s recovers it.
    static let seamGapShortWindowPadSeconds = 0.8

    /// Pads of the short windows tried on a long gap when every other
    /// placement came back without its speech. Whether a window decodes a
    /// span or blanks it turns on the exact cut (issue #909), so a window
    /// that starts a few frames away often recovers what the others dropped
    /// (issue #1250).
    static let seamGapRetryPadSeconds = [0.24, 1.04]

    /// Gaps at least this long also get the full-length placements, the
    /// seam-drop class the pass was built for (multi-second spans at
    /// low-SNR seams) and the pass's original minimum gap.
    static let seamGapFullWindowMinGapSeconds = 1.5

    /// Lowest median token confidence accepted from a probe. Re-decoding a
    /// gap that holds only noise hallucinates at 0.1–0.5 across the run;
    /// genuine dropped speech decodes at 0.6–1.0 with the odd weak function
    /// word ("a" at 0.38 inside "Are you ready? Just a little bit."), which
    /// a per-token floor would throw away whole.
    static let seamGapMinMedianConfidence: Float = 0.7

    static func isConfidentSplice(_ candidate: [TokenWindow]) -> Bool {
        guard !candidate.isEmpty else { return false }
        let sorted = candidate.map { $0.confidence }.sorted()
        return sorted[sorted.count / 2] >= seamGapMinMedianConfidence
    }

    // Adaptive speech-gate constants. Per-value rationale (dBFS anchors,
    // clamp structure, percentile choice) lives in the constants table under
    // "Adaptive Speech-Energy Gate" in Documentation/ASR/LongTranscription.md.

    /// Ceiling (~-42 dBFS): the pre-adaptive fixed gate.
    static let speechRmsCeiling: Float = 0.008

    /// Floor (~-66 dBFS): above dither/room tone, below quiet speech.
    static let speechRmsFloor: Float = 0.0005

    /// ~-10.5 dB under the speech reference.
    static let speechRmsReferenceScale: Float = 0.3

    /// Reference percentile over non-digital-silence frames.
    static let speechRmsReferencePercentile = 0.75

    /// Speech-energy threshold scaled to the recording's own level — an
    /// absolute gate can never fire on quiet audio (issue #747).
    static func adaptiveSpeechRmsThreshold(referenceRms: Float, floor: Float, ceiling: Float) -> Float {
        min(ceiling, max(floor, referenceRms * speechRmsReferenceScale))
    }

    /// Recording-level threshold from the reference percentile of per-frame
    /// RMS. All-zero frames are excluded — digital silence is no recording
    /// and drags the percentile to the floor on silence-heavy files.
    private func adaptiveSpeechRmsThreshold() throws -> Float {
        let frameSamples = ASRConstants.samplesPerEncoderFrame
        var frameRms: [Float] = []
        frameRms.reserveCapacity(totalSamples / frameSamples + 1)
        var offset = 0
        while offset + frameSamples <= totalSamples {
            let samples = try readSamples(offset: offset, count: frameSamples)
            var sum: Float = 0
            for sample in samples {
                sum += sample * sample
            }
            if sum > 0 {
                frameRms.append(sqrt(sum / Float(samples.count)))
            }
            offset += frameSamples
        }
        guard !frameRms.isEmpty else { return Self.speechRmsCeiling }
        frameRms.sort()
        let referenceIndex = min(
            frameRms.count - 1,
            Int(Double(frameRms.count) * Self.speechRmsReferencePercentile))
        let referenceRms = frameRms[referenceIndex]
        return Self.adaptiveSpeechRmsThreshold(
            referenceRms: referenceRms, floor: Self.speechRmsFloor, ceiling: Self.speechRmsCeiling)
    }

    /// Minimum cumulative speech-like audio inside a gap before it is
    /// probed. Genuine pauses with a stray cough stay untouched.
    private var seamGapMinSpeechSeconds: Double { 0.5 }

    /// A piece consisting solely of punctuation/symbol scalars (e.g. the
    /// "." in "else." = ▁else + .). Skipped when resolving the word bordering
    /// a gap for edge dedupe.
    static func isPunctuationOnlyPiece(_ id: Int, vocabulary: [Int: String]) -> Bool {
        guard let piece = vocabulary[id], !piece.isEmpty else { return false }
        return piece.unicodeScalars.allSatisfy { scalar in
            CharacterSet.punctuationCharacters.contains(scalar)
                || CharacterSet.symbols.contains(scalar)
        }
    }

    /// Every punctuation-only piece in the vocabulary. Nil for an empty vocabulary.
    static func punctuationTokenIds(vocabulary: [Int: String]) -> Set<Int>? {
        guard !vocabulary.isEmpty else { return nil }
        return Set(vocabulary.keys.filter { isPunctuationOnlyPiece($0, vocabulary: vocabulary) })
    }

    /// The token of the word bordering a gap, walking past punctuation-only
    /// pieces (`step` -1 walks left from the token before the gap, +1 walks
    /// right from the token after it).
    static func wordNeighbor(
        in stream: [TokenWindow],
        from index: Int,
        step: Int,
        vocabulary: [Int: String]
    ) -> TokenWindow {
        var neighborIndex = index
        while neighborIndex + step >= 0,
            neighborIndex + step < stream.count,
            isPunctuationOnlyPiece(stream[neighborIndex].token, vocabulary: vocabulary)
        {
            neighborIndex += step
        }
        return stream[neighborIndex]
    }

    /// A word's text as the splice rules compare it: pieces joined, the
    /// word marker, punctuation and diacritics dropped, case folded. A
    /// piece missing from the vocabulary compares by id.
    static func comparableWord(_ tokens: [Int], vocabulary: [Int: String]) -> String {
        var text = ""
        for token in tokens {
            guard let piece = vocabulary[token] else {
                text += "#\(token)"
                continue
            }
            text += piece.unicodeScalars.filter {
                $0 != "▁" && !CharacterSet.punctuationCharacters.contains($0) && !CharacterSet.symbols.contains($0)
            }
            .map(String.init).joined()
        }
        return text.folding(options: [.diacriticInsensitive, .caseInsensitive, .widthInsensitive], locale: nil)
    }

    /// The whole word bordering a gap — every piece of it, not just the
    /// piece touching the gap — so a probe's re-hearing of that word can be
    /// recognised whatever piece boundary it happens to land on. `step` -1
    /// walks left from the token before the gap, +1 walks right from the
    /// token after it.
    static func neighborWord(
        in stream: [TokenWindow],
        from index: Int,
        step: Int,
        spliceSafeTokenIds: Set<Int>?,
        vocabulary: [Int: String]
    ) -> (text: String, timestamp: Int) {
        let touching = wordNeighbor(in: stream, from: index, step: step, vocabulary: vocabulary)
        guard let safeIds = spliceSafeTokenIds,
            let touchingIndex = stream.firstIndex(where: {
                $0.timestamp == touching.timestamp && $0.token == touching.token
            })
        else {
            return (comparableWord([touching.token], vocabulary: vocabulary), touching.timestamp)
        }
        func isWordStart(_ i: Int) -> Bool {
            safeIds.contains(stream[i].token) && !isPunctuationOnlyPiece(stream[i].token, vocabulary: vocabulary)
        }
        var start = touchingIndex
        while start > 0, !isWordStart(start) { start -= 1 }
        var end = start + 1
        while end < stream.count, !isWordStart(end) { end += 1 }
        let pieces = stream[start..<end].map { $0.token }
        return (comparableWord(pieces, vocabulary: vocabulary), stream[start].timestamp)
    }

    /// Filter a probe window's tokens to the spliceable run: in-gap words
    /// (including frame zero at the file boundary), completed when the gap
    /// end cuts through one, with re-hearings of the bordering words removed
    /// — rules and tolerances in "Post-Merge Repair Pass"
    /// (LongTranscription.md). A nil `leadWord` is the span before the first
    /// word and a nil `tailWord` the span after the last one, where no word
    /// bounds the gap on that side. `gapEndsAtPunctuation` says the token
    /// after the gap is a closing mark, which then closes the spliced run.
    /// `windowCutsSpeech` says the window stopped before the speech it
    /// covers (a capped probe of a long span after the last word), so its
    /// last word may be cut in half; it is left to the next round's probe.
    static func spliceCandidate(
        windowTokens: [Int],
        windowTimestamps: [Int],
        windowConfidences: [Float],
        windowDurations: [Int],
        gapStartFrame: Int,
        gapEndFrame: Int,
        leadWord: (text: String, timestamp: Int)?,
        tailWord: (text: String, timestamp: Int)?,
        gapEndsAtPunctuation: Bool = false,
        windowCutsSpeech: Bool = false,
        spliceSafeTokenIds: Set<Int>?,
        vocabulary: [Int: String]
    ) -> [TokenWindow] {
        let edgeToleranceFrames = 6
        let samePositionFrames = 2

        func isPunctuation(_ token: Int) -> Bool {
            isPunctuationOnlyPiece(token, vocabulary: vocabulary)
        }
        // Without a vocabulary every token is its own word.
        func isWordStart(_ token: Int) -> Bool {
            guard let safeIds = spliceSafeTokenIds else { return true }
            return safeIds.contains(token) && !isPunctuation(token)
        }
        // A continuation piece, or an apostrophe inside a word ("l" "'" "in…").
        func continuesWord(at i: Int) -> Bool {
            guard let safeIds = spliceSafeTokenIds, i < windowTokens.count else { return false }
            if !safeIds.contains(windowTokens[i]) { return true }
            return isPunctuation(windowTokens[i]) && i + 1 < windowTokens.count
                && !safeIds.contains(windowTokens[i + 1])
        }

        var candidate: [TokenWindow] = []
        var lastInGapIndex = -1
        for tokenIndex in 0..<windowTokens.count {
            let timestamp = windowTimestamps[tokenIndex]
            let afterStart = leadWord == nil ? timestamp >= gapStartFrame : timestamp > gapStartFrame
            let beforeEnd = tailWord == nil || timestamp < gapEndFrame - 1
            guard afterStart, beforeEnd else { continue }
            candidate.append(
                (
                    token: windowTokens[tokenIndex],
                    timestamp: timestamp,
                    confidence: windowConfidences[tokenIndex],
                    duration: windowDurations[tokenIndex]
                )
            )
            lastInGapIndex = tokenIndex
        }

        // The gap end can cut through a word ("Dicev" | "ano"): pull in the
        // pieces that complete it, clamped so they still sort before the
        // token after the gap. A completion that runs on past the gap end
        // is the probe hearing the tail word's audio differently
        // ("nasceamo" against "parliamo"); that word is dropped below.
        var overran = false
        var next = lastInGapIndex + 1
        while lastInGapIndex >= 0, continuesWord(at: next) {
            if windowTimestamps[next] >= gapEndFrame { overran = true }
            candidate.append(
                (
                    token: windowTokens[next],
                    timestamp: min(windowTimestamps[next], gapEndFrame - 1),
                    confidence: windowConfidences[next],
                    duration: windowDurations[next]
                )
            )
            next += 1
        }

        // A head fragment (continuation pieces of a word that started before
        // the gap, or orphaned punctuation) is never spliced.
        func trimHead() {
            while let first = candidate.first, !isWordStart(first.token) {
                candidate.removeFirst()
            }
        }
        trimHead()

        // Words: a word runs from a word-start piece to the next one, with
        // its continuation pieces and punctuation attached.
        func wordRanges() -> [Range<Int>] {
            guard !candidate.isEmpty else { return [] }
            var ranges: [Range<Int>] = []
            var start = 0
            for i in 1...candidate.count where i == candidate.count || isWordStart(candidate[i].token) {
                ranges.append(start..<i)
                start = i
            }
            return ranges
        }
        func text(_ range: Range<Int>) -> String {
            comparableWord(candidate[range].map { $0.token }, vocabulary: vocabulary)
        }

        if overran, let last = wordRanges().last {
            candidate.removeSubrange(last)
        }
        // A window that stops before the speech can end inside a word
        // ("extra|ordinary"); a later round's probe hears it whole.
        if windowCutsSpeech, let last = wordRanges().last {
            candidate.removeSubrange(last)
        }

        // Edge dedupe: the probe re-hears the words either side of the gap,
        // often on a slightly shifted frame and sometimes as a different
        // word ("Meu" for "Mio"). The same text within the tolerance, or any
        // text at the same frames, is the neighbour, not a recovery. Genuine
        // stutters ("I I") sit beyond the tolerance.
        func echoesNeighbor(_ range: Range<Int>, _ neighbor: (text: String, timestamp: Int)) -> Bool {
            let distance = abs(candidate[range.lowerBound].timestamp - neighbor.timestamp)
            if distance <= samePositionFrames { return true }
            return !neighbor.text.isEmpty && text(range) == neighbor.text && distance <= edgeToleranceFrames
        }
        while let leadWord, let first = wordRanges().first, echoesNeighbor(first, leadWord) {
            candidate.removeSubrange(first)
        }
        while let tailWord, let last = wordRanges().last, echoesNeighbor(last, tailWord) {
            candidate.removeSubrange(last)
        }

        // At most one trailing punctuation piece ("grazie.." came from two).
        while candidate.count >= 2,
            isPunctuation(candidate[candidate.count - 1].token),
            isPunctuation(candidate[candidate.count - 2].token)
        {
            candidate.removeLast()
        }
        // The closing mark after the gap closes the run; a second one would
        // double it. Symbols ("5%", "$") and opening marks stay.
        if gapEndsAtPunctuation, let last = candidate.last, isClosingMarkPiece(last.token, vocabulary: vocabulary) {
            candidate.removeLast()
        }
        trimHead()

        return candidate
    }

    #if DEBUG
    internal func speechLikeSecondsForTesting(from startSample: Int, to endSample: Int) throws -> Double {
        try speechLikeSeconds(from: startSample, to: endSample, threshold: adaptiveSpeechRmsThreshold())
    }

    internal func adaptiveSpeechRmsThresholdForTesting() throws -> Float {
        try adaptiveSpeechRmsThreshold()
    }
    #endif

    /// The smallest inter-token gap, in encoder frames, a repair probe looks
    /// at. The rules for gaps shorter than `seamGapFullWindowMinGapSeconds`
    /// (skip a gap inside a word, complete a word the gap end cuts through,
    /// drop re-heard bordering words) need word boundaries. Without a word
    /// guard (`spliceSafeTokenIds == nil`: tdtJa's unspaced vocabulary, or
    /// none) every piece counts as a word, and short-gap probes splice
    /// re-heard neighbour text back in ("モデルモデル", issue #1031), so those
    /// vocabularies probe only the longer gaps.
    static func seamGapMinGapFrames(minGapSeconds: Double, spliceSafeTokenIds: Set<Int>?) -> Int {
        let frameDuration = ASRConstants.secondsPerEncoderFrame
        let minGapFrames = max(2, Int(minGapSeconds / frameDuration))
        guard spliceSafeTokenIds == nil else { return minGapFrames }
        return max(minGapFrames, Int(seamGapFullWindowMinGapSeconds / frameDuration))
    }

    /// Whether dropped words could sit right before `stream[index]`, the
    /// token that ends a gap. A gap inside a word (slow "mille … novecento"
    /// between the pieces of "1929", or "E" … "'" written for "È") has
    /// nothing to splice. A punctuation mark normally follows its word within
    /// a few frames, so one that trails by a long gap closes a phrase that
    /// was dropped ("night." … "," in issue #1250), unless a continuation
    /// piece after it shows that it sits inside a word ("3" "." "5").
    /// Without a word guard every piece counts as a word.
    static func canSpliceBefore(
        _ index: Int,
        in stream: [TokenWindow],
        isLongGap: Bool,
        spliceSafeTokenIds: Set<Int>?,
        vocabulary: [Int: String]
    ) -> Bool {
        guard let safeIds = spliceSafeTokenIds else { return true }
        guard isPunctuationOnlyPiece(stream[index].token, vocabulary: vocabulary) else {
            return safeIds.contains(stream[index].token)
        }
        guard isLongGap, !isApostrophePiece(stream[index].token, vocabulary: vocabulary) else { return false }
        let following = stream[index...].first { !isPunctuationOnlyPiece($0.token, vocabulary: vocabulary) }
        guard let following else { return true }
        return safeIds.contains(following.token)
    }

    /// A piece that ends a phrase or sentence (".", ",", "?", "。"), as
    /// opposed to symbols ("%", "$") and opening marks ("¿", "¡").
    static func isClosingMarkPiece(_ id: Int, vocabulary: [Int: String]) -> Bool {
        guard let piece = vocabulary[id]?.trimmingCharacters(in: .whitespaces), !piece.isEmpty else { return false }
        return piece.unicodeScalars.allSatisfy { closingMarkScalars.contains($0) }
    }

    private static let closingMarkScalars = CharacterSet(
        charactersIn: ".,?!:;\u{2026}\u{3002}\u{3001}\u{FF0C}\u{FF1F}\u{FF01}\u{FF1B}\u{FF1A}")

    /// A lone apostrophe piece, straight or curly.
    static func isApostrophePiece(_ id: Int, vocabulary: [Int: String]) -> Bool {
        guard let piece = vocabulary[id] else { return false }
        return piece == "'" || piece == "\u{2019}"
    }

    /// The window placements a gap probe tries, in order, as (start sample,
    /// length) before clamping to the audio. A multi-second gap (the
    /// seam-drop class this pass was built for) gets the full-length
    /// placements first — cold-start AT the gap (replaying the pre-gap noise
    /// can re-blank), then gap-centred — see "Placement matters" in
    /// LongTranscription.md. The short window (the gap plus `padSamples`
    /// either side, padded to the model window by the encoder) is their
    /// fallback, and the only placement for a shorter gap. A long gap that
    /// none of them recovers is tried again with `retryPadSamples` either
    /// side.
    static func seamGapProbePlacements(
        gapStartSample: Int,
        gapEndSample: Int,
        isLongGap: Bool,
        windowSamples: Int,
        padSamples: Int,
        retryPadSamples: [Int] = []
    ) -> [(start: Int, length: Int)] {
        func shortWindow(pad: Int) -> (start: Int, length: Int) {
            (gapStartSample - pad, gapEndSample - gapStartSample + 2 * pad)
        }
        guard isLongGap else { return [shortWindow(pad: padSamples)] }
        return [
            (gapStartSample, windowSamples),
            ((gapStartSample + gapEndSample) / 2 - windowSamples / 2, windowSamples),
            shortWindow(pad: padSamples),
        ] + retryPadSamples.map(shortWindow)
    }

    /// The windows tried on the span after the last word, in order, as
    /// (start sample, length). Each ends with the speech rather than the
    /// file, like the chunker's final window, unless the window length caps
    /// it first, and starts a little before the span: a full-length window
    /// would replay the history that dropped it.
    /// A span longer than the window also gets one over its last half window,
    /// since the others can end in a long pause before the final phrase.
    static func trailingGapProbePlacements(
        gapStartSample: Int,
        speechEndSample: Int,
        isLongGap: Bool,
        windowSamples: Int,
        padSamples: Int,
        retryPadSamples: [Int]
    ) -> [(start: Int, length: Int)] {
        let pads = isLongGap ? [padSamples] + retryPadSamples : [padSamples]
        var placements = pads.map { pad in
            let start = max(0, gapStartSample - pad)
            return (start: start, length: min(speechEndSample - start, windowSamples))
        }
        if speechEndSample - gapStartSample > windowSamples {
            let frameSamples = ASRConstants.samplesPerEncoderFrame
            let start = (speechEndSample - windowSamples / 2) / frameSamples * frameSamples
            placements.append((start: start, length: speechEndSample - start))
        }
        return placements
    }

    /// One gap probe of the repair pass: the gap, the words bordering it,
    /// and the audio of each window placement, in the order they are tried.
    private struct SeamGapProbe: Sendable {
        let gapStartFrame: Int
        let gapEndFrame: Int
        let leadWord: (text: String, timestamp: Int)?
        let tailWord: (text: String, timestamp: Int)?
        let gapEndsAtPunctuation: Bool
        let placements: [(start: Int, audio: [Float], isLastChunk: Bool)]
    }

    /// Re-decode gaps between words, before the first one, or after the last
    /// one, that plausibly contain dropped speech with a fresh seam-free
    /// window and splice in only in-gap words (issue
    /// #758). Genuine silence splices nothing. See "Post-Merge Repair Pass"
    /// in Documentation/ASR/LongTranscription.md. The probes of a pass are
    /// independent (they read the pre-pass tokens), so they run across the
    /// worker pool and are applied in gap order.
    private func repairSeamGaps(
        in tokens: [TokenWindow],
        using workers: [AsrManager],
        decoderLayers: Int,
        maxModelSamples: Int,
        ladderSeconds: [Double],
        minGapSeconds: Double,
        speechRmsThreshold: Float,
        spliceSafeTokenIds: Set<Int>?,
        vocabulary: [Int: String],
        language: Language?,
        repairHandler: (@Sendable (AsrManager.RepairProgress) -> Void)?
    ) async throws -> [TokenWindow] {
        let frameSamples = ASRConstants.samplesPerEncoderFrame
        let frameDuration = ASRConstants.secondsPerEncoderFrame
        let minGapFrames = Self.seamGapMinGapFrames(
            minGapSeconds: minGapSeconds, spliceSafeTokenIds: spliceSafeTokenIds)
        let fullWindowMinGapFrames = Int(Self.seamGapFullWindowMinGapSeconds / frameDuration)
        // Same frame-aligned usable window size the chunker uses (no context
        // reservation — the repair window is decoded standalone). With a
        // ladder encoder the probe runs on its smallest function: the splice
        // keeps in-gap tokens only and a residual gap gets its own probe in
        // the next round, so the short window recovers as much for a third
        // of the encoder time.
        let probeSamples = ladderSeconds.first.map { min(Int($0 * Double(ASRConstants.sampleRate)), maxModelSamples) }
        let windowSamples = max(
            frameSamples,
            ((probeSamples ?? maxModelSamples) - ASRConstants.melHopSize) / frameSamples * frameSamples
        )
        let padSamples =
            Int(Self.seamGapShortWindowPadSeconds * Double(ASRConstants.sampleRate))
            / frameSamples * frameSamples

        let retryPadSamples = Self.seamGapRetryPadSeconds.map {
            Int($0 * Double(ASRConstants.sampleRate)) / frameSamples * frameSamples
        }

        var working = tokens
        var probes = 0
        var probedGaps = Set<Range<Int>>()
        // The blanks at the edges of the file are reproduced on v3-family
        // decoding. Other models retain their existing interior-only repair
        // path.
        let repairsFileEdges = await workers[0].modelVersion?.isV3Family == true
        let firstGapIndex = repairsFileEdges ? -1 : 0
        let speechEndSample = repairsFileEdges ? try speechEndSamples() : 0
        // Iterate so a partial recovery's residual gap (one end has moved)
        // gets its own probe; yielded-nothing gaps are memoized and skipped.
        for round in 1...3 {
            var passProbes: [SeamGapProbe] = []
            let lastGapIndex = repairsFileEdges ? working.count - 1 : working.count - 2

            for index in stride(from: firstGapIndex, through: lastGapIndex, by: 1) {
                guard probes < maxSeamGapRepairs else { break }

                let current = index >= 0 ? working[index] : nil
                let next = index + 1 < working.count ? working[index + 1] : nil
                // Conservative end of the current token: its decoded duration
                // when present, else one frame (mirrors mergeChunks).
                let gapStartFrame = current.map { $0.timestamp + max(1, $0.duration) } ?? 0
                let gapEndFrame = next?.timestamp ?? speechEndSample / frameSamples
                guard gapEndFrame - gapStartFrame >= minGapFrames else { continue }
                guard !probedGaps.contains(gapStartFrame..<gapEndFrame) else { continue }
                let isLongGap = gapEndFrame - gapStartFrame >= fullWindowMinGapFrames
                if next != nil,
                    !Self.canSpliceBefore(
                        index + 1, in: working, isLongGap: isLongGap,
                        spliceSafeTokenIds: spliceSafeTokenIds, vocabulary: vocabulary)
                {
                    continue
                }

                let gapStartSample = gapStartFrame * frameSamples
                let gapEndSample = min(gapEndFrame * frameSamples, totalSamples)
                guard gapEndSample > gapStartSample else { continue }

                let speechSeconds = try speechLikeSeconds(
                    from: gapStartSample, to: gapEndSample, threshold: speechRmsThreshold)
                guard speechSeconds >= seamGapMinSpeechSeconds else { continue }
                probedGaps.insert(gapStartFrame..<gapEndFrame)
                probes += 1

                let candidates =
                    next == nil
                    ? Self.trailingGapProbePlacements(
                        gapStartSample: gapStartSample,
                        speechEndSample: speechEndSample,
                        isLongGap: isLongGap,
                        windowSamples: windowSamples,
                        padSamples: padSamples,
                        retryPadSamples: retryPadSamples)
                    : Self.seamGapProbePlacements(
                        gapStartSample: gapStartSample,
                        gapEndSample: gapEndSample,
                        isLongGap: isLongGap,
                        windowSamples: windowSamples,
                        padSamples: padSamples,
                        retryPadSamples: retryPadSamples)
                var placements: [(start: Int, audio: [Float], isLastChunk: Bool)] = []
                // A window reaching the end of the speech is the last one: it
                // flushes, and (after the last word) splices its final word.
                let audioEndSample = next == nil ? speechEndSample : totalSamples
                if index < 0 {
                    // A full window from sample zero repeats the cut that blanked.
                    // End at the first surviving token instead; residual interior
                    // gaps in a partial recovery use the existing later passes.
                    let windowEnd = min(gapEndSample, windowSamples)
                    let windowAudio = try readSamples(offset: 0, count: windowEnd)
                    placements.append((0, windowAudio, windowEnd >= audioEndSample))
                }
                for candidate in index < 0 ? [] : candidates {
                    let length = min(candidate.length, windowSamples)
                    var windowStart = max(0, min(candidate.start, totalSamples - length))
                    windowStart = windowStart / frameSamples * frameSamples
                    let windowEnd = min(windowStart + length, totalSamples)
                    guard windowEnd > windowStart else { continue }
                    let windowAudio = try readSamples(offset: windowStart, count: windowEnd - windowStart)
                    placements.append((windowStart, windowAudio, windowEnd >= audioEndSample))
                }

                passProbes.append(
                    SeamGapProbe(
                        gapStartFrame: gapStartFrame,
                        gapEndFrame: gapEndFrame,
                        leadWord: index >= 0
                            ? Self.neighborWord(
                                in: working, from: index, step: -1,
                                spliceSafeTokenIds: spliceSafeTokenIds, vocabulary: vocabulary)
                            : nil,
                        tailWord: next == nil
                            ? nil
                            : Self.neighborWord(
                                in: working, from: index + 1, step: 1,
                                spliceSafeTokenIds: spliceSafeTokenIds, vocabulary: vocabulary),
                        // Without word boundaries such a gap was always probed
                        // and its marks kept.
                        gapEndsAtPunctuation: spliceSafeTokenIds != nil
                            && next.map { Self.isClosingMarkPiece($0.token, vocabulary: vocabulary) } == true,
                        placements: placements
                    ))
            }

            guard !passProbes.isEmpty else { break }

            let gapCount = passProbes.count
            var recoveredByProbe = [[TokenWindow]](repeating: [], count: gapCount)
            var finishedCount = 0
            repairHandler?(.init(round: round, finishedCount: finishedCount, gapCount: gapCount))

            func collect(_ finished: Int, _ recovered: [TokenWindow]) {
                recoveredByProbe[finished] = recovered
                finishedCount += 1
                repairHandler?(.init(round: round, finishedCount: finishedCount, gapCount: gapCount))
            }

            let reuse = self.reuse
            try await withThrowingTaskGroup(of: (Int, Int, [TokenWindow]).self) { group in
                var availableWorkers = Array(workers.indices)
                for (probeIndex, probe) in passProbes.enumerated() {
                    if availableWorkers.isEmpty, let (finished, workerIndex, recovered) = try await group.next() {
                        collect(finished, recovered)
                        availableWorkers.append(workerIndex)
                    }
                    let workerIndex = availableWorkers.removeFirst()
                    let worker = workers[workerIndex]
                    group.addTask {
                        let recovered = try await Self.recoverSeamGap(
                            probe,
                            using: worker,
                            decoderLayers: decoderLayers,
                            maxModelSamples: maxModelSamples,
                            spliceSafeTokenIds: spliceSafeTokenIds,
                            vocabulary: vocabulary,
                            language: language,
                            reuse: reuse
                        )
                        return (probeIndex, workerIndex, recovered)
                    }
                }
                for try await (finished, _, recovered) in group {
                    collect(finished, recovered)
                }
            }

            var inserts: [TokenWindow] = []
            for (probe, recovered) in zip(passProbes, recoveredByProbe) where !recovered.isEmpty {
                logger.info(
                    "Seam-gap repair: recovered \(recovered.count) tokens in "
                        + String(format: "%.2fs", Double(probe.gapStartFrame) * frameDuration) + "–"
                        + String(format: "%.2fs", Double(probe.gapEndFrame) * frameDuration) + " gap"
                )
                inserts.append(contentsOf: recovered)
            }

            guard !inserts.isEmpty else { break }
            working.append(contentsOf: inserts)
            working.sort { $0.timestamp < $1.timestamp }
        }

        return working
    }

    /// Decode one probe's placements in order and return the first confident
    /// splice candidate (empty when every placement yields nothing).
    private static func recoverSeamGap(
        _ probe: SeamGapProbe,
        using manager: AsrManager,
        decoderLayers: Int,
        maxModelSamples: Int,
        spliceSafeTokenIds: Set<Int>?,
        vocabulary: [Int: String],
        language: Language?,
        reuse: BatchWindowReuseCache?
    ) async throws -> [TokenWindow] {
        for placement in probe.placements {
            let (windowTokens, windowTimestamps, windowConfidences, windowDurations) =
                try await transcribeChunk(
                    samples: placement.audio,
                    contextSamples: 0,
                    chunkStart: placement.start,
                    isLastChunk: placement.isLastChunk,
                    using: manager,
                    decoderLayers: decoderLayers,
                    maxModelSamples: maxModelSamples,
                    language: language,
                    reuse: reuse
                )

            guard windowTokens.count == windowTimestamps.count,
                windowTokens.count == windowConfidences.count
            else { continue }
            let durations =
                windowDurations.count == windowTokens.count
                ? windowDurations : Array(repeating: 0, count: windowTokens.count)

            let candidate = spliceCandidate(
                windowTokens: windowTokens,
                windowTimestamps: windowTimestamps,
                windowConfidences: windowConfidences,
                windowDurations: durations,
                gapStartFrame: probe.gapStartFrame,
                gapEndFrame: probe.gapEndFrame,
                leadWord: probe.leadWord,
                tailWord: probe.tailWord,
                gapEndsAtPunctuation: probe.gapEndsAtPunctuation,
                windowCutsSpeech: probe.tailWord == nil && !placement.isLastChunk,
                spliceSafeTokenIds: spliceSafeTokenIds,
                vocabulary: vocabulary
            )
            // A low-confidence candidate is a hallucination over noise, not
            // a recovery; try the next placement.
            if !candidate.isEmpty, isConfidentSplice(candidate) { return candidate }
        }
        return []
    }

    /// Cumulative duration of speech-like audio (per-frame RMS above the
    /// given adaptive threshold) between two sample offsets.
    private func speechLikeSeconds(from startSample: Int, to endSample: Int, threshold: Float) throws -> Double {
        let frameSamples = ASRConstants.samplesPerEncoderFrame
        var speechFrames = 0
        var offset = startSample
        while offset + frameSamples <= endSample {
            let samples = try readSamples(offset: offset, count: frameSamples)
            var sum: Float = 0
            for sample in samples {
                sum += sample * sample
            }
            if sqrt(sum / Float(samples.count)) > threshold {
                speechFrames += 1
            }
            offset += frameSamples
        }
        return Double(speechFrames) * ASRConstants.secondsPerEncoderFrame
    }
}
