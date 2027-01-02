import Foundation

/// The state of a live transcription: kept audio, where speech is, final text and the open sentence. Runs no models.
///
/// The rules and their times are the reference runtime's, rounded to the VAD's 0.256 s chunks.
struct TinyAsrLiveSession {
    /// The open sentence's audio, with long silences shortened.
    struct Region {
        let start: Int
        let audio: TinyAsrSilence.Shortened
    }

    /// Chunks of silence that end a sentence whatever the end-of-turn model says (3 s), and without one (1.8 s).
    static let pauseChunks = 12
    static let pauseChunksWithoutModel = 7
    /// Audio heard after a sentence end before it is trusted.
    private static let sureAfter: TimeInterval = 1.5
    /// New audio between two decodes of running speech.
    private static let refreshSamples = TinyAsrConfig.sampleRate / 2

    private(set) var finalText = ""
    private(set) var finalWords: [WordTiming] = []
    private(set) var openWords: [TinyAsrSegmenter.Word] = []
    var hasNewText = false

    private(set) var vadState: VadState?
    private(set) var hasSpoken = false
    private(set) var quietChunks = 0
    var saidFinished = false

    /// Audio from sample `audioStart` of the stream on.
    private var audio: [Float] = []
    private var audioStart = 0
    private var processed = 0
    private var decodedTo = 0
    private var speech: [Range<Int>] = []
    private var isSpeech = false
    private var openStart = 0
    private var contextSamples = 0
    private var turnStart = 0
    private(set) var hasUndecodedSpeech = false
    private var previousEnds: [(time: TimeInterval, text: String)] = []
    private var startsSentence = true

    var transcript: String {
        join(finalText, text(of: startsSentence ? TinyAsrText.capitalizingFirstLetter(openWords) : openWords))
    }

    // MARK: - Audio

    mutating func append(_ samples: [Float]) {
        audio += samples
    }

    mutating func padToWholeChunk(_ size: Int) {
        let rest = (audioStart + audio.count - processed) % size
        if rest > 0 { audio += [Float](repeating: 0, count: size - rest) }
    }

    /// The next chunk the VAD has not heard.
    func nextChunk(_ size: Int) -> [Float]? {
        let start = processed - audioStart
        guard start + size <= audio.count else { return nil }
        return Array(audio[start..<start + size])
    }

    mutating func advance(by count: Int, probability: Float, vadState: VadState?) {
        self.vadState = vadState
        let chunk = processed..<processed + count
        processed = chunk.upperBound
        isSpeech = TinyAsrSilence.isSpeech(probability, after: isSpeech)
        guard isSpeech else {
            quietChunks += 1
            if !hasSpoken { skipSilence() }
            return
        }
        if let last = speech.last, last.upperBound == chunk.lowerBound {
            speech[speech.count - 1] = last.lowerBound..<chunk.upperBound
        } else {
            speech.append(chunk)
        }
        quietChunks = 0
        saidFinished = false
        hasSpoken = true
        hasUndecodedSpeech = true
    }

    /// Before anyone speaks only the last second is kept.
    private mutating func skipSilence() {
        let start = processed - TinyAsrConfig.sampleRate
        guard start > openStart else { return }
        turnStart = start
        restart(at: start, contextSamples: 0)
    }

    /// The pause has begun or enough new speech has come.
    var isDecodeDue: Bool {
        hasUndecodedSpeech && (quietChunks > 0 || processed - decodedTo >= Self.refreshSamples)
    }

    /// The speaker's turn so far, for the end-of-turn model.
    var turnAudio: [Float] {
        Array(audio[max(0, turnStart - audioStart)..<processed - audioStart])
    }

    /// What the next decode hears, or `nil` without speech.
    func openRegion() -> Region? {
        let start = max(audioStart, openStart - contextSamples)
        let heard = speech.compactMap { range -> Range<Int>? in
            let clamped = range.clamped(to: start..<processed)
            return clamped.isEmpty ? nil : clamped.lowerBound - start..<clamped.upperBound - start
        }
        guard !heard.isEmpty else { return nil }
        let samples = Array(audio[start - audioStart..<processed - audioStart])
        return Region(start: start, audio: TinyAsrSilence.shorten(samples, speech: heard))
    }

    // MARK: - Text

    /// Takes the words of a decode. `decodedSamples` is set when the region did not fit the window.
    mutating func update(with timings: [TokenTiming], region: Region, decodedSamples: Int?) {
        let offset = Self.seconds(region.start)
        let words = TinyAsrSegmenter.words(
            TinyAsrSegmenter.words(
                from: timings.map { timing in
                    let start = offset + region.audio.originalTime(timing.startTime)
                    return TokenTiming(
                        token: timing.token, tokenId: timing.tokenId, startTime: start,
                        endTime: start + timing.endTime - timing.startTime, confidence: timing.confidence)
                }), startingAt: Self.seconds(openStart))
        hasNewText = true
        if let decodedSamples {
            let end = region.start + Self.samples(region.audio.originalTime(Self.seconds(decodedSamples)))
            let cut = TinyAsrSegmenter.cut(words, position: openStart, windowEnd: end)
            openWords = words
            makeFinal(cut.wordCount)
            openWords = []
            restart(
                at: max(cut.sample, openStart + TinyAsrConfig.samplesPerOutputFrame), contextSamples: cut.contextSamples
            )
            return
        }
        decodedTo = processed
        hasUndecodedSpeech = false
        // The model can go blank on a short sentence it wrote before.
        guard !words.isEmpty else { return }
        openWords = words
        let ends = words.filter(TinyAsrSegmenter.endsSentence).map {
            (time: $0.last?.startTime ?? 0, text: TinyAsrSegmenter.text(of: $0))
        }
        defer { previousEnds = ends }
        guard let index = words.indices.dropLast().last(where: { TinyAsrSegmenter.endsSentence(words[$0]) }),
            let end = words[index].last?.startTime, let next = words[index + 1].first?.startTime,
            Self.seconds(processed) - end >= Self.sureAfter,
            previousEnds.contains(where: {
                abs($0.time - end) < 0.12 && $0.text == TinyAsrSegmenter.text(of: words[index])
            })
        else { return }
        makeFinal(index + 1)
        restart(at: Self.samples((end + next) / 2), contextSamples: TinyAsrConfig.sentenceContextSamples)
    }

    /// The speaker finished: the open words are final and end with a mark.
    mutating func endSentence(fullStop: String) {
        if let last = openWords.last, let token = last.last, !TinyAsrSegmenter.endsSentence(last) {
            var text = token.token
            while let character = text.last, ",;:-–—".contains(character) { text.removeLast() }
            openWords[openWords.count - 1][last.count - 1] = token.replacingText(text + fullStop)
        }
        finalizeOpenWords()
        restart(at: processed, contextSamples: 0)
        hasSpoken = false
        saidFinished = false
        hasUndecodedSpeech = false
        turnStart = processed
        trim()
    }

    mutating func finalizeOpenWords() {
        makeFinal(openWords.count)
    }

    private mutating func makeFinal(_ count: Int) {
        guard count > 0 else { return }
        let words = TinyAsrText.finished(Array(openWords.prefix(count)), startsSentence: startsSentence)
        finalText = join(finalText, text(of: words))
        finalWords += TinyAsrWordTimes.wordTimings(
            from: words.flatMap { $0 }, speech: speech, startingAt: finalWords.last?.endTime ?? 0)
        startsSentence = words.last.map(TinyAsrSegmenter.endsSentence) ?? startsSentence
        openWords.removeFirst(count)
        hasNewText = true
    }

    private mutating func restart(at sample: Int, contextSamples: Int) {
        openStart = sample
        self.contextSamples = contextSamples
        previousEnds = []
        trim()
    }

    /// Drops audio no later decode or end-of-turn check can need.
    private mutating func trim() {
        let turnWindow = processed - TinyAsrConfig.maxWindowSamples
        let keep = min(openStart - contextSamples, max(turnStart, turnWindow), processed)
        guard keep > audioStart else { return }
        audio.removeFirst(keep - audioStart)
        audioStart = keep
        speech.removeAll { $0.upperBound <= keep }
    }

    private func text(of words: [TinyAsrSegmenter.Word]) -> String {
        words.flatMap { $0 }.map(\.token).joined().replacingOccurrences(of: "▁", with: " ")
            .trimmingCharacters(in: .whitespaces)
    }

    private func join(_ first: String, _ second: String) -> String {
        first.isEmpty || second.isEmpty ? first + second : first + " " + second
    }

    private static func seconds(_ sample: Int) -> TimeInterval {
        TimeInterval(sample) / TimeInterval(TinyAsrConfig.sampleRate)
    }

    private static func samples(_ time: TimeInterval) -> Int {
        Int((time * TimeInterval(TinyAsrConfig.sampleRate)).rounded())
    }
}
