@preconcurrency import CoreML
import Foundation

/// Audio to token times and to end-of-turn probabilities with one pack's models. Shared by the recording and live managers.
struct TinyAsrPipeline {
    let models: TinyAsrModels
    private let features: TinyAsrFeatures

    init(models: TinyAsrModels) throws {
        self.models = models
        features = try TinyAsrFeatures()
    }

    /// The decode-time boosting state for a vocabulary, or `nil` when no term is usable.
    func vocabularyBias(for terms: [CustomVocabularyTerm]) -> NemotronVocabularyBias? {
        NemotronVocabularyBias(
            terms: terms,
            tdtVocabulary: Dictionary(uniqueKeysWithValues: models.vocabulary.enumerated().map { ($0, $1) }))
    }

    /// Transcribes window by window.
    func tokenTimings(
        in audio: [Float], language: TinyAsrLanguage, beamWidth: Int, bias: NemotronVocabularyBias?
    ) throws -> [TokenTiming] {
        var timings: [TokenTiming] = []
        var position = 0
        var context = 0
        var startsSentence = true
        while position < audio.count {
            try Task.checkCancellation()
            let start = max(0, position - context)
            let end = min(audio.count, start + TinyAsrConfig.maxWindowSamples)
            var words = TinyAsrSegmenter.words(
                from: try windowTimings(
                    in: Array(audio[start..<end]), startingAt: start, language: language, beamWidth: beamWidth,
                    bias: bias))
            if context > 0 {
                words = TinyAsrSegmenter.words(words, startingAt: Self.seconds(position))
            }
            guard end < audio.count else {
                timings += TinyAsrText.finished(words, startsSentence: startsSentence).flatMap { $0 }
                break
            }
            let cut = TinyAsrSegmenter.cut(words, position: position, windowEnd: end)
            let finished = Array(words.prefix(cut.wordCount))
            timings += TinyAsrText.finished(finished, startsSentence: startsSentence).flatMap { $0 }
            startsSentence = finished.last.map(TinyAsrSegmenter.endsSentence) ?? startsSentence
            context = cut.contextSamples
            position = max(cut.sample, position + TinyAsrConfig.samplesPerOutputFrame)
        }
        return timings
    }

    /// Transcribes one window of at most `TinyAsrConfig.maxWindowSamples` samples, with times from `startingAt` on.
    func windowTimings(
        in audio: [Float], startingAt start: Int, language: TinyAsrLanguage, beamWidth: Int,
        bias: NemotronVocabularyBias?
    ) throws -> [TokenTiming] {
        let search = try TinyAsrSearch(models: models, language: language)
        let tokens = try search.search(
            encoded: try encode(audio, language: language), beamWidth: beamWidth, bias: bias)
        return tokenTimings(for: tokens, windowStart: start)
    }

    func endOfTurnProbability(audio: [Float], language: TinyAsrLanguage) throws -> Float {
        guard let model = models.endOfTurn else {
            throw ASRError.processingFailed("The TinyASR pack \(models.settings.pack) has no end-of-turn model")
        }
        let turn = Self.wholeFrames(audio.suffix(TinyAsrConfig.maxWindowSamples))
        let encoded = try encode(turn, language: language, trailingSilence: 0)
        let search = try TinyAsrSearch(models: models, language: language)
        let tokens = try search.search(encoded: encoded, beamWidth: 1, bias: nil)
            .filter { $0.id != TinyAsrConfig.endOfUtteranceId }
        let hidden = try search.decoderOutput(after: tokens)

        let dim = TinyAsrConfig.encoderDim
        let frames = TinyAsrConfig.endOfTurnFrames
        let recent = Array(encoded.suffix(frames * dim))
        let missing = frames - recent.count / dim
        let output = try model.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "encoder": Self.array(
                    [Float](repeating: 0, count: missing * dim) + recent, shape: [1, frames, dim]),
                "mask": Self.array((0..<frames).map { $0 < missing ? 0 : 1 }, shape: [1, frames]),
                "hidden": Self.array(hidden, shape: [1, hidden.count]),
            ]))
        guard let probability = output.featureValue(for: "probability")?.multiArrayValue else {
            throw ASRError.processingFailed("TinyASR end-of-turn model produced no `probability`")
        }
        return probability[0].floatValue
    }

    private static func array(_ values: [Float], shape: [Int]) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map { $0 as NSNumber }, dataType: .float32)
        array.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
            for index in values.indices { buffer[index] = values[index] }
        }
        return array
    }

    /// Row-major `[frames, 512]` encoder output for up to `TinyAsrConfig.maxWindowSamples` samples.
    private func encode(
        _ audio: [Float], language: TinyAsrLanguage, trailingSilence: Int = TinyAsrConfig.trailingSilence
    ) throws -> [Float] {
        let samples = Self.framed(audio, trailingSilence: trailingSilence)
        let window = TinyAsrConfig.windowFrames
        let bins = TinyAsrConfig.melBins
        let mel = features.extract(samples)
        let melFrames = mel.count / bins
        let validInner = (melFrames - TinyAsrConfig.frontEndFrames) / 2
        let inner = (window - TinyAsrConfig.frontEndFrames) / 2

        let input = try MLMultiArray(shape: [1, 1, window as NSNumber, bins as NSNumber], dataType: .float32)
        input.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
            for index in mel.indices { buffer[index] = mel[index] }
            for index in mel.count..<buffer.count { buffer[index] = log(Float.ulpOfOne) }
        }
        let mask = try MLMultiArray(shape: [1, 1, 1, inner as NSNumber], dataType: .float32)
        mask.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
            for index in 0..<inner { buffer[index] = index < validInner ? 1 : 0 }
        }
        let languageIndex = try MLMultiArray(shape: [1], dataType: .int32)
        languageIndex[0] = NSNumber(value: try models.settings.index(of: language))

        let output = try models.encoder.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "features": input, "mask": mask, "language": languageIndex,
            ]))
        guard let encoded = output.featureValue(for: "encoder")?.multiArrayValue else {
            throw ASRError.processingFailed("TinyASR encoder produced no `encoder` output")
        }
        return try Self.frames(of: encoded, count: (validInner + 1) / 2)
    }

    /// The end of `audio`, as long as it can be without added silence, which would make the pause look longer.
    private static func wholeFrames(_ audio: ArraySlice<Float>) -> [Float] {
        let extra = TinyAsrConfig.frontEndFrames
        let steps = (audio.count / TinyAsrConfig.hopLength - extra) / TinyAsrConfig.frameMultiple
        guard steps > 0 else { return Array(audio) }
        return Array(audio.suffix((steps * TinyAsrConfig.frameMultiple + extra) * TinyAsrConfig.hopLength))
    }

    /// Audio and the silence after it, extended so every encoder stack downsamples evenly.
    private static func framed(_ audio: [Float], trailingSilence: Int) -> [Float] {
        let count = audio.count + trailingSilence
        let multiple = TinyAsrConfig.frameMultiple
        let extra = TinyAsrConfig.frontEndFrames
        let frames = (max(TinyAsrFeatures.frameCount(sampleCount: count) - extra, 1) + multiple - 1) / multiple
        let padded = max(count, (frames * multiple + extra) * TinyAsrConfig.hopLength)
        return audio + [Float](repeating: 0, count: padded - audio.count)
    }

    /// The first `count` frames of a `[1, 512, 1, S]` output, as rows.
    private static func frames(of array: MLMultiArray, count: Int) throws -> [Float] {
        let dim = TinyAsrConfig.encoderDim
        let channelStride = array.strides[1].intValue
        let frameStride = array.strides[3].intValue
        var rows = [Float](repeating: 0, count: count * dim)
        guard array.dataType == .float32 else {
            throw ASRError.processingFailed("TinyASR encoder output is not Float32")
        }
        array.withUnsafeBufferPointer(ofType: Float.self) { buffer in
            for frame in 0..<count {
                for channel in 0..<dim {
                    rows[frame * dim + channel] = buffer[channel * channelStride + frame * frameStride]
                }
            }
        }
        return rows
    }

    private func tokenTimings(for tokens: [TinyAsrToken], windowStart: Int) -> [TokenTiming] {
        tokens.compactMap { token in
            guard token.id != TinyAsrConfig.endOfUtteranceId, models.vocabulary.indices.contains(token.id) else {
                return nil
            }
            let sample = windowStart + token.frame * TinyAsrConfig.samplesPerOutputFrame
            return TokenTiming(
                token: models.vocabulary[token.id], tokenId: token.id,
                startTime: max(0, Self.seconds(sample)),
                endTime: max(0, Self.seconds(sample + TinyAsrConfig.samplesPerOutputFrame)),
                confidence: exp(token.logProbability))
        }
    }

    private static func seconds(_ sample: Int) -> TimeInterval {
        TimeInterval(sample) / TimeInterval(TinyAsrConfig.sampleRate)
    }
}
