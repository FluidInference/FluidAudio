@preconcurrency import CoreML
import Foundation

/// TinyASR output.
public struct TinyAsrTranscription: Sendable {
    public let text: String
    public let tokenTimings: [TokenTiming]
    public var wordTimings: [WordTiming] { buildWordTimings(from: tokenTimings) }
}

/// Transcribes Hindi, Marathi and Urdu with TelegramMessenger/TinyASR.
///
/// Audio of any length is accepted. A recording longer than one encoder window (about 14 s) is cut at the last
/// sentence end in the window, or at its longest pause, and continued from there with some audio heard again.
public actor TinyAsrManager {
    private let models: TinyAsrModels
    private let features: TinyAsrFeatures

    public init(models: TinyAsrModels) throws {
        self.models = models
        self.features = try TinyAsrFeatures()
    }

    /// Loads models from the default cache, downloading them if needed.
    public static func load(
        precision: TinyAsrEncoderPrecision = .fp16,
        progressHandler: ProgressHandler? = nil
    ) async throws -> TinyAsrManager {
        try TinyAsrManager(
            models: await TinyAsrModels.downloadAndLoad(precision: precision, progressHandler: progressHandler))
    }

    /// Transcribes an audio file.
    public func transcribe(audioURL: URL, language: TinyAsrLanguage) async throws -> String {
        let converter = AudioConverter(sampleRate: Double(TinyAsrConfig.sampleRate))
        return try await transcribe(audio: try converter.resampleAudioFile(audioURL), language: language)
    }

    /// Transcribes 16 kHz mono samples in [-1, 1].
    public func transcribe(audio: [Float], language: TinyAsrLanguage) async throws -> String {
        try await transcribeDetailed(audio: audio, language: language).text
    }

    /// Transcribes 16 kHz mono samples in [-1, 1], with token and word times.
    ///
    /// - Parameter beamWidth: 1 for greedy search (fastest), up to `TinyAsrConfig.maxBeamWidth`.
    public func transcribeDetailed(
        audio: [Float], language: TinyAsrLanguage, beamWidth: Int = TinyAsrConfig.maxBeamWidth
    ) async throws -> TinyAsrTranscription {
        let search = try TinyAsrSearch(decoder: models.decoder, joint: models.joint, language: language)
        var timings: [TokenTiming] = []
        var position = 0
        var context = 0
        while position < audio.count {
            try Task.checkCancellation()
            let start = max(0, position - context)
            let end = min(audio.count, start + TinyAsrConfig.maxWindowSamples)
            let encoded = try encode(Array(audio[start..<end]), language: language)
            let tokens = try search.search(encoded: encoded, beamWidth: beamWidth)
            var words = TinyAsrSegmenter.words(
                from: tokenTimings(for: tokens, windowStart: start))
            if context > 0 {
                words = TinyAsrSegmenter.words(words, startingAt: Self.seconds(position))
            }
            guard end < audio.count, let cut = TinyAsrSegmenter.cut(words) else {
                timings += words.flatMap { $0 }
                position = end
                context = 0
                continue
            }
            timings += words.prefix(cut.wordCount).flatMap { $0 }
            context = cut.contextSamples
            position = max(cut.sample, position + TinyAsrConfig.samplesPerOutputFrame)
        }
        let text = timings.map(\.token).joined().replacingOccurrences(of: "▁", with: " ")
        return TinyAsrTranscription(text: text.trimmingCharacters(in: .whitespaces), tokenTimings: timings)
    }

    // MARK: - Private

    /// Row-major `[frames, 512]` encoder output for up to `TinyAsrConfig.maxWindowSamples` samples.
    private func encode(_ audio: [Float], language: TinyAsrLanguage) throws -> [Float] {
        let samples = Self.framed(audio)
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
        languageIndex[0] = NSNumber(value: language.index)

        let output = try models.encoder.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "features": input, "mask": mask, "language": languageIndex,
            ]))
        guard let encoded = output.featureValue(for: "encoder")?.multiArrayValue else {
            throw ASRError.processingFailed("TinyASR encoder produced no `encoder` output")
        }
        return try Self.frames(of: encoded, count: (validInner + 1) / 2)
    }

    /// Audio and its trailing silence, extended so every encoder stack downsamples evenly.
    private static func framed(_ audio: [Float]) -> [Float] {
        let count = audio.count + TinyAsrConfig.trailingSilence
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
            guard models.vocabulary.indices.contains(token.id) else { return nil }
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
