@preconcurrency import CoreML
import Foundation

/// TinyASR output.
public struct TinyAsrTranscription: Sendable {
    public let text: String
    /// When the model wrote each token, which is about 0.3 s after its sound.
    public let tokenTimings: [TokenTiming]
    /// When each word was said.
    public let wordTimings: [WordTiming]
}

/// Transcribes speech with one language pack of TelegramMessenger/TinyASR.
///
/// Audio of any length is accepted. A recording longer than one encoder window (about 14 s) is cut at the last
/// sentence end in the window, or at its longest pause, and continued from there with some audio heard again.
/// Silero VAD finds the speech first, and long silences are shortened before the model hears them.
public actor TinyAsrManager {
    private let pipeline: TinyAsrPipeline
    private let vad: VadManager?
    private let paragraphs: TinyAsrParagraphs?
    private var vocabularyBias: NemotronVocabularyBias?

    /// - Parameter vad: Finds the speech. Pass `nil` only for audio without long silences: the model can write words
    ///   that were not said into them.
    /// - Parameter paragraphs: Lays long transcripts out in paragraphs. Without it the text is one line.
    public init(models: TinyAsrModels, vad: VadManager?, paragraphs: TinyAsrParagraphs? = nil) throws {
        pipeline = try TinyAsrPipeline(models: models)
        self.vad = vad
        self.paragraphs = paragraphs
    }

    /// Loads the models and Silero VAD from the default cache, downloading them if needed.
    ///
    /// - Parameter withParagraphs: Also load the model that lays long transcripts out in paragraphs.
    public static func load(
        pack: TinyAsrPack,
        precision: TinyAsrEncoderPrecision = .fp16,
        withParagraphs: Bool = false,
        progressHandler: ProgressHandler? = nil
    ) async throws -> TinyAsrManager {
        try TinyAsrManager(
            models: await TinyAsrModels.downloadAndLoad(
                pack: pack, precision: precision, progressHandler: progressHandler),
            vad: await VadManager(), paragraphs: withParagraphs ? await TinyAsrParagraphs.load() : nil)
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
        guard let vad else {
            return try transcription(
                try pipeline.tokenTimings(
                    in: audio, language: language, beamWidth: beamWidth, bias: vocabularyBias), speech: nil,
                language: language)
        }
        let speech = TinyAsrSilence.speech(
            probabilities: try await vad.process(audio).map(\.probability), chunkSize: VadManager.chunkSize,
            sampleCount: audio.count)
        let shortened = TinyAsrSilence.shorten(audio, speech: speech)
        let timings = try pipeline.tokenTimings(
            in: shortened.samples, language: language, beamWidth: beamWidth, bias: vocabularyBias)
        return try transcription(
            timings.map { timing in
                let start = shortened.originalTime(timing.startTime)
                return TokenTiming(
                    token: timing.token, tokenId: timing.tokenId, startTime: start,
                    endTime: start + timing.endTime - timing.startTime, confidence: timing.confidence)
            }, speech: speech, language: language)
    }

    /// Names and rare words to listen for. Pass an empty list to clear it.
    ///
    /// Uses the same decode-time boosting as `AsrManager` and the Nemotron engine. It works on greedy search, so
    /// `beamWidth` is ignored while a vocabulary is set.
    public func setCustomVocabulary(_ terms: [CustomVocabularyTerm]) {
        vocabularyBias = pipeline.vocabularyBias(for: terms)
    }

    /// How likely the speaker has finished (0 to 1), from the audio of their turn so far. It should end about 0.24 s
    /// into a pause. Only the last window of a longer turn is heard.
    ///
    /// Throws if the pack has no end-of-turn model (`TinyAsrModels.endOfTurn`).
    public func endOfTurnProbability(audio: [Float], language: TinyAsrLanguage) throws -> Float {
        try pipeline.endOfTurnProbability(audio: audio, language: language)
    }

    // MARK: - Private

    private func transcription(
        _ timings: [TokenTiming], speech: [Range<Int>]?, language: TinyAsrLanguage
    ) throws -> TinyAsrTranscription {
        let text = timings.map(\.token).joined().replacingOccurrences(of: "▁", with: " ")
            .trimmingCharacters(in: .whitespaces)
        return TinyAsrTranscription(
            text: try paragraphs?.format(text, language: language) ?? text, tokenTimings: timings,
            wordTimings: TinyAsrWordTimes.wordTimings(from: timings, speech: speech))
    }
}
