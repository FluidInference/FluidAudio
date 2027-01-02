import Accelerate
@preconcurrency import CoreML
import Foundation

/// The language heard in a recording.
public struct TinyAsrDetectedLanguage: Sendable, Equatable {
    /// The code as listed in the candidates, or the model's own code when none were given.
    public let code: String
    /// How sure the model is, among the candidates (0 to 1).
    public let probability: Float
}

/// Tells which of 78 languages is spoken, to pick a TinyASR pack and language before transcribing.
public actor TinyAsrLanguageDetector {
    /// An entry of `languages.json`, in the order of the model's output.
    struct Language: Decodable, Sendable, Equatable {
        let code: String
        /// Languages easily taken for this one. They receive its probability when it is not a candidate.
        let close: [String]
    }

    private let model: MLModel
    private let languages: [Language]
    private let vad: VadManager?
    private let features = TinyAsrLanguageFeatures()

    /// Codes the model can answer.
    public nonisolated let languageCodes: [String]

    /// - Parameter vad: Finds the speech, so that music and silence are not heard. Pass `nil` for audio that is all
    ///   speech.
    public init(directory: URL, vad: VadManager?) throws {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        model = try MLModel(
            contentsOf: directory.appendingPathComponent(ModelNames.TinyAsrLanguageId.modelFile),
            configuration: configuration)
        languages = try JSONDecoder().decode(
            [Language].self,
            from: Data(contentsOf: directory.appendingPathComponent(ModelNames.TinyAsrLanguageId.languagesFile)))
        languageCodes = languages.map(\.code).filter { $0 != Self.other }
        self.vad = vad
    }

    /// Loads the model and Silero VAD from the default cache, downloading them if needed.
    public static func load(progressHandler: ProgressHandler? = nil) async throws -> TinyAsrLanguageDetector {
        let vad = try await VadManager()
        return try await TinyAsrModels.loadRepo(.tinyAsrLanguageId, progressHandler: progressHandler) {
            try TinyAsrLanguageDetector(directory: $0, vad: vad)
        }
    }

    /// The likeliest of `candidates` in 16 kHz mono samples, from the first 30 s of speech.
    ///
    /// The answer is always a candidate, even if the speech is in none of them: its probability is then low.
    ///
    /// - Parameter candidates: Codes such as `TinyAsrLanguage.rawValue`. Variants that sound the same ("hi" and
    ///   "hi-Deva") cannot be told apart, so the first one listed is the answer. Empty for every language.
    /// - Returns: `nil` without speech, or if the model knows none of the candidates.
    public func detect(audio: [Float], candidates: [String] = []) async throws -> TinyAsrDetectedLanguage? {
        var heard = audio
        if let vad {
            let speech = TinyAsrSilence.speech(
                probabilities: try await vad.process(audio).map(\.probability), chunkSize: VadManager.chunkSize,
                sampleCount: audio.count)
            heard = Self.padded(speech, sampleCount: audio.count).flatMap { audio[$0] }
        }
        guard !heard.isEmpty else { return nil }
        return Self.pick(probabilities: try probabilities(of: heard), languages: languages, candidates: candidates)
    }

    // MARK: - Private

    private static let other = "other"
    /// Audio kept around each stretch of speech, for the edges of words.
    private static let speechPadding = TinyAsrConfig.sampleRate / 5

    private func probabilities(of audio: [Float]) throws -> [Float] {
        let mel = features.logMel(audio)
        let heard = max(1, min(audio.count, TinyAsrLanguageFeatures.maxSamples) / (2 * TinyAsrLanguageFeatures.hop))
        let mask = (0..<TinyAsrLanguageFeatures.frames / 2).map { Float($0 < heard ? 1 : 0) }
        let output = try model.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "mel": MLMultiArray(
                    MLShapedArray(
                        scalars: mel, shape: [1, TinyAsrLanguageFeatures.bins, TinyAsrLanguageFeatures.frames])),
                "mask": MLMultiArray(MLShapedArray(scalars: mask, shape: [1, mask.count])),
            ]))
        guard let result = output.featureValue(for: "probabilities")?.multiArrayValue, result.count == languages.count
        else {
            throw ASRError.processingFailed("The language model returned no probabilities")
        }
        return MLShapedArray<Float>(converting: result).scalars
    }

    /// Widens each range and joins those that then meet.
    static func padded(_ speech: [Range<Int>], sampleCount: Int) -> [Range<Int>] {
        speech.reduce(into: []) { ranges, range in
            let start = max(0, range.lowerBound - speechPadding)
            let end = min(sampleCount, range.upperBound + speechPadding)
            if let last = ranges.last, start <= last.upperBound {
                ranges[ranges.count - 1] = last.lowerBound..<end
            } else {
                ranges.append(start..<end)
            }
        }
    }

    /// The likeliest candidate. A language that is not one gives its probability to its likeliest close language that
    /// is (Ukrainian counts as Russian where only Russian is possible), else to "other".
    static func pick(
        probabilities: [Float], languages: [Language], candidates: [String]
    ) -> TinyAsrDetectedLanguage? {
        let listed = languages.map { language in candidates.first { names($0, language.code) } }
        let isCandidate = languages.indices.map {
            candidates.isEmpty ? languages[$0].code != other : listed[$0] != nil
        }
        guard isCandidate.contains(true) else { return nil }

        var shares = probabilities
        if !candidates.isEmpty {
            let otherIndex = languages.firstIndex { $0.code == other }
            for index in languages.indices where !isCandidate[index] && index != otherIndex {
                shares[index] = 0
                let close = languages.indices.filter {
                    isCandidate[$0] && languages[index].close.contains(languages[$0].code)
                }
                if let receiver = close.max(by: { probabilities[$0] < probabilities[$1] }) ?? otherIndex {
                    shares[receiver] += probabilities[index]
                }
            }
        }
        let total = shares.reduce(0, +)
        guard total > 0,
            let best = languages.indices.filter({ isCandidate[$0] }).max(by: { shares[$0] < shares[$1] })
        else { return nil }
        // The more exact of the two codes: "hi-Deva" listed for "hi", "ku-Sorani" heard for "ku".
        let code = languages[best].code
        let answer = listed[best].flatMap { $0.count >= code.count ? $0 : nil } ?? code
        return TinyAsrDetectedLanguage(code: answer, probability: shares[best] / total)
    }

    /// Whether a candidate means this language: the same code, a variant of it, or its base code.
    private static func names(_ candidate: String, _ code: String) -> Bool {
        let candidate = candidate.lowercased()
        let code = code.lowercased()
        let base = { (code: String) in String(code.prefix { $0 != "-" && $0 != "_" }) }
        return candidate == code || base(candidate) == code || candidate == base(code)
    }
}

/// Whisper's log-mel features, which the language model was trained on.
struct TinyAsrLanguageFeatures: Sendable {
    static let bins = 80
    static let hop = 160
    static let frames = 3000
    static let maxSamples = frames * hop
    private static let window = 400
    private static let spectrumBins = window / 2 + 1

    /// Windowed Fourier basis, `[window, 2 * spectrumBins]`: cosines, then sines. Accelerate has no transform of 400.
    private let basis: [Float]
    /// `[spectrumBins, bins]`
    private let filters: [Float]

    init() {
        var basis = [Float](repeating: 0, count: Self.window * 2 * Self.spectrumBins)
        for sample in 0..<Self.window {
            let hann = 0.5 - 0.5 * cos(2 * Double.pi * Double(sample) / Double(Self.window))
            for bin in 0..<Self.spectrumBins {
                let angle = 2 * Double.pi * Double(sample * bin % Self.window) / Double(Self.window)
                let row = sample * 2 * Self.spectrumBins
                basis[row + bin] = Float(hann * cos(angle))
                basis[row + Self.spectrumBins + bin] = Float(hann * sin(angle))
            }
        }
        self.basis = basis
        let filterbank = AudioMelSpectrogram.createMelFilterbank(
            nFFT: Self.window, nMels: Self.bins, sampleRate: TinyAsrConfig.sampleRate, fMin: 0,
            fMax: Float(TinyAsrConfig.sampleRate) / 2)
        filters = (0..<Self.spectrumBins).flatMap { bin in filterbank.map { $0[bin] } }
    }

    /// `[bins, frames]` for the first 30 s of `audio`, with silence after a shorter clip.
    func logMel(_ audio: [Float]) -> [Float] {
        let half = Self.window / 2
        var padded = [Float](repeating: 0, count: Self.maxSamples + Self.window)
        for (index, sample) in audio.prefix(Self.maxSamples).enumerated() { padded[half + index] = sample }
        // The audio is mirrored at both ends.
        for offset in 1...half {
            padded[half - offset] = padded[half + offset]
            padded[half + Self.maxSamples - 1 + offset] = padded[half + Self.maxSamples - 1 - offset]
        }

        var windows = [Float](repeating: 0, count: Self.frames * Self.window)
        for frame in 0..<Self.frames {
            windows.replaceSubrange(
                frame * Self.window..<(frame + 1) * Self.window,
                with: padded[frame * Self.hop..<frame * Self.hop + Self.window])
        }
        let spectrum = Self.multiply(windows, basis, rows: Self.frames, inner: Self.window)
        var power = [Float](repeating: 0, count: Self.frames * Self.spectrumBins)
        for frame in 0..<Self.frames {
            for bin in 0..<Self.spectrumBins {
                let real = spectrum[frame * 2 * Self.spectrumBins + bin]
                let imaginary = spectrum[frame * 2 * Self.spectrumBins + Self.spectrumBins + bin]
                power[frame * Self.spectrumBins + bin] = real * real + imaginary * imaginary
            }
        }
        let mel = Self.multiply(power, filters, rows: Self.frames, inner: Self.spectrumBins)
        let logs = vForce.log10(vDSP.threshold(mel, to: 1e-10, with: .clampToThreshold))
        let floor = vDSP.maximum(logs) - 8
        let scaled = vDSP.multiply(
            0.25, vDSP.add(4, vDSP.threshold(logs, to: floor, with: .clampToThreshold)))
        var result = [Float](repeating: 0, count: scaled.count)
        vDSP_mtrans(scaled, 1, &result, 1, vDSP_Length(Self.bins), vDSP_Length(Self.frames))
        return result
    }

    /// `[rows, inner]` times `[inner, columns]`
    private static func multiply(_ left: [Float], _ right: [Float], rows: Int, inner: Int) -> [Float] {
        let columns = right.count / inner
        var result = [Float](repeating: 0, count: rows * columns)
        vDSP_mmul(left, 1, right, 1, &result, 1, vDSP_Length(rows), vDSP_Length(columns), vDSP_Length(inner))
        return result
    }
}
