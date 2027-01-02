@preconcurrency import CoreML
import Foundation

/// A token and the encoder output frame it was written on.
struct TinyAsrToken: Equatable, Sendable {
    let id: Int
    let frame: Int
    let logProbability: Float
}

/// Greedy and beam transducer search over the decoder and joint models, with token durations (TDT) or without (RNN-T).
struct TinyAsrSearch {
    private struct Hypothesis {
        /// The newest token ids, -1 for none.
        var context: [Int32]
        var hidden: [Float]
        var cell: [Float]
        var output = [Float](repeating: 0, count: TinyAsrConfig.encoderDim)
        var logProbability: Float = 0
        var tokens: [TinyAsrToken] = []
        /// The newest token has not been through the decoder yet.
        var isPending = false

        init(settings: TinyAsrPackSettings) {
            context = [Int32](repeating: -1, count: settings.contextSize - 1) + [0]
            hidden = [Float](repeating: 0, count: settings.stateSize)
            cell = hidden
        }

        mutating func append(_ token: TinyAsrToken) {
            tokens.append(token)
            context.removeFirst()
            context.append(Int32(token.id))
            isPending = true
        }

        func hasSameText(as other: Hypothesis) -> Bool {
            tokens.count == other.tokens.count && zip(tokens, other.tokens).allSatisfy { $0.id == $1.id }
        }
    }

    private struct Candidate {
        let score: Float
        let token: Int
        let duration: Int
        let tokenLogProbability: Float
    }

    private let decoder: MLModel
    private let joint: MLModel
    /// Best tokens a vocabulary boost may choose from.
    private static let biasCandidates = 64
    private let settings: TinyAsrPackSettings
    private let language: MLMultiArray

    init(models: TinyAsrModels, language: TinyAsrLanguage) throws {
        decoder = models.decoder
        joint = models.joint
        settings = models.settings
        self.language = try MLMultiArray(shape: [1], dataType: .int32)
        self.language[0] = NSNumber(value: try settings.index(of: language))
    }

    /// Tokens for row-major `[frames, 512]` encoder output. `beamWidth` 1 is greedy, and so is any search with a `bias`.
    func search(
        encoded: [Float], beamWidth: Int, bias: NemotronVocabularyBias? = nil
    ) throws -> [TinyAsrToken] {
        bias?.resetMatchState()
        let greedyTokens =
            try settings.hasDurations
            ? greedy(encoded: encoded, bias: bias) : greedyWithoutDurations(encoded: encoded, bias: bias)
        let width = min(beamWidth, TinyAsrConfig.maxBeamWidth)
        guard width > 1, bias == nil else { return greedyTokens }
        let best =
            try settings.hasDurations
            ? beam(encoded: encoded, width: width) : beamWithoutDurations(encoded: encoded, width: width)
        // The beam can rate writing nothing above every spelling of unclear speech. Keep greedy if it lost most text.
        return best.count * 2 < greedyTokens.count ? greedyTokens : best
    }

    // MARK: - Greedy

    /// The best token, or a vocabulary term's token that overtakes it with its boost.
    private static func best(of scores: [Float], bias: NemotronVocabularyBias?) -> Int {
        let token = argmax(scores)
        guard let bias else { return token }
        let candidates = top(biasCandidates, of: scores)
        let boosted = bias.pick(
            label: token, topKIds: candidates, topKLogits: candidates.map { scores[$0] },
            blankId: TinyAsrConfig.blankId)?.token
        let best = boosted ?? token
        if best != TinyAsrConfig.blankId { bias.observe(best) }
        return best
    }

    private func greedy(encoded: [Float], bias: NemotronVocabularyBias?) throws -> [TinyAsrToken] {
        let frames = encoded.count / TinyAsrConfig.encoderDim
        var hypotheses = try start()
        var frame = 0
        var zeroDurationRun = 0
        while frame < frames {
            let scores = try jointScores(encoded: encoded, frame: frame, hypotheses: hypotheses)
            let token = Self.best(of: scores.tokens[0], bias: bias)
            guard token != TinyAsrConfig.blankId else {
                // A blank always moves on by at least one frame.
                frame += 1 + Self.argmax(Array(scores.durations[0].dropFirst()))
                zeroDurationRun = 0
                continue
            }
            hypotheses[0].append(
                TinyAsrToken(id: token, frame: frame, logProbability: scores.tokens[0][token]))
            try advance(&hypotheses)
            let duration = Self.argmax(scores.durations[0])
            zeroDurationRun = duration == 0 ? zeroDurationRun + 1 : 0
            let isStuck = zeroDurationRun >= TinyAsrConfig.maxSymbolsPerFrame
            frame += isStuck ? 1 : duration
            if isStuck { zeroDurationRun = 0 }
        }
        return hypotheses[0].tokens
    }

    /// Every frame writes tokens until it writes a blank.
    private func greedyWithoutDurations(
        encoded: [Float], bias: NemotronVocabularyBias?
    ) throws -> [TinyAsrToken] {
        var hypotheses = try start()
        for frame in 0..<encoded.count / TinyAsrConfig.encoderDim {
            for _ in 0..<TinyAsrConfig.maxSymbolsPerFrameWithoutDurations {
                let scores = try jointScores(encoded: encoded, frame: frame, hypotheses: hypotheses).tokens[0]
                let token = Self.best(of: scores, bias: bias)
                guard token != TinyAsrConfig.blankId else { break }
                hypotheses[0].append(TinyAsrToken(id: token, frame: frame, logProbability: scores[token]))
                try advance(&hypotheses)
            }
        }
        return hypotheses[0].tokens
    }

    // MARK: - Beam

    /// Every frame writes at most one token.
    private func beamWithoutDurations(encoded: [Float], width: Int) throws -> [TinyAsrToken] {
        var current = try start()
        for frame in 0..<encoded.count / TinyAsrConfig.encoderDim {
            let scores = try jointScores(encoded: encoded, frame: frame, hypotheses: current).tokens
            let candidates = current.indices.flatMap { row in
                Self.top(width, of: scores[row]).map {
                    (row: row, token: $0, score: current[row].logProbability + scores[row][$0])
                }
            }
            var next: [Hypothesis] = []
            for candidate in candidates.sorted(by: { $0.score > $1.score }).prefix(width) {
                var hypothesis = current[candidate.row]
                hypothesis.logProbability = candidate.score
                if candidate.token != TinyAsrConfig.blankId {
                    hypothesis.append(
                        TinyAsrToken(
                            id: candidate.token, frame: frame,
                            logProbability: scores[candidate.row][candidate.token]))
                }
                Self.merge(hypothesis, into: &next)
            }
            try advance(&next)
            current = next
        }
        return current.max { $0.logProbability < $1.logProbability }?.tokens ?? []
    }

    private func beam(encoded: [Float], width: Int) throws -> [TinyAsrToken] {
        let frames = encoded.count / TinyAsrConfig.encoderDim
        guard frames > 0 else { return [] }
        // Hypotheses waiting on each frame. The last bucket holds those that ran past the end.
        var buckets = [[Hypothesis]](repeating: [], count: frames + 1)
        buckets[0] = try start()

        for frame in 0..<frames {
            var current = buckets[frame]
            buckets[frame] = []
            for _ in 0...TinyAsrConfig.maxSymbolsPerFrame {
                guard !current.isEmpty else { break }
                current = Array(current.sorted { $0.logProbability > $1.logProbability }.prefix(width))
                try advance(&current)
                let scores = try jointScores(encoded: encoded, frame: frame, hypotheses: current)
                var staying: [Hypothesis] = []
                for (row, hypothesis) in current.enumerated() {
                    let candidates = Self.candidates(
                        tokens: scores.tokens[row], durations: scores.durations[row],
                        base: hypothesis.logProbability, width: width)
                    for candidate in candidates {
                        var next = hypothesis
                        next.logProbability = candidate.score
                        if candidate.token != TinyAsrConfig.blankId {
                            next.append(
                                TinyAsrToken(
                                    id: candidate.token, frame: frame, logProbability: candidate.tokenLogProbability))
                        }
                        if candidate.duration == 0 {
                            Self.merge(next, into: &staying)
                        } else {
                            Self.merge(next, into: &buckets[min(frame + candidate.duration, frames)])
                        }
                    }
                }
                current = staying
            }
            // Still on this frame after the limit: forced on by one.
            for start in stride(from: 0, to: current.count, by: TinyAsrConfig.maxBeamWidth) {
                var group = Array(current[start..<min(start + TinyAsrConfig.maxBeamWidth, current.count)])
                try advance(&group)
                for hypothesis in group { Self.merge(hypothesis, into: &buckets[frame + 1]) }
            }
        }
        return buckets[frames].max { $0.logProbability < $1.logProbability }?.tokens ?? []
    }

    /// The best `width` (token, duration) pairs from the best `width` tokens.
    private static func candidates(
        tokens: [Float], durations: [Float], base: Float, width: Int
    ) -> [Candidate] {
        var pairs: [Candidate] = []
        for token in top(width, of: tokens) {
            for duration in durations.indices where token != TinyAsrConfig.blankId || duration > 0 {
                pairs.append(
                    Candidate(
                        score: base + tokens[token] + durations[duration], token: token, duration: duration,
                        tokenLogProbability: tokens[token]))
            }
        }
        return Array(pairs.sorted { $0.score > $1.score }.prefix(width))
    }

    /// Indices of the `count` largest values, largest first.
    private static func top(_ count: Int, of values: [Float]) -> [Int] {
        var top: [Int] = []
        for index in values.indices {
            guard top.count < count || values[index] > values[top[top.count - 1]] else { continue }
            top.insert(index, at: top.firstIndex { values[index] > values[$0] } ?? top.count)
            if top.count > count { top.removeLast() }
        }
        return top
    }

    /// Adds a hypothesis, summing probabilities when its text is already there.
    private static func merge(_ hypothesis: Hypothesis, into list: inout [Hypothesis]) {
        guard let index = list.firstIndex(where: { $0.hasSameText(as: hypothesis) }) else {
            list.append(hypothesis)
            return
        }
        let high = max(list[index].logProbability, hypothesis.logProbability)
        let low = min(list[index].logProbability, hypothesis.logProbability)
        list[index].logProbability = high + log1p(exp(low - high))
    }

    private static func argmax(_ values: [Float]) -> Int {
        var best = 0
        for index in values.indices where values[index] > values[best] { best = index }
        return best
    }

    // MARK: - Models

    /// The empty text, ready for the first frame.
    private func start() throws -> [Hypothesis] {
        var hypotheses = [Hypothesis(settings: settings)]
        try advance(&hypotheses, all: true)
        return hypotheses
    }

    /// The decoder's output after `tokens`, before the joint's projection: what the end-of-turn model reads.
    func decoderOutput(after tokens: [TinyAsrToken]) throws -> [Float] {
        var hypotheses = [Hypothesis(settings: settings)]
        var output = try advance(&hypotheses, all: true)
        for token in tokens {
            hypotheses[0].append(token)
            output = try advance(&hypotheses)
        }
        guard let output else { throw ASRError.processingFailed("TinyASR decoder produced no output") }
        return try Self.rows(of: "hidden", in: output, count: 1)[0]
    }

    /// Feeds the newest token of each pending hypothesis (or of all) to the decoder, as one batch.
    @discardableResult
    private func advance(_ hypotheses: inout [Hypothesis], all: Bool = false) throws -> MLFeatureProvider? {
        let rows = hypotheses.indices.filter { all || hypotheses[$0].isPending }
        guard !rows.isEmpty else { return nil }
        let batch = TinyAsrConfig.maxBeamWidth
        let width = settings.contextSize
        let tokens = try MLMultiArray(shape: [batch as NSNumber, width as NSNumber], dataType: .int32)
        tokens.withUnsafeMutableBufferPointer(ofType: Int32.self) { buffer, _ in
            buffer.update(repeating: 0)
            for (row, index) in rows.enumerated() {
                for (column, token) in hypotheses[index].context.enumerated() {
                    buffer[row * width + column] = token
                }
            }
        }
        var inputs: [String: Any] = ["tokens": tokens, "language": language]
        if settings.stateSize > 0 {
            inputs["h"] = try Self.batched(rows.map { hypotheses[$0].hidden })
            inputs["c"] = try Self.batched(rows.map { hypotheses[$0].cell })
        }
        let output = try decoder.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
        let projected = try Self.rows(of: "projected", in: output, count: rows.count)
        for (row, index) in rows.enumerated() {
            hypotheses[index].output = projected[row]
            hypotheses[index].isPending = false
        }
        guard settings.stateSize > 0 else { return output }
        let hidden = try Self.rows(of: "h_out", in: output, count: rows.count)
        let cell = try Self.rows(of: "c_out", in: output, count: rows.count)
        for (row, index) in rows.enumerated() {
            hypotheses[index].hidden = hidden[row]
            hypotheses[index].cell = cell[row]
        }
        return output
    }

    /// Log-probabilities of every token and duration, one row per hypothesis.
    private func jointScores(
        encoded: [Float], frame: Int, hypotheses: [Hypothesis]
    ) throws -> (tokens: [[Float]], durations: [[Float]]) {
        let dim = TinyAsrConfig.encoderDim
        let encoder = try MLMultiArray(shape: [1, dim as NSNumber], dataType: .float32)
        encoder.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
            for index in 0..<dim { buffer[index] = encoded[frame * dim + index] }
        }
        let output = try joint.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "encoder": encoder, "language": language, "decoder": Self.batched(hypotheses.map(\.output)),
            ]))
        return (
            try Self.rows(of: "token_logprobs", in: output, count: hypotheses.count),
            try settings.hasDurations
                ? Self.rows(of: "duration_logprobs", in: output, count: hypotheses.count) : []
        )
    }

    /// Rows stacked into the models' fixed batch, unused rows zero.
    private static func batched(_ rows: [[Float]]) throws -> MLMultiArray {
        let dim = rows[0].count
        let array = try MLMultiArray(
            shape: [TinyAsrConfig.maxBeamWidth as NSNumber, dim as NSNumber], dataType: .float32)
        array.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
            buffer.update(repeating: 0)
            for (row, values) in rows.enumerated() {
                for index in 0..<dim { buffer[row * dim + index] = values[index] }
            }
        }
        return array
    }

    private static func rows(
        of name: String, in output: MLFeatureProvider, count: Int
    ) throws -> [[Float]] {
        guard let array = output.featureValue(for: name)?.multiArrayValue, array.dataType == .float32,
            array.shape.count == 2, array.strides[1].intValue == 1
        else { throw ASRError.processingFailed("TinyASR model produced no usable `\(name)`") }
        let width = array.shape[1].intValue
        let stride = array.strides[0].intValue
        return array.withUnsafeBufferPointer(ofType: Float.self) { buffer in
            (0..<count).map { Array(buffer[$0 * stride..<$0 * stride + width]) }
        }
    }
}
