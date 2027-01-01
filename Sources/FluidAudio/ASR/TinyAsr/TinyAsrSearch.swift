@preconcurrency import CoreML
import Foundation

/// A token and the encoder output frame it was written on.
struct TinyAsrToken: Equatable, Sendable {
    let id: Int
    let frame: Int
    let logProbability: Float
}

/// Greedy and beam TDT search over the decoder and joint models.
struct TinyAsrSearch {
    private struct Hypothesis {
        /// The two newest token ids, -1 for none.
        var context: (Int32, Int32) = (-1, 0)
        var hidden = [Float](repeating: 0, count: TinyAsrConfig.decoderStateDim)
        var cell = [Float](repeating: 0, count: TinyAsrConfig.decoderStateDim)
        var output = [Float](repeating: 0, count: TinyAsrConfig.encoderDim)
        var logProbability: Float = 0
        var tokens: [TinyAsrToken] = []
        /// The newest token has not been through the decoder yet.
        var isPending = false

        mutating func append(_ token: TinyAsrToken) {
            tokens.append(token)
            context = (context.1, Int32(token.id))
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
    private let language: MLMultiArray

    init(decoder: MLModel, joint: MLModel, language: TinyAsrLanguage) throws {
        self.decoder = decoder
        self.joint = joint
        self.language = try MLMultiArray(shape: [1], dataType: .int32)
        self.language[0] = NSNumber(value: language.index)
    }

    /// Tokens for row-major `[frames, 512]` encoder output. `beamWidth` 1 is greedy.
    func search(encoded: [Float], beamWidth: Int) throws -> [TinyAsrToken] {
        let greedyTokens = try greedy(encoded: encoded)
        let width = min(beamWidth, TinyAsrConfig.maxBeamWidth)
        guard width > 1 else { return greedyTokens }
        let best = try beam(encoded: encoded, width: width)
        // The beam can rate writing nothing above every spelling of unclear speech. Keep greedy if it lost most text.
        return best.count * 2 < greedyTokens.count ? greedyTokens : best
    }

    // MARK: - Greedy

    private func greedy(encoded: [Float]) throws -> [TinyAsrToken] {
        let frames = encoded.count / TinyAsrConfig.encoderDim
        var hypotheses = [Hypothesis()]
        try advance(&hypotheses, all: true)
        var frame = 0
        var zeroDurationRun = 0
        while frame < frames {
            let scores = try jointScores(encoded: encoded, frame: frame, hypotheses: hypotheses)
            let token = Self.argmax(scores.tokens[0])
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

    // MARK: - Beam

    private func beam(encoded: [Float], width: Int) throws -> [TinyAsrToken] {
        let frames = encoded.count / TinyAsrConfig.encoderDim
        guard frames > 0 else { return [] }
        // Hypotheses waiting on each frame. The last bucket holds those that ran past the end.
        var buckets = [[Hypothesis]](repeating: [], count: frames + 1)
        var first = [Hypothesis()]
        try advance(&first, all: true)
        buckets[0] = first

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
        var top: [Int] = []
        for token in tokens.indices {
            guard top.count < width || tokens[token] > tokens[top[top.count - 1]] else { continue }
            let position = top.firstIndex { tokens[token] > tokens[$0] } ?? top.count
            top.insert(token, at: position)
            if top.count > width { top.removeLast() }
        }
        var pairs: [Candidate] = []
        for token in top {
            for duration in durations.indices where token != TinyAsrConfig.blankId || duration > 0 {
                pairs.append(
                    Candidate(
                        score: base + tokens[token] + durations[duration], token: token, duration: duration,
                        tokenLogProbability: tokens[token]))
            }
        }
        return Array(pairs.sorted { $0.score > $1.score }.prefix(width))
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

    /// Feeds the newest token of each pending hypothesis (or of all) to the decoder, as one batch.
    private func advance(_ hypotheses: inout [Hypothesis], all: Bool = false) throws {
        let rows = hypotheses.indices.filter { all || hypotheses[$0].isPending }
        guard !rows.isEmpty else { return }
        let batch = TinyAsrConfig.maxBeamWidth
        let tokens = try MLMultiArray(shape: [batch as NSNumber, 2], dataType: .int32)
        tokens.withUnsafeMutableBufferPointer(ofType: Int32.self) { buffer, _ in
            buffer.update(repeating: 0)
            for (row, index) in rows.enumerated() {
                buffer[row * 2] = hypotheses[index].context.0
                buffer[row * 2 + 1] = hypotheses[index].context.1
            }
        }
        let output = try decoder.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "tokens": tokens, "language": language,
                "h": Self.batched(rows.map { hypotheses[$0].hidden }),
                "c": Self.batched(rows.map { hypotheses[$0].cell }),
            ]))
        let projected = try Self.rows(of: "projected", in: output, count: rows.count)
        let hidden = try Self.rows(of: "h_out", in: output, count: rows.count)
        let cell = try Self.rows(of: "c_out", in: output, count: rows.count)
        for (row, index) in rows.enumerated() {
            hypotheses[index].output = projected[row]
            hypotheses[index].hidden = hidden[row]
            hypotheses[index].cell = cell[row]
            hypotheses[index].isPending = false
        }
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
            try Self.rows(of: "duration_logprobs", in: output, count: hypotheses.count)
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
