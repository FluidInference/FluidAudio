import CoreML
import Foundation

/// Streaming RNNT decoding strategy. Beam search retains four alternative token
/// sequences across encoder windows. It can delay a partial by up to 25 encoder
/// frames while alternatives disagree, and performs more Core ML predictions.
public enum UnifiedStreamingDecoding: Sendable {
    /// Emits each token as soon as the decoder picks it. The default.
    case greedy
    /// Keeps four token histories and emits a token once they agree on it, or 25 encoder
    /// frames (2 s) after it.
    case beamSearch
}

final class UnifiedRnntBeamSearch {
    typealias Emission = UnifiedRnntDecoder.Emission

    struct Prediction {
        let output: MLMultiArray
        let h: MLMultiArray
        let c: MLMultiArray
    }

    struct Path {
        var tokens: [Int] = []
        var alignment: [Emission] = []
        var score = 0.0
        var alignmentScore = 0.0
        // A nonblank extension needs its own predictor state only if it survives pruning.
        var prediction: Prediction
        var pendingToken: Int?
    }

    private let decoder: MLModel
    private let joint: MLModel
    private let config: UnifiedConfig
    private let length: MLMultiArray
    private let target: MLMultiArray
    private let width = 4
    private let maximumLag = 25
    private var paths: [Path] = []

    init(decoder: MLModel, joint: MLModel, config: UnifiedConfig) throws {
        self.decoder = decoder
        self.joint = joint
        self.config = config
        guard
            ["top_k_ids", "top_k_logits", "token_prob"].allSatisfy({
                joint.modelDescription.outputDescriptionsByName[$0] != nil
            })
        else {
            throw ASRError.processingFailed("RNNT beam search requires ranked joint outputs")
        }
        length = try MLMultiArray(shape: [1], dataType: .int32)
        length[0] = 1
        target = try MLMultiArray(shape: [1, 1], dataType: .int32)
    }

    func reset() { paths.removeAll() }

    private func predict(_ token: Int, h: MLMultiArray, c: MLMultiArray) throws -> Prediction {
        target[0] = NSNumber(value: token)
        // Each retained hypothesis owns these outputs. Do not share mutable output backings.
        let result = try decoder.prediction(
            from: UnifiedDecoderFeatureProvider(
                targets: target, targetLength: length, hIn: h, cIn: c))
        guard let out = result.featureValue(for: "decoder")?.multiArrayValue,
            let h = result.featureValue(for: "h_out")?.multiArrayValue,
            let c = result.featureValue(for: "c_out")?.multiArrayValue
        else { throw ASRError.processingFailed("Incomplete RNNT predictor output") }
        return Prediction(output: out, h: h, c: c)
    }

    private func ranked(_ paths: [[Int]: Path]) -> [Path] {
        paths.values.sorted {
            $0.score == $1.score ? $0.tokens.lexicographicallyPrecedes($1.tokens) : $0.score > $1.score
        }.prefix(width).map { $0 }
    }

    // Sum the probabilities of alignments with identical labels. Report timings
    // from the most probable individual alignment, not the most recently visited one.
    private func merge(_ path: Path, into paths: inout [[Int]: Path]) {
        guard let prior = paths[path.tokens] else {
            paths[path.tokens] = path
            return
        }
        var best = prior.alignmentScore >= path.alignmentScore ? prior : path
        best.score = max(prior.score, path.score) + log1p(exp(-abs(prior.score - path.score)))
        paths[path.tokens] = best
    }

    private func advance(_ paths: [Path], acoustic: MLMultiArray, frame: Int) throws -> [Path] {
        var active = paths
        var advanced: [[Int]: Path] = [:]
        for depth in 0...config.maxSymbolsPerFrame {
            var extensions: [[Int]: Path] = [:]
            for var path in active {
                if let token = path.pendingToken {
                    path.prediction = try predict(token, h: path.prediction.h, c: path.prediction.c)
                    path.pendingToken = nil
                }
                let result = try joint.prediction(
                    from: UnifiedJointDecisionFeatureProvider(
                        encoderStep: acoustic, decoderStep: path.prediction.output))
                guard let ids = result.featureValue(for: "top_k_ids")?.multiArrayValue,
                    let logits = result.featureValue(for: "top_k_logits")?.multiArrayValue,
                    let probability = result.featureValue(for: "token_prob")?.multiArrayValue,
                    ids.count > 0, ids.count == logits.count, probability[0].doubleValue > 0
                else { throw ASRError.processingFailed("Invalid ranked RNNT joint output") }

                // Top-K logits omit the vocabulary tail. The winner's exported
                // softmax probability supplies the full-vocabulary normalizer.
                let offset = log(probability[0].doubleValue) - logits[0].doubleValue
                var nonblanks = 0
                var sawBlank = false
                for i in 0..<ids.count {
                    let token = ids[i].intValue
                    let blank = token == config.blankIdx
                    guard blank || (nonblanks < width && depth < config.maxSymbolsPerFrame) else { continue }
                    let logProb = min(0, logits[i].doubleValue + offset)
                    var branch = path
                    branch.score += logProb
                    branch.alignmentScore += logProb
                    if blank {
                        merge(branch, into: &advanced)
                        sawBlank = true
                    } else {
                        branch.tokens.append(token)
                        branch.alignment.append(Emission(token: token, frame: frame, prob: Float(exp(logProb))))
                        branch.pendingToken = token
                        merge(branch, into: &extensions)
                        nonblanks += 1
                    }
                    if sawBlank && (nonblanks == width || depth == config.maxSymbolsPerFrame) { break }
                }
                // At the last depth a path can only move on through blank. If blank is not in
                // its top K, the smallest top-K logit bounds blank's from above. Use that bound,
                // so every frame ends with a path, as greedy decoding always moves on.
                if !sawBlank, depth == config.maxSymbolsPerFrame {
                    let smallest = (0..<logits.count).map { logits[$0].doubleValue }.min() ?? logits[0].doubleValue
                    let bound = min(0, smallest + offset)
                    var branch = path
                    branch.score += bound
                    branch.alignmentScore += bound
                    merge(branch, into: &advanced)
                }
            }
            active = ranked(extensions)
            guard let best = active.first else { break }
            // Negligible further alignments need no predictor call. Keep a margin
            // below the fourth completed path for subsequent log-sum merging.
            let completed = ranked(advanced)
            if completed.count == width, best.score < completed[width - 1].score - 3 { break }
        }
        let result = ranked(advanced)
        guard !result.isEmpty else { throw ASRError.processingFailed("No RNNT beam reached the next frame") }
        return result
    }

    func decode(frames: Range<Int>, base: Int, acoustic: (Int) throws -> MLMultiArray) throws -> [Emission] {
        guard !frames.isEmpty else { return [] }
        var next = paths
        if next.isEmpty {
            let zero = try UnifiedRnntDecoder.zeroState(config: config)
            next = [Path(prediction: try predict(config.blankIdx, h: zero, c: zero))]
        }
        var emitted: [Emission] = []
        for t in frames {
            next = try advance(next, acoustic: acoustic(t), frame: base + t)
            emitted += Self.commit(&next, through: base + t - maximumLag)
        }
        paths = next
        return emitted
    }

    /// Commit the common prefix immediately. When hypotheses disagree beyond
    /// the traceback horizon, commit the winner's old tokens and prune dissenters.
    ///
    /// A rival that shares the committed tokens stays while its next token is inside the
    /// horizon, even when that token comes before the winner's timing of the last committed
    /// one: its earlier frames move up to that timing, so emitted frames never go backwards.
    static func commit(_ paths: inout [Path], through frame: Int) -> [Emission] {
        guard let best = paths.first else { return [] }
        let common = paths.dropFirst().reduce(best.tokens.count) { length, path in
            var i = 0
            while i < min(length, path.tokens.count), best.tokens[i] == path.tokens[i] { i += 1 }
            return i
        }
        let count = max(common, best.alignment.prefix(while: { $0.frame <= frame }).count)
        if count == 0 {
            // The winning history may itself be blank through the horizon.
            paths.removeAll { $0.alignment.first.map { $0.frame <= frame } ?? false }
            return []
        }
        let ids = best.tokens.prefix(count)
        let emitted = Array(best.alignment.prefix(count))
        let lastFrame = best.alignment[count - 1].frame
        paths = paths.compactMap { path in
            guard path.tokens.starts(with: ids),
                path.alignment.count == count || path.alignment[count].frame > frame
            else { return nil }
            var remaining = path
            remaining.tokens.removeFirst(count)
            remaining.alignment = remaining.alignment.dropFirst(count).map {
                $0.frame >= lastFrame ? $0 : Emission(token: $0.token, frame: lastFrame, prob: $0.prob)
            }
            return remaining
        }
        return emitted
    }

    func finish() -> [Emission] {
        guard var best = paths.first else { return [] }
        let tail = best.alignment
        best.tokens.removeAll()
        best.alignment.removeAll()
        paths = [best]
        return tail
    }
}
