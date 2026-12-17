import Accelerate
import CoreML
import Foundation

/// The RNNT joint for Parakeet Unified, on the CPU with Accelerate instead of Core ML.
/// Used for batch transcription. Streaming decodes a few frames at a time and gains little or nothing.
///
/// The joint does three matrix multiplications:
///   A. project the encoder frame   - changes only when the frame changes
///   B. project the decoder output  - changes only when a token is emitted
///   C. score every token           - changes on every step
///
/// The Core ML joint is one sealed graph, so it repeats A and B on every step. Here A runs once for
/// all frames (`setFrames`), B once per token (`setDecoderOutput`), and only C runs on every step (`decide`).
/// The weights are read from the Core ML joint model, so no extra download is needed.
final class UnifiedCpuJoint {
    /// y = weight * x + bias. `weight` is stored row by row.
    private struct Dense {
        let weight: [Float]
        let bias: [Float]
        let rows: Int
        let cols: Int
    }

    private let encoderLayer: Dense  // A
    private let decoderLayer: Dense  // B
    private let outputLayer: Dense  // C
    private let hidden: Int

    private var projectedFrames: [Float] = []  // result of A, one row per frame
    private var projectedDecoder: [Float]  // result of B
    private var combined: [Float]
    private var scores: [Float]

    init(jointModelURL: URL, config: UnifiedConfig) throws {
        let file = try JointWeightFile(modelURL: jointModelURL)
        func layer(_ name: String) throws -> Dense {
            let weight = try file.tensor("joint_module_\(name)_weight_to_fp16")
            let bias = try file.tensor("joint_module_\(name)_bias_to_fp16")
            guard weight.shape.count == 2, bias.shape == [weight.shape[0]] else {
                throw ASRError.processingFailed("Unexpected shape for joint layer \(name)")
            }
            return Dense(weight: weight.values, bias: bias.values, rows: weight.shape[0], cols: weight.shape[1])
        }
        encoderLayer = try layer("enc")
        decoderLayer = try layer("pred")
        outputLayer = try layer("joint_net_2")
        hidden = outputLayer.cols
        // Blank is the last token id, so the vocabulary is one larger.
        guard encoderLayer.rows == hidden, decoderLayer.rows == hidden, decoderLayer.cols == config.decoderHidden,
            outputLayer.rows == config.blankIdx + 1
        else {
            throw ASRError.processingFailed("Joint layer sizes do not match each other or the config")
        }
        projectedDecoder = [Float](repeating: 0, count: hidden)
        combined = [Float](repeating: 0, count: hidden)
        scores = [Float](repeating: 0, count: outputLayer.rows)
    }

    /// A. Project the frames of `encoded` [1, D, T] in `range`, all in one matrix multiplication.
    func setFrames(_ encoded: MLMultiArray, range: Range<Int>) throws {
        guard encoded.dataType == .float32, encoded.shape.count == 3, encoded.shape[1].intValue == encoderLayer.cols
        else {
            throw ASRError.processingFailed("Unexpected encoder output for the CPU joint")
        }
        let source = encoded.dataPointer.assumingMemoryBound(to: Float.self)
        let cols = encoderLayer.cols
        // Core ML stores one frame per column, possibly with gaps. Copy them out, one frame per row.
        var frames = [Float](repeating: 0, count: range.count * cols)
        frames.withUnsafeMutableBufferPointer { rows in
            guard let first = rows.baseAddress else { return }
            for (row, t) in range.enumerated() {
                cblas_scopy(
                    Int32(cols), source + t * encoded.strides[2].intValue, Int32(encoded.strides[1].intValue),
                    first + row * cols, 1)
            }
        }
        projectedFrames = range.flatMap { _ in encoderLayer.bias }
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans, Int32(range.count), Int32(hidden), Int32(cols),
            1, frames, Int32(cols), encoderLayer.weight, Int32(cols),
            1, &projectedFrames, Int32(hidden))
    }

    /// B. Project the decoder output. Call once after each `runDecoder`.
    func setDecoderOutput(_ output: MLMultiArray) throws {
        guard output.dataType == .float32, output.shape.map(\.intValue) == [1, decoderLayer.cols, 1] else {
            throw ASRError.processingFailed("Unexpected decoder output for the CPU joint")
        }
        let input = output.dataPointer.assumingMemoryBound(to: Float.self)
        Self.apply(decoderLayer, to: input, stride: output.strides[1].intValue, into: &projectedDecoder)
    }

    /// C. The best token for `frame`, counted from the start of the range given to `setFrames`.
    /// The probability is worked out only when the token isn't `blank`.
    func decide(frame: Int, blank: Int) -> (token: Int32, prob: Float) {
        let row = frame * hidden
        vDSP.add(projectedFrames[row..<row + hidden], projectedDecoder, result: &combined)
        Self.relu(&combined)
        Self.apply(outputLayer, to: combined, into: &scores)
        let token = Int(vDSP.indexOfMaximum(scores).0)
        return (Int32(token), token == blank ? 0 : probability(of: token))
    }

    /// Softmax probability of `token` under the current `scores`.
    private func probability(of token: Int) -> Float {
        1 / vDSP.sum(vForce.exp(vDSP.add(-scores[token], scores)))
    }

    private static func relu(_ values: inout [Float]) {
        for i in values.indices { values[i] = max(values[i], 0) }
    }

    private static func apply(
        _ layer: Dense, to input: UnsafePointer<Float>, stride: Int = 1, into output: inout [Float]
    ) {
        cblas_scopy(Int32(layer.rows), layer.bias, 1, &output, 1)
        cblas_sgemv(
            CblasRowMajor, CblasNoTrans, Int32(layer.rows), Int32(layer.cols),
            1, layer.weight, Int32(layer.cols), input, Int32(stride), 1, &output, 1)
    }
}

/// Reads named 16-bit weights out of a compiled Core ML model: `model.mil` says where each one is,
/// `weights/weight.bin` holds the numbers.
private struct JointWeightFile {
    private let graph: String
    private let data: Data

    init(modelURL: URL) throws {
        graph = try String(contentsOf: modelURL.appendingPathComponent("model.mil"), encoding: .utf8)
        data = try Data(contentsOf: modelURL.appendingPathComponent("weights/weight.bin"))
    }

    func tensor(_ name: String) throws -> (shape: [Int], values: [Float]) {
        let pattern =
            "tensor<fp16, \\[([0-9, ]+)\\]> \(name) = const.*?\"@model_path/weights/weight\\.bin\"\\), "
            + "offset = tensor<uint64, \\[\\]>\\((\\d+)\\)"
        let regex = try NSRegularExpression(pattern: pattern)
        guard let match = regex.firstMatch(in: graph, range: NSRange(graph.startIndex..., in: graph)),
            let shapeRange = Range(match.range(at: 1), in: graph),
            let offsetRange = Range(match.range(at: 2), in: graph),
            let header = Int(graph[offsetRange]), header <= data.count - 24
        else { throw ASRError.processingFailed("Joint weight \(name) not found") }
        let shape = graph[shapeRange].split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        let count = shape.reduce(1, &*)

        // Each weight has a small header: a marker, then its size in bytes, then where it starts.
        return try data.withUnsafeBytes { bytes in
            let marker = bytes.loadUnaligned(fromByteOffset: header, as: UInt32.self)
            // `Int(exactly:)` because a number too big for `Int` would crash instead of throwing.
            guard marker == 0xDEAD_BEEF,
                let size = Int(exactly: bytes.loadUnaligned(fromByteOffset: header + 8, as: UInt64.self)),
                let start = Int(exactly: bytes.loadUnaligned(fromByteOffset: header + 16, as: UInt64.self)),
                size <= bytes.count, start <= bytes.count - size, count == size / 2
            else {
                throw ASRError.processingFailed("Joint weight \(name) has an unexpected layout")
            }
            let half = bytes[start..<start + size].bindMemory(to: UInt16.self)
            var values = [Float](repeating: 0, count: count)
            values.withUnsafeMutableBufferPointer { out in
                guard let src = half.baseAddress, let dst = out.baseAddress else { return }
                Float16Conversion.toFloat32(src: src, dst: dst, count: count)
            }
            return (shape, values)
        }
    }
}
