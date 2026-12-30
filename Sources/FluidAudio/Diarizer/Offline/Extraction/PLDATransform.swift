#if Diarizer
import Accelerate
import CoreML
import Foundation
import OSLog

@available(macOS 14.0, iOS 17.0, *)
public struct PLDATransform {
    /// Coalesces one-time CoreML warmup across concurrent callers without `@unchecked Sendable`.
    /// Shared by reference across copies of a single `PLDATransform` instance (matching `pldaRhoModel`).
    actor WarmupGate {
        private enum State {
            case idle
            case inFlight
            case completed
        }

        private var state: State = .idle
        private var waiters: [CheckedContinuation<Void, Never>] = []

        func acquire() async -> Bool {
            while true {
                switch state {
                case .completed:
                    return false
                case .idle:
                    if Task.isCancelled { return false }
                    state = .inFlight
                    return true
                case .inFlight:
                    await withCheckedContinuation { continuation in
                        waiters.append(continuation)
                    }
                }
            }
        }

        func finish(completed: Bool) {
            state = completed ? .completed : .idle
            let continuations = waiters
            waiters.removeAll(keepingCapacity: false)
            for continuation in continuations {
                continuation.resume()
            }
        }
    }

    private let pldaRhoModel: MLModel
    private let psi: [Double]
    private let memoryOptimizer = ANEMemoryOptimizer()
    private let logger = AppLogger(category: "OfflinePLDA")
    private let warmupGate = WarmupGate()

    private let embeddingDimension = 256
    private let rhoDimension = 128
    private let maxBatchSize = 32

    private let warmUp: Bool

    public init(pldaRhoModel: MLModel, psi: [Double]) {
        self.init(pldaRhoModel: pldaRhoModel, psi: psi, warmUp: true)
    }

    /// - Parameter warmUp: Run a zero-input prediction before each transform.
    init(pldaRhoModel: MLModel, psi: [Double], warmUp: Bool) {
        self.pldaRhoModel = pldaRhoModel
        self.psi = psi
        self.warmUp = warmUp
    }

    public var phiParameters: [Double] { psi }

    /// Transform a sequence of 256-dimensional embeddings into 128-dimensional
    /// PLDA-space rho features using the Core ML model exported from Pyannote.
    public func transform(_ embeddings: [[Float]]) async throws -> [[Double]] {
        guard !embeddings.isEmpty else { return [] }

        for embedding in embeddings {
            guard embedding.count == embeddingDimension else {
                throw OfflineDiarizationError.invalidConfiguration(
                    "Expected \(embeddingDimension)-dim embeddings, got \(embedding.count)"
                )
            }
        }

        var results: [[Double]] = []
        results.reserveCapacity(embeddings.count)

        try Task.checkCancellation()
        if warmUp, await warmupGate.acquire() {
            do {
                try await performWarmup()
                await warmupGate.finish(completed: true)
            } catch is CancellationError {
                await warmupGate.finish(completed: false)
                throw CancellationError()
            } catch {
                logger.debug("PLDA warmup skipped due to error: \(error.localizedDescription)")
                await warmupGate.finish(completed: true)
            }
        }
        try Task.checkCancellation()

        var startIndex = 0
        while startIndex < embeddings.count {
            try Task.checkCancellation()
            let endIndex = min(startIndex + maxBatchSize, embeddings.count)
            let batch = embeddings[startIndex..<endIndex]
            let batchResults = try await transformBatch(batch)
            results.append(contentsOf: batchResults)
            startIndex = endIndex
        }

        return results
    }

    /// Convenience wrapper for single-embedding transform.
    public func transform(_ embedding: [Float]) async throws -> [Double] {
        guard embedding.count == embeddingDimension else {
            throw OfflineDiarizationError.invalidConfiguration(
                "Expected \(embeddingDimension)-dim embedding, got \(embedding.count)"
            )
        }
        let transformed = try await transform([embedding])
        return transformed.first ?? []
    }

    /// Cosine similarity score between two rho vectors.
    public func score(_ lhs: [Double], _ rhs: [Double]) -> Double {
        guard lhs.count == rhoDimension, rhs.count == rhoDimension else {
            return 0
        }

        var dot: Double = 0
        var normLhs: Double = 0
        var normRhs: Double = 0

        lhs.withUnsafeBufferPointer { lhsPointer in
            rhs.withUnsafeBufferPointer { rhsPointer in
                vDSP_dotprD(
                    lhsPointer.baseAddress!,
                    1,
                    rhsPointer.baseAddress!,
                    1,
                    &dot,
                    vDSP_Length(rhoDimension)
                )
                vDSP_dotprD(
                    lhsPointer.baseAddress!,
                    1,
                    lhsPointer.baseAddress!,
                    1,
                    &normLhs,
                    vDSP_Length(rhoDimension)
                )
                vDSP_dotprD(
                    rhsPointer.baseAddress!,
                    1,
                    rhsPointer.baseAddress!,
                    1,
                    &normRhs,
                    vDSP_Length(rhoDimension)
                )
            }
        }

        let magnitude = sqrt(normLhs) * sqrt(normRhs)
        if magnitude <= 0 {
            return 0
        }

        return dot / magnitude
    }

    private func transformBatch(_ embeddings: ArraySlice<[Float]>) async throws -> [[Double]] {
        guard !embeddings.isEmpty else { return [] }
        guard embeddings.count <= maxBatchSize else {
            throw OfflineDiarizationError.invalidBatchSize(
                "PldaRho batch size must be <= \(maxBatchSize), got \(embeddings.count)"
            )
        }

        let shape: [NSNumber] = [NSNumber(value: embeddings.count), NSNumber(value: embeddingDimension)]
        let inputArray = try memoryOptimizer.createAlignedArray(shape: shape, dataType: .float32)
        let pointer = inputArray.dataPointer.assumingMemoryBound(to: Float.self)

        for (batchIndex, embedding) in embeddings.enumerated() {
            let base = batchIndex * embeddingDimension
            embedding.withUnsafeBufferPointer { buffer in
                vDSP_mmov(
                    buffer.baseAddress!,
                    pointer.advanced(by: base),
                    vDSP_Length(embeddingDimension),
                    1,
                    vDSP_Length(embeddingDimension),
                    1
                )
            }
        }

        let provider = ZeroCopyDiarizerFeatureProvider(
            features: ["embeddings": MLFeatureValue(multiArray: inputArray)]
        )
        let options = MLPredictionOptions()
        inputArray.prefetchToNeuralEngine()

        let output = try await pldaRhoModel.prediction(from: provider, options: options)

        guard let rhoArray = output.featureValue(for: "rho")?.multiArrayValue else {
            throw OfflineDiarizationError.processingFailed("PldaRho model did not produce rho output")
        }

        let rhoPointer = rhoArray.dataPointer.assumingMemoryBound(to: Float.self)
        var results: [[Double]] = []
        results.reserveCapacity(embeddings.count)

        let totalRhoCount = embeddings.count * rhoDimension
        var rhoScratch = [Double](repeating: 0, count: totalRhoCount)

        let floatPointer = UnsafePointer<Float>(rhoPointer)
        let sourceBuffer = UnsafeBufferPointer(start: floatPointer, count: totalRhoCount)
        rhoScratch.withUnsafeMutableBufferPointer { dest in
            guard let destBase = dest.baseAddress else { return }
            var destinationBuffer = UnsafeMutableBufferPointer(start: destBase, count: totalRhoCount)
            vDSP.convertElements(of: sourceBuffer, to: &destinationBuffer)
        }

        for batchIndex in 0..<embeddings.count {
            let start = batchIndex * rhoDimension
            let end = start + rhoDimension
            let rhoSlice = Array(rhoScratch[start..<end])
            results.append(rhoSlice)
        }

        return results
    }

    private func performWarmup() async throws {
        let warmupShape: [NSNumber] = [1, NSNumber(value: embeddingDimension)]
        let warmupKey = "offline_plda_warmup_embedding_\(embeddingDimension)"
        let warmupArray = try memoryOptimizer.getPooledBuffer(
            key: warmupKey,
            shape: warmupShape,
            dataType: .float32
        )
        let pointer = warmupArray.dataPointer.assumingMemoryBound(to: Float.self)
        vDSP_vclr(pointer, 1, vDSP_Length(warmupArray.count))

        let provider = ZeroCopyDiarizerFeatureProvider(
            features: ["embeddings": MLFeatureValue(multiArray: warmupArray)]
        )
        let options = MLPredictionOptions()
        warmupArray.prefetchToNeuralEngine()
        _ = try await pldaRhoModel.prediction(from: provider, options: options)
    }
}
#endif
