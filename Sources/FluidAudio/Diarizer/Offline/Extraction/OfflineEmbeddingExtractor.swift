#if Diarizer
import Accelerate
import CoreML
import Foundation
import OSLog

/// Cached speaker embedding + the mask that generated it, for skip strategy comparisons.
private struct CachedSpeakerEmbedding {
    let mask: [Float]
    let embedding: [Float]
}

private struct OfflineEmbeddingPending: Sendable {
    let chunkIndex: Int
    let speakerIndex: Int
    let startFrame: Int
    let endFrame: Int
    let frameWeights: [Float]
    let startTime: Double
    let endTime: Double
    let embedding256: [Float]

    init(
        chunkIndex: Int,
        speakerIndex: Int,
        startFrame: Int,
        endFrame: Int,
        frameWeights: [Float],
        startTime: Double,
        endTime: Double,
        embedding256: [Float]
    ) {
        self.chunkIndex = chunkIndex
        self.speakerIndex = speakerIndex
        self.startFrame = startFrame
        self.endFrame = endFrame
        self.frameWeights = frameWeights
        self.startTime = startTime
        self.endTime = endTime
        self.embedding256 = embedding256
    }
}

private struct OfflineChunkBatchInfo: Sendable {
    let chunkIndex: Int
    let chunkOffsetSeconds: Double
    let frameDuration: Double
    let speakerWeights: [[Float]]

    init(
        chunkIndex: Int,
        chunkOffsetSeconds: Double,
        frameDuration: Double,
        speakerWeights: [[Float]]
    ) {
        self.chunkIndex = chunkIndex
        self.chunkOffsetSeconds = chunkOffsetSeconds
        self.frameDuration = frameDuration
        self.speakerWeights = speakerWeights
    }
}

@available(macOS 14.0, iOS 17.0, *)
struct OfflineEmbeddingExtractor {
    private let fbankModel: MLModel
    private let embeddingModel: MLModel
    /// Only `extractEmbeddings` needs it; span embedding (`embedSpan`, `embedSpans`) doesn't.
    private let pldaTransform: PLDATransform?
    private let config: OfflineDiarizerConfig
    private let logger = AppLogger(category: "OfflineEmbedding")
    private let memoryOptimizer = ANEMemoryOptimizer()
    private let fbankInputName: String
    private let fbankOutputName: String
    private let fbankFeatureName: String
    private let weightInputName: String
    private let fbankInputShape: [NSNumber]
    private let weightInputShape: [NSNumber]
    private let audioSampleCount: Int
    private let weightFrameCount: Int
    private let modelBatchLimit: Int
    private let embeddingOutputName: String
    /// Run zero-input FBANK and embedding predictions before extraction.
    private let warmUp: Bool

    init(
        fbankModel: MLModel,
        embeddingModel: MLModel,
        pldaTransform: PLDATransform?,
        config: OfflineDiarizerConfig,
        warmUp: Bool = true
    ) {
        self.fbankModel = fbankModel
        self.embeddingModel = embeddingModel
        self.pldaTransform = pldaTransform
        self.config = config
        self.warmUp = warmUp

        // Resolve FBANK input metadata
        let fbankDescription = fbankModel.modelDescription
        guard
            let audioInput = fbankDescription.inputDescriptionsByName["audio"],
            let audioConstraint = audioInput.multiArrayConstraint
        else {
            logger.error("FBANK model is missing `audio` multiarray input; required for offline pipeline")
            preconditionFailure("FBANK model must expose an `audio` MLMultiArray input")
        }
        self.fbankInputName = "audio"
        let resolvedAudioSamples = OfflineEmbeddingExtractor.resolveElementCount(
            from: audioConstraint,
            fallback: config.samplesPerWindow
        )
        self.audioSampleCount = max(1, min(config.samplesPerWindow, resolvedAudioSamples))
        let audioFallbackShape = OfflineEmbeddingExtractor.defaultShape(
            dimensionHint: OfflineEmbeddingExtractor.dimensionHint(for: audioConstraint),
            minimumCount: 3,
            lastDimension: self.audioSampleCount
        )
        self.fbankInputShape = OfflineEmbeddingExtractor.sanitizedShape(
            from: audioConstraint,
            fallback: audioFallbackShape
        )

        // Resolve FBANK output metadata
        guard
            let fbankOutput = fbankDescription.outputDescriptionsByName["fbank_features"],
            fbankOutput.type == .multiArray
        else {
            logger.error("FBANK model missing `fbank_features` multiarray output")
            preconditionFailure("FBANK model must expose `fbank_features` multiarray output")
        }
        self.fbankOutputName = "fbank_features"

        // Resolve embedding model inputs
        let embeddingDescription = embeddingModel.modelDescription
        let embeddingInputs = embeddingDescription.inputDescriptionsByName
        guard
            let fbankFeatureInput = embeddingInputs["fbank_features"],
            fbankFeatureInput.type == .multiArray
        else {
            logger.error("Embedding model missing `fbank_features` multiarray input")
            preconditionFailure("Embedding model must expose `fbank_features` multiarray input")
        }
        self.fbankFeatureName = "fbank_features"

        guard
            let weightInput = embeddingInputs["weights"],
            let weightConstraint = weightInput.multiArrayConstraint
        else {
            logger.error("Embedding model missing `weights` multiarray input")
            preconditionFailure("Embedding model must expose `weights` MLMultiArray input")
        }
        self.weightInputName = "weights"
        let resolvedWeightFrames = OfflineEmbeddingExtractor.resolveElementCount(
            from: weightConstraint,
            fallback: 589
        )
        self.weightFrameCount = max(1, resolvedWeightFrames)
        let weightFallbackShape = OfflineEmbeddingExtractor.defaultShape(
            dimensionHint: OfflineEmbeddingExtractor.dimensionHint(for: weightConstraint),
            minimumCount: 2,
            lastDimension: self.weightFrameCount
        )
        self.weightInputShape = OfflineEmbeddingExtractor.sanitizedShape(
            from: weightConstraint,
            fallback: weightFallbackShape
        )

        self.modelBatchLimit = max(1, min(config.embeddingBatchSize, 32))

        guard embeddingDescription.outputDescriptionsByName["embedding"] != nil else {
            logger.error("Embedding model missing `embedding` multiarray output")
            preconditionFailure("Embedding model must expose `embedding` multiarray output")
        }
        self.embeddingOutputName = "embedding"

        let audioShapeString = fbankInputShape.map { "\($0.intValue)" }.joined(separator: "×")
        let weightShapeString = weightInputShape.map { "\($0.intValue)" }.joined(separator: "×")
        logger.debug(
            "Offline embedding configured with FBANK input \(fbankInputName)[\(audioShapeString)] → \(fbankOutputName); embedding consumes \(fbankFeatureName) + \(weightInputName)[\(weightShapeString)] (frames=\(weightFrameCount)), maxBatch=\(modelBatchLimit), output=\(embeddingOutputName)"
        )
    }

    func extractEmbeddings(
        audio: [Float],
        segmentation: SegmentationOutput
    ) async throws -> [TimedEmbedding] {
        try await extractEmbeddings(
            audioSource: ArrayAudioSampleSource(samples: audio),
            segmentation: segmentation
        )
    }

    func extractEmbeddings(
        audioSource: AudioSampleSource,
        segmentation: SegmentationOutput
    ) async throws -> [TimedEmbedding] {
        let stream = AsyncThrowingStream<SegmentationChunk, Error> { continuation in
            for chunkIndex in 0..<segmentation.numChunks {
                guard segmentation.speakerWeights.indices.contains(chunkIndex) else { continue }
                let chunkSpeakerWeights = segmentation.speakerWeights[chunkIndex]
                guard !chunkSpeakerWeights.isEmpty else { continue }

                let chunkOffsetSeconds: Double
                if segmentation.chunkOffsets.indices.contains(chunkIndex) {
                    chunkOffsetSeconds = segmentation.chunkOffsets[chunkIndex]
                } else {
                    chunkOffsetSeconds = Double(chunkIndex) * config.windowDuration
                }

                let chunkLogProbs: [[Float]]
                if segmentation.logProbs.indices.contains(chunkIndex) {
                    chunkLogProbs = segmentation.logProbs[chunkIndex]
                } else {
                    chunkLogProbs = []
                }

                let chunk = SegmentationChunk(
                    chunkIndex: chunkIndex,
                    chunkOffsetSeconds: chunkOffsetSeconds,
                    frameDuration: segmentation.frameDuration,
                    logProbs: chunkLogProbs,
                    speakerWeights: chunkSpeakerWeights
                )
                continuation.yield(chunk)
            }
            continuation.finish()
        }

        return try await extractEmbeddings(
            audioSource: audioSource,
            segmentationStream: stream
        )
    }

    /// Extract a single raw 256-dim embedding over an exact time span of the audio.
    ///
    /// Used by span re-embedding post-passes (zero-vote re-embed; the fork's
    /// short-segment relabel). The span's samples are repeated to fill the model window
    /// and every frame is weighted, so the embedding reflects the span's speaker
    /// exclusively (neighboring audio never enters the window).
    ///
    /// The window is not zero-padded: the bundled FBank subtracts the mean log-mel over
    /// the whole window, and zero samples sit at the log floor, so for a span much
    /// shorter than the window that mean is mostly padding and the speaker is lost
    /// (#968).
    ///
    /// - Parameters:
    ///   - audioSource: Full-session audio source (same one used by the main pipeline).
    ///   - startSeconds: Span start, in seconds.
    ///   - endSeconds: Span end, in seconds. Spans longer than one model window are
    ///     truncated to the window duration.
    /// - Returns: Raw embedding vector (not L2-normalized).
    func embedSpan(
        audioSource: AudioSampleSource,
        startSeconds: Double,
        endSeconds: Double
    ) throws -> [Float] {
        let samples = try sampleRange(audioSource: audioSource, startSeconds: startSeconds, endSeconds: endSeconds)
        let truncated = samples.lowerBound..<min(samples.upperBound, samples.lowerBound + config.samplesPerWindow)
        guard let embedding = try embedWindows(audioSource: audioSource, pieces: [(0, truncated)], spanCount: 1).first
        else {
            throw OfflineDiarizationError.processingFailed("embedSpan: no embedding produced")
        }
        return embedding
    }

    /// Raw 256-dim embeddings for many spans of one audio source, in input order.
    ///
    /// Each span is embedded like `embedSpan`, except that spans longer than one model window
    /// are cut into equal pieces of at most one window and the pieces' embeddings averaged (the
    /// pipeline's speaker centroids are means of raw embeddings too). FBANK and embedding
    /// predictions run in batches of up to `embeddingBatchSize` windows.
    func embedSpans(
        audioSource: AudioSampleSource,
        spans: [Range<Double>]
    ) throws -> [[Float]] {
        var pieces: [(span: Int, samples: Range<Int>)] = []
        for (index, span) in spans.enumerated() {
            let samples = try sampleRange(
                audioSource: audioSource, startSeconds: span.lowerBound, endSeconds: span.upperBound)
            for piece in Self.spanPieces(samples, windowLength: config.samplesPerWindow) {
                pieces.append((index, piece))
            }
        }
        return try embedWindows(audioSource: audioSource, pieces: pieces, spanCount: spans.count)
    }

    /// Splits `range` into the fewest equal pieces of at most `windowLength` samples.
    static func spanPieces(_ range: Range<Int>, windowLength: Int) -> [Range<Int>] {
        guard !range.isEmpty, windowLength > 0 else { return [] }
        let count = (range.count + windowLength - 1) / windowLength
        return (0..<count).map { piece in
            let start = range.lowerBound + range.count * piece / count
            let end = range.lowerBound + range.count * (piece + 1) / count
            return start..<end
        }
    }

    /// Sample range of a time span, clamped to the audio.
    private func sampleRange(
        audioSource: AudioSampleSource,
        startSeconds: Double,
        endSeconds: Double
    ) throws -> Range<Int> {
        try Self.sampleRange(
            startSeconds: startSeconds, endSeconds: endSeconds,
            sampleRate: config.sampleRate, sampleCount: audioSource.sampleCount)
    }

    /// Sample range of a time span, clamped to `0..<sampleCount`. Spans come from callers' timestamps, so a
    /// non-finite, reversed or out-of-range one throws `invalidSpan` instead of trapping in `Int(_:)`, and a
    /// span with no samples left throws `processingFailed`.
    static func sampleRange(
        startSeconds: Double,
        endSeconds: Double,
        sampleRate: Int,
        sampleCount: Int
    ) throws -> Range<Int> {
        guard startSeconds.isFinite, endSeconds.isFinite else {
            throw OfflineDiarizationError.invalidSpan("span [\(startSeconds)s, \(endSeconds)s) is not finite")
        }
        guard endSeconds >= startSeconds else {
            throw OfflineDiarizationError.invalidSpan("span [\(startSeconds)s, \(endSeconds)s) ends before it starts")
        }
        let rate = Double(sampleRate)
        let audioSeconds = Double(sampleCount) / rate
        guard startSeconds < audioSeconds else {
            throw OfflineDiarizationError.invalidSpan(
                "span [\(startSeconds)s, \(endSeconds)s) starts after the audio ends (\(audioSeconds)s)"
            )
        }
        // Clamped as Doubles first: `Int(_:)` traps outside its range.
        let total = Double(sampleCount)
        let startSample = Int(min(max((startSeconds * rate).rounded(), 0), total))
        let endSample = Int(min(max((endSeconds * rate).rounded(), 0), total))
        guard endSample > startSample else {
            throw OfflineDiarizationError.processingFailed(
                "embedSpan: empty span [\(startSeconds)s, \(endSeconds)s)"
            )
        }
        return startSample..<endSample
    }

    /// Embeds each piece (at most one window long) tiled to fill the window, in batches, and
    /// returns the mean embedding of each span's pieces.
    private func embedWindows(
        audioSource: AudioSampleSource,
        pieces: [(span: Int, samples: Range<Int>)],
        spanCount: Int
    ) throws -> [[Float]] {
        guard config.samplesPerWindow > 0 else {
            throw OfflineDiarizationError.invalidConfiguration(
                "segmentation.windowDurationSeconds must be positive to embed spans"
            )
        }
        // Every frame holds the span's own audio, so the mask covers the whole window.
        let weightsArray = try prepareWeightsInput(
            weights: [Float](repeating: 1, count: weightFrameCount)
        )
        var sums = [[Float]](repeating: [], count: spanCount)
        var counts = [Int](repeating: 0, count: spanCount)
        let batchLimit = min(modelBatchLimit, 32)

        for batchStart in stride(from: 0, to: pieces.count, by: batchLimit) {
            try Task.checkCancellation()
            // Each batch's Core ML outputs are autoreleased. `embedSpans` runs on an actor, whose
            // thread does not drain them, so without this pool iOS kept every call's outputs.
            try autoreleasepool {
                try embedBatch(
                    pieces[batchStart..<min(batchStart + batchLimit, pieces.count)],
                    audioSource: audioSource, weightsArray: weightsArray, sums: &sums, counts: &counts)
            }
        }
        return zip(sums, counts).map { sum, count in sum.map { $0 / Float(max(count, 1)) } }
    }

    private func embedBatch(
        _ batch: ArraySlice<(span: Int, samples: Range<Int>)>,
        audioSource: AudioSampleSource,
        weightsArray: MLMultiArray,
        sums: inout [[Float]],
        counts: inout [Int]
    ) throws {
        let audioArrays = try batch.map { piece -> MLMultiArray in
            var span = [Float](repeating: 0, count: piece.samples.count)
            try span.withUnsafeMutableBufferPointer { pointer in
                guard let baseAddress = pointer.baseAddress else {
                    throw OfflineDiarizationError.processingFailed("embedSpan: failed to access span buffer")
                }
                try audioSource.copySamples(
                    into: baseAddress, offset: piece.samples.lowerBound, count: piece.samples.count)
            }
            let window = Self.tiledWindow(span, length: config.samplesPerWindow)
            return try window.withUnsafeBufferPointer { pointer -> MLMultiArray in
                guard let baseAddress = pointer.baseAddress else {
                    throw OfflineDiarizationError.processingFailed("embedSpan: failed to access span buffer")
                }
                return try prepareFbankInput(chunkPointer: baseAddress, length: window.count)
            }
        }
        let fbankFeatures = try runFbankBatch(audioArrays: audioArrays)
        let embeddings = try runEmbeddingBatch(fbankFeatures: fbankFeatures, weightsArray: weightsArray)
        for (piece, embedding) in zip(batch, embeddings) {
            sums[piece.span] = sums[piece.span].isEmpty ? embedding : zip(sums[piece.span], embedding).map(+)
            counts[piece.span] += 1
        }
    }

    /// Repeats `span` end to end until it fills `length` samples.
    static func tiledWindow(_ span: [Float], length: Int) -> [Float] {
        guard !span.isEmpty else { return [Float](repeating: 0, count: length) }
        var window = [Float]()
        window.reserveCapacity(length)
        while window.count < length {
            window.append(contentsOf: span.prefix(length - window.count))
        }
        return window
    }

    func extractEmbeddings<S: AsyncSequence>(
        audioSource: AudioSampleSource,
        segmentationStream: S
    ) async throws -> [TimedEmbedding] where S.Element == SegmentationChunk {
        var embeddings: [TimedEmbedding] = []
        embeddings.reserveCapacity(config.embeddingBatchSize * 8)

        let overlapThreshold: Float = 1e-3

        let maxPLDABatch = max(1, min(config.embeddingBatchSize, modelBatchLimit))
        let fbankBatchLimit = min(modelBatchLimit, 32)
        var pendingEmbeddings: [[Float]] = []
        var pendingMetadata: [OfflineEmbeddingPending] = []
        pendingEmbeddings.reserveCapacity(maxPLDABatch)
        pendingMetadata.reserveCapacity(maxPLDABatch)

        var processedMasks = 0
        var fallbackMaskCount = 0
        var emptyMaskCount = 0
        var accumulatedMaskFrames: Double = 0
        let chunkSize = config.samplesPerWindow
        var chunkBuffer = [Float](repeating: 0, count: chunkSize)
        let totalSamples = audioSource.sampleCount
        var batchAudioInputs: [MLMultiArray] = []
        var batchInfos: [OfflineChunkBatchInfo] = []
        batchAudioInputs.reserveCapacity(fbankBatchLimit)
        batchInfos.reserveCapacity(fbankBatchLimit)
        let clock = ContinuousClock()
        var fbankDuration: Duration = .zero
        var maskPreparationDuration: Duration = .zero
        var resampleDuration: Duration = .zero
        var embeddingDuration: Duration = .zero
        var pldaDuration: Duration = .zero
        var evaluatedMaskCount = 0
        var fbankWindowCount = 0
        var fbankBatchCallCount = 0
        var pldaOutputCount = 0
        var pldaBatchCallCount = 0

        // Cache for embedding skip strategy (maskSimilarity).
        // Keyed by local speaker index (0..2 within each powerset chunk).
        // Cleared between FBANK batches to prevent stale cross-batch hits,
        // since speaker indices are local to each powerset chunk, not global IDs.
        var embeddingCache: [Int: CachedSpeakerEmbedding] = [:]
        var skippedEmbeddingCount = 0

        // Hoist threshold extraction outside the hot loop — config is immutable during extraction.
        let skipThreshold: Float?
        if case .maskSimilarity(let threshold) = config.embeddingSkipStrategy {
            skipThreshold = threshold
        } else {
            skipThreshold = nil
        }

        func performEmbeddingWarmup() throws {
            let warmupAudioArray = try memoryOptimizer.createAlignedArray(
                shape: fbankInputShape,
                dataType: .float32
            )
            let warmupAudioPointer = warmupAudioArray.dataPointer.assumingMemoryBound(to: Float.self)
            vDSP_vclr(warmupAudioPointer, 1, vDSP_Length(warmupAudioArray.count))

            let warmupFbankFeatures = try runFbankModel(audioArray: warmupAudioArray)
            let zeroWeights = [Float](repeating: 0, count: weightFrameCount)
            let warmupWeightsArray = try prepareWeightsInput(weights: zeroWeights)
            _ = try runEmbeddingModel(
                fbankFeatures: warmupFbankFeatures,
                weightsArray: warmupWeightsArray
            )
        }

        func resolveFrameDuration(_ chunk: SegmentationChunk) -> Double {
            if chunk.frameDuration > 0 {
                return chunk.frameDuration
            }
            let frameCount = max(1, chunk.speakerWeights.count)
            guard frameCount > 0 else {
                return max(1e-3, config.windowDuration)
            }
            return config.windowDuration / Double(frameCount)
        }

        func requiredMinFrames(for frameDuration: Double) -> Int {
            guard frameDuration > 0 else {
                return 1
            }
            let count = Int(ceil(config.minSegmentDuration / frameDuration))
            return max(1, count)
        }

        func flushPending() async throws {
            guard !pendingEmbeddings.isEmpty else { return }
            let pldaStart = clock.now
            guard let pldaTransform else {
                throw OfflineDiarizationError.modelNotLoaded("PLDA transform")
            }
            let rhoBatch = try await pldaTransform.transform(pendingEmbeddings)
            pldaDuration += pldaStart.duration(to: clock.now)
            pldaOutputCount += rhoBatch.count
            pldaBatchCallCount += 1
            guard rhoBatch.count == pendingMetadata.count else {
                throw OfflineDiarizationError.processingFailed(
                    "PldaRho batch size mismatch (expected \(pendingMetadata.count), got \(rhoBatch.count))"
                )
            }

            for (info, rho) in zip(pendingMetadata, rhoBatch) {
                let timedEmbedding = TimedEmbedding(
                    chunkIndex: info.chunkIndex,
                    speakerIndex: info.speakerIndex,
                    startFrame: info.startFrame,
                    endFrame: info.endFrame,
                    frameWeights: info.frameWeights,
                    startTime: info.startTime,
                    endTime: info.endTime,
                    embedding256: info.embedding256,
                    rho128: rho
                )
                embeddings.append(timedEmbedding)
            }

            pendingEmbeddings.removeAll(keepingCapacity: true)
            pendingMetadata.removeAll(keepingCapacity: true)
        }

        func processChunk(info: OfflineChunkBatchInfo, fbankFeatures: MLMultiArray) async throws {
            let chunkSpeakerWeights = info.speakerWeights
            guard !chunkSpeakerWeights.isEmpty else { return }
            let frameCount = chunkSpeakerWeights.count
            guard let speakerCount = chunkSpeakerWeights.first?.count, speakerCount > 0 else { return }

            let minFramesForEmbedding = requiredMinFrames(for: info.frameDuration)

            var baseMask = [Float](repeating: 0, count: frameCount)
            var cleanMask = [Float](repeating: 0, count: frameCount)
            let overlapFrames: [Bool]
            if config.embeddingExcludeOverlap {
                var frames = [Bool](repeating: false, count: frameCount)
                for (frame, weights) in chunkSpeakerWeights.enumerated() {
                    var active = 0
                    for value in weights where value > overlapThreshold {
                        active += 1
                        if active > 1 {
                            frames[frame] = true
                            break
                        }
                    }
                }
                overlapFrames = frames
            } else {
                overlapFrames = []
            }

            let totalWeightCount = frameCount * speakerCount
            guard totalWeightCount > 0 else { return }

            let rowMajorShape: [NSNumber] = [
                NSNumber(value: frameCount),
                NSNumber(value: speakerCount),
            ]
            let rowMajorKey = "offline_embedding_row_major_\(frameCount)_\(speakerCount)"
            let rowMajorBuffer = try memoryOptimizer.getPooledBuffer(
                key: rowMajorKey,
                shape: rowMajorShape,
                dataType: .float32
            )
            let rowMajorPointer = rowMajorBuffer.dataPointer.assumingMemoryBound(to: Float.self)
            vDSP_vclr(rowMajorPointer, 1, vDSP_Length(totalWeightCount))

            chunkSpeakerWeights.enumerated().forEach { frameIndex, weights in
                let destination = rowMajorPointer.advanced(by: frameIndex * speakerCount)
                weights.withUnsafeBufferPointer { rowPointer in
                    guard let rowPtrBase = rowPointer.baseAddress else { return }
                    destination.update(from: rowPtrBase, count: speakerCount)
                }
            }

            let transposedShape: [NSNumber] = [
                NSNumber(value: speakerCount),
                NSNumber(value: frameCount),
            ]
            let transposedKey = "offline_embedding_transposed_\(speakerCount)_\(frameCount)"
            let transposedBuffer = try memoryOptimizer.getPooledBuffer(
                key: transposedKey,
                shape: transposedShape,
                dataType: .float32
            )
            let transposedPointer = transposedBuffer.dataPointer.assumingMemoryBound(to: Float.self)
            vDSP_mtrans(
                rowMajorPointer,
                1,
                transposedPointer,
                1,
                vDSP_Length(speakerCount),
                vDSP_Length(frameCount)
            )

            for speakerIndex in 0..<speakerCount {
                evaluatedMaskCount += 1
                let maskStart = clock.now

                let columnOffset = speakerIndex * frameCount
                baseMask.withUnsafeMutableBufferPointer { pointer in
                    guard let destBase = pointer.baseAddress else { return }
                    let columnPointer = transposedPointer.advanced(by: columnOffset)
                    destBase.update(from: columnPointer, count: frameCount)
                }

                let baseSum = VDSPOperations.sum(baseMask)
                if baseSum <= 0 {
                    maskPreparationDuration += maskStart.duration(to: clock.now)
                    emptyMaskCount += 1
                    continue
                }

                cleanMask = baseMask
                if config.embeddingExcludeOverlap {
                    for frame in 0..<frameCount where overlapFrames[frame] {
                        cleanMask[frame] = 0
                    }
                }

                let cleanSum = VDSPOperations.sum(cleanMask)
                let minActiveRatio = config.embeddingMinActiveRatio
                if cleanSum < Float(frameCount) * minActiveRatio {
                    maskPreparationDuration += maskStart.duration(to: clock.now)
                    emptyMaskCount += 1
                    continue
                }
                let maskToUse: [Float]
                let maskSum: Float
                if cleanSum >= Float(minFramesForEmbedding) {
                    maskToUse = cleanMask
                    maskSum = cleanSum
                } else {
                    maskToUse = baseMask
                    maskSum = baseSum
                    fallbackMaskCount += 1
                }

                let maskPrepEnd = clock.now
                maskPreparationDuration += maskStart.duration(to: maskPrepEnd)

                if maskSum <= 0 {
                    emptyMaskCount += 1
                    continue
                }

                let resampleStart = maskPrepEnd
                let resampledMask = WeightInterpolation.resample(maskToUse, to: weightFrameCount)
                let maskEnergy = VDSPOperations.sum(resampledMask)
                let resampleEnd = clock.now
                resampleDuration += resampleStart.duration(to: resampleEnd)
                if maskEnergy <= 0 {
                    emptyMaskCount += 1
                    continue
                }

                // Check if we can reuse a cached embedding instead of running the model.
                // Compares against the mask that PRODUCED the cached embedding (not a rolling
                // previous mask) to prevent drift: M1→M2→M3 each differ by 5%, but M3 vs M1
                // could differ by 15%. Pinning to the generating mask detects cumulative drift.
                let embedding256: [Float]
                if let threshold = skipThreshold,
                    let cached = embeddingCache[speakerIndex],
                    maskCosineSimilarity(maskToUse, cached.mask) >= threshold
                {
                    embedding256 = cached.embedding
                    skippedEmbeddingCount += 1
                } else {
                    let embeddingStart = resampleEnd
                    let weightsArray = try prepareWeightsInput(weights: resampledMask)
                    embedding256 = try runEmbeddingModel(
                        fbankFeatures: fbankFeatures,
                        weightsArray: weightsArray
                    )
                    let embeddingEnd = clock.now
                    embeddingDuration += embeddingStart.duration(to: embeddingEnd)

                    // Cache the pre-resample mask that generated this embedding. The model
                    // actually receives the resampled version, but cosine similarity is
                    // approximately preserved through WeightInterpolation.resample's
                    // deterministic linear interpolation. The skip condition is conservative:
                    // pre-resample similarity ≥ threshold implies post-resample similarity,
                    // but not vice versa — so we may miss some valid skips, never reuse wrongly.
                    if skipThreshold != nil {
                        embeddingCache[speakerIndex] = CachedSpeakerEmbedding(
                            mask: maskToUse, embedding: embedding256)
                    }
                }

                let firstActive = maskToUse.firstIndex(where: { $0 > overlapThreshold }) ?? 0
                let lastActive = maskToUse.lastIndex(where: { $0 > overlapThreshold }) ?? firstActive
                let startTime = info.chunkOffsetSeconds + Double(firstActive) * info.frameDuration
                let endTime = info.chunkOffsetSeconds + Double(lastActive + 1) * info.frameDuration

                processedMasks += 1
                accumulatedMaskFrames += Double(maskSum)

                pendingEmbeddings.append(embedding256)
                pendingMetadata.append(
                    OfflineEmbeddingPending(
                        chunkIndex: info.chunkIndex,
                        speakerIndex: speakerIndex,
                        startFrame: firstActive,
                        endFrame: lastActive,
                        frameWeights: maskToUse,
                        startTime: startTime,
                        endTime: endTime,
                        embedding256: embedding256
                    )
                )

                if pendingEmbeddings.count == maxPLDABatch {
                    try await flushPending()
                }
            }
        }

        func flushFbankBatch() async throws {
            guard !batchAudioInputs.isEmpty else { return }

            let fbankStart = clock.now
            let fbankOutputs = try runFbankBatch(audioArrays: batchAudioInputs)
            fbankDuration += fbankStart.duration(to: clock.now)
            fbankBatchCallCount += 1
            guard fbankOutputs.count == batchInfos.count else {
                throw OfflineDiarizationError.processingFailed(
                    "FBANK batch produced mismatched output count (\(fbankOutputs.count) vs \(batchInfos.count))"
                )
            }

            for index in 0..<batchInfos.count {
                try await processChunk(info: batchInfos[index], fbankFeatures: fbankOutputs[index])
            }

            // Clear embedding skip cache AFTER processing this batch, before the next.
            // Speaker indices are LOCAL to each powerset chunk (0, 1, 2) — not global IDs.
            // Within a batch, consecutive overlapping windows share audio so speaker ordering
            // is stable and cache hits are valid. Across batch boundaries the audio region
            // shifts and speaker index assignments may change.
            if skipThreshold != nil {
                embeddingCache.removeAll(keepingCapacity: true)
            }

            batchAudioInputs.removeAll(keepingCapacity: true)
            batchInfos.removeAll(keepingCapacity: true)
        }

        if warmUp {
            do {
                try performEmbeddingWarmup()
            } catch {
                logger.debug("Embedding warmup skipped due to error: \(error.localizedDescription)")
            }
        }

        for try await chunk in segmentationStream {
            try Task.checkCancellation()

            let chunkSpeakerWeights = chunk.speakerWeights
            guard !chunkSpeakerWeights.isEmpty else { continue }

            let frameDuration = resolveFrameDuration(chunk)
            let chunkOffsetSeconds =
                chunk.chunkOffsetSeconds.isFinite
                ? chunk.chunkOffsetSeconds
                : Double(chunk.chunkIndex) * config.windowDuration

            let estimatedStartSample = Int((chunkOffsetSeconds * Double(config.sampleRate)).rounded())
            let clampedStartSample = max(0, min(estimatedStartSample, totalSamples))
            let endSample = min(clampedStartSample + chunkSize, totalSamples)
            guard clampedStartSample < endSample else {
                continue
            }

            chunkBuffer.withUnsafeMutableBufferPointer { pointer in
                vDSP_vclr(pointer.baseAddress!, 1, vDSP_Length(pointer.count))
            }
            try chunkBuffer.withUnsafeMutableBufferPointer { pointer in
                guard let baseAddress = pointer.baseAddress else { return }
                try audioSource.copySamples(
                    into: baseAddress,
                    offset: clampedStartSample,
                    count: chunkSize
                )
            }

            let chunkLength = endSample - clampedStartSample
            let fbankInput = try chunkBuffer.withUnsafeBufferPointer { pointer -> MLMultiArray in
                guard let baseAddress = pointer.baseAddress else {
                    throw OfflineDiarizationError.processingFailed("Failed to access chunk buffer")
                }
                return try prepareFbankInput(
                    chunkPointer: baseAddress,
                    length: chunkLength
                )
            }

            fbankWindowCount += 1
            batchAudioInputs.append(fbankInput)
            batchInfos.append(
                OfflineChunkBatchInfo(
                    chunkIndex: chunk.chunkIndex,
                    chunkOffsetSeconds: chunkOffsetSeconds,
                    frameDuration: frameDuration,
                    speakerWeights: chunkSpeakerWeights
                )
            )

            if batchAudioInputs.count == fbankBatchLimit {
                try await flushFbankBatch()
            }
        }

        try await flushFbankBatch()
        try await flushPending()

        if processedMasks > 0 {
            let meanMaskFrames = accumulatedMaskFrames / Double(processedMasks)
            let meanString = String(format: "%.2f", meanMaskFrames)
            logger.debug(
                "Embedding masks generated: \(embeddings.count) (meanActiveFrames=\(meanString), fallbackMasks=\(fallbackMaskCount), emptyMasks=\(emptyMaskCount))"
            )
        } else {
            logger.debug("Embedding extractor produced no valid speaker masks")
        }

        if fbankWindowCount > 0 || evaluatedMaskCount > 0 || pldaOutputCount > 0 {
            let fbankMs = Self.milliseconds(from: fbankDuration)
            let maskPrepMs = Self.milliseconds(from: maskPreparationDuration)
            let resampleMs = Self.milliseconds(from: resampleDuration)
            let embeddingMs = Self.milliseconds(from: embeddingDuration)
            let pldaMs = Self.milliseconds(from: pldaDuration)

            let fbankPerWindow = fbankWindowCount > 0 ? fbankMs / Double(fbankWindowCount) : 0
            let maskPrepPerEval = evaluatedMaskCount > 0 ? maskPrepMs / Double(evaluatedMaskCount) : 0
            let resamplePerValid = processedMasks > 0 ? resampleMs / Double(processedMasks) : 0
            let embeddingPerValid = processedMasks > 0 ? embeddingMs / Double(processedMasks) : 0
            let pldaPerValid = processedMasks > 0 ? pldaMs / Double(processedMasks) : 0
            let message =
                """
                Embedding timings: fbankTotal=\(String(format: "%.2f", fbankMs))ms (perWindow=\(String(format: "%.3f", fbankPerWindow))ms), \
                maskPrepTotal=\(String(format: "%.2f", maskPrepMs))ms (perEval=\(String(format: "%.3f", maskPrepPerEval))ms), \
                resampleTotal=\(String(format: "%.2f", resampleMs))ms (perValid=\(String(format: "%.3f", resamplePerValid))ms), \
                embeddingTotal=\(String(format: "%.2f", embeddingMs))ms (perValid=\(String(format: "%.3f", embeddingPerValid))ms), \
                pldaTotal=\(String(format: "%.2f", pldaMs))ms (perValid=\(String(format: "%.3f", pldaPerValid))ms), \
                batches(fbank=\(fbankBatchCallCount), plda=\(pldaBatchCallCount))\(skippedEmbeddingCount > 0 ? ", skipped=\(skippedEmbeddingCount)/\(processedMasks)" : "")
                """
            logger.debug(message)
            Self.emitProfileLog(message)
        }

        return embeddings
    }

    private func runFbankModel(
        audioArray: MLMultiArray
    ) throws -> MLMultiArray {
        guard let result = try runFbankBatch(audioArrays: [audioArray]).first else {
            throw OfflineDiarizationError.processingFailed("FBANK model produced no output")
        }
        return result
    }

    private func runFbankBatch(
        audioArrays: [MLMultiArray]
    ) throws -> [MLMultiArray] {
        guard !audioArrays.isEmpty else { return [] }
        var providers: [MLFeatureProvider] = []
        providers.reserveCapacity(audioArrays.count)
        for array in audioArrays {
            providers.append(
                ZeroCopyDiarizerFeatureProvider(
                    features: [
                        fbankInputName: MLFeatureValue(multiArray: array)
                    ]
                )
            )
        }

        let options = MLPredictionOptions()
        if #available(macOS 14.0, iOS 17.0, *) {
            for array in audioArrays {
                array.prefetchToNeuralEngine()
            }
        }

        let batchProvider = MLArrayBatchProvider(array: providers)
        let outputBatch = try fbankModel.predictions(from: batchProvider, options: options)
        guard outputBatch.count == audioArrays.count else {
            throw OfflineDiarizationError.processingFailed(
                "FBANK batch produced \(outputBatch.count) outputs for \(audioArrays.count) inputs"
            )
        }

        var results: [MLMultiArray] = []
        results.reserveCapacity(outputBatch.count)
        for index in 0..<outputBatch.count {
            guard
                let featureArray = outputBatch.features(at: index)
                    .featureValue(for: fbankOutputName)?.multiArrayValue
            else {
                throw OfflineDiarizationError.processingFailed(
                    "FBANK model missing \(fbankOutputName) output at batch index \(index)"
                )
            }
            recenterOnSignal(featureArray, audio: audioArrays[index])
            results.append(featureArray)
        }

        return results
    }

    /// Applies `SilenceAwareFbank` to one `[1, 1, bands, frames]` FBANK output in place.
    private func recenterOnSignal(_ features: MLMultiArray, audio: MLMultiArray) {
        guard features.dataType == .float32, audio.dataType == .float32, features.shape.count == 4 else {
            return
        }
        let bandCount = features.shape[2].intValue
        let frameCount = features.shape[3].intValue
        let audioPointer = audio.dataPointer.assumingMemoryBound(to: Float.self)
        let silent = SilenceAwareFbank.silentFrames(
            audio: UnsafeBufferPointer(start: audioPointer, count: audio.count),
            frameCount: frameCount
        )
        SilenceAwareFbank.recenter(
            features: features.dataPointer.assumingMemoryBound(to: Float.self),
            bandCount: bandCount,
            bandStride: features.strides[2].intValue,
            frameStride: features.strides[3].intValue,
            silent: silent
        )
    }

    private func prepareFbankInput(
        chunkPointer: UnsafePointer<Float>,
        length: Int
    ) throws -> MLMultiArray {
        let array = try memoryOptimizer.createAlignedArray(
            shape: fbankInputShape,
            dataType: .float32
        )

        let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
        vDSP_vclr(pointer, 1, vDSP_Length(array.count))

        let copyCount = min(length, audioSampleCount, array.count)
        if copyCount > 0 {
            vDSP_mmov(
                chunkPointer,
                pointer,
                vDSP_Length(copyCount),
                1,
                vDSP_Length(copyCount),
                1
            )
        }

        return array
    }

    /// Cosine similarity between two speaker masks via `VDSPOperations.dotProduct`.
    private func maskCosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        let dot = VDSPOperations.dotProduct(a, b)
        let normA = VDSPOperations.dotProduct(a, a)
        let normB = VDSPOperations.dotProduct(b, b)
        let denom = sqrt(normA) * sqrt(normB)
        return denom > 0 ? dot / denom : 0
    }

    private func prepareWeightsInput(
        weights: [Float]
    ) throws -> MLMultiArray {
        let array = try memoryOptimizer.createAlignedArray(
            shape: weightInputShape,
            dataType: .float32
        )

        let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
        vDSP_vclr(pointer, 1, vDSP_Length(array.count))

        let copyCount = min(weights.count, weightFrameCount, array.count)
        if copyCount > 0 {
            weights.withUnsafeBufferPointer { buffer in
                vDSP_mmov(
                    buffer.baseAddress!,
                    pointer,
                    vDSP_Length(copyCount),
                    1,
                    vDSP_Length(copyCount),
                    1
                )
            }
        }

        return array
    }

    private func runEmbeddingModel(
        fbankFeatures: MLMultiArray,
        weightsArray: MLMultiArray
    ) throws -> [Float] {
        guard let embedding = try runEmbeddingBatch(fbankFeatures: [fbankFeatures], weightsArray: weightsArray).first
        else {
            throw OfflineDiarizationError.processingFailed("Embedding model produced no output")
        }
        return embedding
    }

    /// Runs the embedding model once per FBANK feature array, with the same frame weights for all.
    private func runEmbeddingBatch(
        fbankFeatures: [MLMultiArray],
        weightsArray: MLMultiArray
    ) throws -> [[Float]] {
        guard !fbankFeatures.isEmpty else { return [] }
        let providers: [MLFeatureProvider] = fbankFeatures.map { features in
            ZeroCopyDiarizerFeatureProvider(
                features: [
                    fbankFeatureName: MLFeatureValue(multiArray: features),
                    weightInputName: MLFeatureValue(multiArray: weightsArray),
                ]
            )
        }
        if #available(macOS 14.0, iOS 17.0, *) {
            for features in fbankFeatures {
                features.prefetchToNeuralEngine()
            }
            weightsArray.prefetchToNeuralEngine()
        }
        let outputBatch = try embeddingModel.predictions(
            from: MLArrayBatchProvider(array: providers),
            options: MLPredictionOptions()
        )
        guard outputBatch.count == fbankFeatures.count else {
            throw OfflineDiarizationError.processingFailed(
                "Embedding batch produced \(outputBatch.count) outputs for \(fbankFeatures.count) inputs"
            )
        }
        return try (0..<outputBatch.count).map { index in
            guard
                let embeddingArray = outputBatch.features(at: index)
                    .featureValue(for: embeddingOutputName)?.multiArrayValue
            else {
                throw OfflineDiarizationError.processingFailed("Embedding model missing \(embeddingOutputName) output")
            }
            let pointer = embeddingArray.dataPointer.assumingMemoryBound(to: Float.self)
            return Array(UnsafeBufferPointer(start: pointer, count: embeddingArray.count))
        }
    }

    private static func milliseconds(from duration: Duration) -> Double {
        let components = duration.components
        let secondsMs = Double(components.seconds) * 1_000
        let attosecondsMs = Double(components.attoseconds) / 1_000_000_000_000_000.0
        return secondsMs + attosecondsMs
    }

    private static let profilingLogger = AppLogger(category: "OfflineEmbedding")

    private static func emitProfileLog(_ message: String) {
        let line = "[Profiling] \(message)\n"
        if let data = line.data(using: .utf8) {
            do {
                try FileHandle.standardError.write(contentsOf: data)
            } catch {
                profilingLogger.warning("Failed to write profiling log: \(error.localizedDescription)")
            }
        }
    }

    private static func resolveElementCount(
        from constraint: MLMultiArrayConstraint?,
        fallback: Int
    ) -> Int {
        guard let shape = constraint?.shape, !shape.isEmpty else {
            return fallback
        }

        if let last = shape.last {
            let value = last.intValue
            if value > 0 {
                return value
            }
        }

        if let secondLast = shape.dropLast().last {
            let value = secondLast.intValue
            if value > 0 {
                return value
            }
        }

        return fallback
    }

    private static func sanitizedShape(
        from constraint: MLMultiArrayConstraint,
        fallback: [Int]
    ) -> [NSNumber] {
        if let enumerated = constraint.shapeConstraint.enumeratedShapes.first, !enumerated.isEmpty {
            return sanitizedShape(enumerated, fallback: fallback)
        }

        let explicitShape = constraint.shape
        if !explicitShape.isEmpty {
            return sanitizedShape(explicitShape, fallback: fallback)
        }

        let ranges = constraint.shapeConstraint.sizeRangeForDimension
        if !ranges.isEmpty {
            var sanitized: [NSNumber] = []
            sanitized.reserveCapacity(ranges.count)
            for (index, rangeValue) in ranges.enumerated() {
                let range = rangeValue.rangeValue
                let fallbackValue = fallbackValue(fallback, index: index)
                let candidate = range.location > 0 ? range.location : fallbackValue
                sanitized.append(NSNumber(value: max(1, candidate)))
            }
            return sanitized
        }

        return fallback.map { NSNumber(value: max(1, $0)) }
    }

    private static func sanitizedShape(
        _ shape: [NSNumber],
        fallback: [Int]
    ) -> [NSNumber] {
        guard !shape.isEmpty else {
            return fallback.map { NSNumber(value: max(1, $0)) }
        }

        var sanitized: [NSNumber] = []
        sanitized.reserveCapacity(shape.count)

        for (index, dimension) in shape.enumerated() {
            let value = dimension.intValue
            if value > 0 {
                sanitized.append(dimension)
            } else {
                let fallbackValue = fallbackValue(fallback, index: index)
                sanitized.append(NSNumber(value: max(1, fallbackValue)))
            }
        }

        return sanitized
    }

    private static func fallbackValue(
        _ fallback: [Int],
        index: Int
    ) -> Int {
        guard !fallback.isEmpty else {
            return 1
        }
        if index < fallback.count {
            return fallback[index]
        }
        return fallback.last ?? 1
    }

    private static func defaultShape(
        dimensionHint: Int,
        minimumCount: Int,
        lastDimension: Int
    ) -> [Int] {
        let count = max(max(dimensionHint, minimumCount), 1)
        var shape = Array(repeating: 1, count: count)
        shape[count - 1] = max(1, lastDimension)
        return shape
    }

    private static func dimensionHint(for constraint: MLMultiArrayConstraint) -> Int {
        if let enumerated = constraint.shapeConstraint.enumeratedShapes.first, !enumerated.isEmpty {
            return enumerated.count
        }
        let explicitCount = constraint.shape.count
        if explicitCount > 0 {
            return explicitCount
        }
        let rangeCount = constraint.shapeConstraint.sizeRangeForDimension.count
        if rangeCount > 0 {
            return rangeCount
        }
        return 0
    }
}
#endif
