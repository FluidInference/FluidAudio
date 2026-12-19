import CoreML
import Foundation
import XCTest

@testable import FluidAudio

@available(macOS 14, iOS 17, *)
final class CoherePipelineMaskTests: XCTestCase {

    // MARK: - DecoderVariant

    func testDecoderVariantCompiledFileNames() {
        XCTAssertEqual(
            CoherePipeline.DecoderVariant.v2.compiledFileName,
            ModelNames.CohereTranscribe.decoderCacheExternalV2CompiledFile)
        XCTAssertEqual(
            CoherePipeline.DecoderVariant.v1.compiledFileName,
            ModelNames.CohereTranscribe.decoderCacheExternalCompiledFile)
        XCTAssertEqual(
            CoherePipeline.DecoderVariant.v2.compiledFileName,
            "cohere_decoder_cache_external_v2.mlmodelc")
        XCTAssertEqual(
            CoherePipeline.DecoderVariant.v1.compiledFileName,
            "cohere_decoder_cache_external.mlmodelc")
        XCTAssertEqual(
            CoherePipeline.DecoderVariant.v3.compiledFileName,
            ModelNames.CohereTranscribe.decoderCacheExternalV3CompiledFile)
        XCTAssertEqual(
            CoherePipeline.DecoderVariant.v3.compiledFileName,
            "cohere_decoder_cache_external_v3.mlmodelc")
        XCTAssertTrue(ModelNames.CohereTranscribe.requiredModels.contains("cohere_decoder_cache_external_v3.mlmodelc"))
        XCTAssertFalse(ModelNames.CohereTranscribe.requiredModels.contains("cohere_decoder_cache_external_v2.mlmodelc"))
    }

    func testDecoderVariantUsesStaticSelfMask() {
        XCTAssertTrue(CoherePipeline.DecoderVariant.v3.usesStaticSelfMask)
        XCTAssertTrue(CoherePipeline.DecoderVariant.v2.usesStaticSelfMask)
        XCTAssertFalse(CoherePipeline.DecoderVariant.v1.usesStaticSelfMask)
    }

    // MARK: - buildSelfAttentionMask: dynamic (v1) path

    func testDynamicMaskShapeAndZeroFillFloat32() throws {
        let step = 4
        let mask = try CoherePipeline.buildSelfAttentionMask(
            step: step, length: CohereAsrConfig.maxSeqLen, useStatic: false, dtype: .float32)

        XCTAssertEqual(mask.shape, [1, 1, 1, NSNumber(value: step + 1)])
        XCTAssertEqual(mask.dataType, .float32)

        let ptr = mask.dataPointer.bindMemory(to: Float.self, capacity: step + 1)
        for i in 0...step {
            XCTAssertEqual(ptr[i], 0.0, "Dynamic mask must be zero-filled at \(i)")
        }
    }

    func testDynamicMaskShapeAndZeroFillFloat16() throws {
        let step = 7
        let mask = try CoherePipeline.buildSelfAttentionMask(
            step: step, length: CohereAsrConfig.maxSeqLen, useStatic: false, dtype: .float16)

        XCTAssertEqual(mask.shape, [1, 1, 1, NSNumber(value: step + 1)])
        XCTAssertEqual(mask.dataType, .float16)

        let ptr = mask.dataPointer.bindMemory(to: UInt16.self, capacity: step + 1)
        for i in 0...step {
            XCTAssertEqual(ptr[i], 0, "Dynamic FP16 mask must be zero-filled at \(i)")
        }
    }

    func testDynamicMaskAtStepZero() throws {
        let mask = try CoherePipeline.buildSelfAttentionMask(
            step: 0, length: CohereAsrConfig.maxSeqLen, useStatic: false, dtype: .float32)
        XCTAssertEqual(mask.shape, [1, 1, 1, 1])
        let ptr = mask.dataPointer.bindMemory(to: Float.self, capacity: 1)
        XCTAssertEqual(ptr[0], 0.0)
    }

    // MARK: - buildSelfAttentionMask: static (v2) path

    func testStaticMaskShapeIsAlwaysMaxSeqLen() throws {
        let mask = try CoherePipeline.buildSelfAttentionMask(
            step: 0, length: CohereAsrConfig.maxSeqLen, useStatic: true, dtype: .float32)
        XCTAssertEqual(
            mask.shape, [1, 1, 1, NSNumber(value: CohereAsrConfig.maxSeqLen)])
    }

    func testStaticMaskCausalSplitFloat32() throws {
        let step = 10
        let length = CohereAsrConfig.maxSeqLen
        let mask = try CoherePipeline.buildSelfAttentionMask(
            step: step, length: length, useStatic: true, dtype: .float32)

        XCTAssertEqual(mask.shape, [1, 1, 1, NSNumber(value: length)])
        XCTAssertEqual(mask.dataType, .float32)

        let ptr = mask.dataPointer.bindMemory(to: Float.self, capacity: length)
        for i in 0...step {
            XCTAssertEqual(ptr[i], 0.0, "Position \(i) (≤ step) must attend (0.0)")
        }
        for i in (step + 1)..<length {
            XCTAssertEqual(
                ptr[i], -1.0e4, "Position \(i) (> step) must be masked (-1e4)")
        }
    }

    func testStaticMaskCausalSplitFloat16() throws {
        let step = 5
        let length = CohereAsrConfig.maxSeqLen
        let mask = try CoherePipeline.buildSelfAttentionMask(
            step: step, length: length, useStatic: true, dtype: .float16)

        XCTAssertEqual(mask.shape, [1, 1, 1, NSNumber(value: length)])
        XCTAssertEqual(mask.dataType, .float16)

        let ptr = mask.dataPointer.bindMemory(to: UInt16.self, capacity: length)
        // FP16 zero is 0x0000; -1e4 is a nonzero sign-bit-set pattern. Assert
        // shape (zero vs. uniform nonzero) rather than hardcoding bits.
        for i in 0...step {
            XCTAssertEqual(
                ptr[i], 0, "Position \(i) (≤ step) must attend (FP16 zero)")
        }
        let blockedBits = ptr[step + 1]
        XCTAssertNotEqual(blockedBits, 0, "Blocked positions must be nonzero")
        XCTAssertNotEqual(
            blockedBits & 0x8000, 0, "Blocked positions must be negative (sign bit set)")
        for i in (step + 1)..<length {
            XCTAssertEqual(
                ptr[i], blockedBits,
                "All blocked positions must hold identical FP16 bits; mismatch at \(i)")
        }
    }

    func testStaticMaskAtFinalStepHasNoBlockedPositions() throws {
        // step == maxSeqLen - 1 → every position attends, none masked.
        let length = CohereAsrConfig.maxSeqLen
        let mask = try CoherePipeline.buildSelfAttentionMask(
            step: length - 1, length: length, useStatic: true, dtype: .float32)

        let ptr = mask.dataPointer.bindMemory(to: Float.self, capacity: length)
        for i in 0..<length {
            XCTAssertEqual(ptr[i], 0.0, "Final step: every position attends, got \(ptr[i]) at \(i)")
        }
    }

    func testStaticMaskAtStepZeroBlocksAllExceptFirst() throws {
        let length = CohereAsrConfig.maxSeqLen
        let mask = try CoherePipeline.buildSelfAttentionMask(
            step: 0, length: length, useStatic: true, dtype: .float32)

        let ptr = mask.dataPointer.bindMemory(to: Float.self, capacity: length)
        XCTAssertEqual(ptr[0], 0.0, "step=0 attends position 0")
        for i in 1..<length {
            XCTAssertEqual(ptr[i], -1.0e4, "step=0 must mask position \(i)")
        }
    }

    // MARK: - Cache length is a runtime value (#1013)

    func testStaticMaskHonorsProbedCacheLength() throws {
        // A 256-slot decoder must get a 256-wide mask, not the legacy 108.
        let length = 256
        let step = 150
        let mask = try CoherePipeline.buildSelfAttentionMask(
            step: step, length: length, useStatic: true, dtype: .float32)
        XCTAssertEqual(mask.shape, [1, 1, 1, NSNumber(value: length)])
        let ptr = mask.dataPointer.bindMemory(to: Float.self, capacity: length)
        for i in 0...step { XCTAssertEqual(ptr[i], 0) }
        for i in (step + 1)..<length { XCTAssertEqual(ptr[i], -1.0e4) }
    }

    func testResolveMaxNewTokensDefaultsToCacheCapacity() {
        // The last prompt step yields the first output, so a 10-token prompt
        // costs 9 of the cache's steps.
        XCTAssertEqual(
            CoherePipeline.resolveMaxNewTokens(requested: nil, cacheLength: 256, promptCount: 10), 247)
        XCTAssertEqual(
            CoherePipeline.resolveMaxNewTokens(requested: nil, cacheLength: 108, promptCount: 10), 99)
    }

    func testResolveMaxNewTokensClampsRequestToCache() {
        XCTAssertEqual(
            CoherePipeline.resolveMaxNewTokens(requested: 50, cacheLength: 256, promptCount: 10), 50)
        XCTAssertEqual(
            CoherePipeline.resolveMaxNewTokens(requested: 1000, cacheLength: 256, promptCount: 10), 247)
        XCTAssertEqual(
            CoherePipeline.resolveMaxNewTokens(requested: 0, cacheLength: 256, promptCount: 10), 0)
        XCTAssertEqual(
            CoherePipeline.resolveMaxNewTokens(requested: -5, cacheLength: 256, promptCount: 10), 0)
        XCTAssertEqual(
            CoherePipeline.resolveMaxNewTokens(requested: nil, cacheLength: 5, promptCount: 10), 0)
    }

    func testDecodeStepCountEmitsExactlyTheBudget() {
        let prompt = CohereAsrConfig.Language.german.promptSequence.count
        for (budget, cache) in [(0, 108), (1, 108), (50, 108), (99, 108), (247, 256)] {
            let steps = CoherePipeline.decodeStepCount(
                maxNewTokens: budget, promptCount: prompt, cacheLength: cache)
            XCTAssertLessThanOrEqual(steps, cache, "budget \(budget) cache \(cache)")
            // Outputs appear from step promptCount-1 onward.
            XCTAssertEqual(max(0, steps - (prompt - 1)), budget, "budget \(budget) cache \(cache)")
        }
        // The full default budget uses every cache slot exactly once.
        let full = CoherePipeline.resolveMaxNewTokens(requested: nil, cacheLength: 256, promptCount: prompt)
        XCTAssertEqual(
            CoherePipeline.decodeStepCount(maxNewTokens: full, promptCount: prompt, cacheLength: 256), 256)
    }

    func testMaxExtentPrefersFlexibleUpperBound() {
        let shape: [NSNumber] = [1, 8, 1, 128]
        XCTAssertEqual(CoherePipeline.maxExtent(shape: shape, shapeConstraint: nil, dimension: 2), 1)
        XCTAssertEqual(CoherePipeline.maxExtent(shape: shape, shapeConstraint: nil, dimension: 7), 0)
        XCTAssertEqual(CoherePipeline.maxExtent(shape: [1, 8, 108, 128], shapeConstraint: nil, dimension: 2), 108)
    }

    func testDecoderLayerCountFromCacheInputs() {
        let legacy = (0..<8).flatMap { ["k_cache_\($0)", "v_cache_\($0)"] } + ["input_id", "attention_mask"]
        XCTAssertEqual(CoherePipeline.decoderLayerCount(inputNames: legacy), 8)
        let nano = [
            "v_cache_3", "k_cache_0", "k_cache_1", "k_cache_2", "k_cache_3", "v_cache_0", "v_cache_1", "v_cache_2",
        ]
        XCTAssertEqual(CoherePipeline.decoderLayerCount(inputNames: nano), 4)
        // A layer without both halves ends the count; no caches means zero.
        XCTAssertEqual(CoherePipeline.decoderLayerCount(inputNames: ["k_cache_0", "v_cache_0", "k_cache_1"]), 1)
        XCTAssertEqual(CoherePipeline.decoderLayerCount(inputNames: ["input_id"]), 0)
    }

    func testTranscribe2ReposShipOnlyTheV3DecoderWhateverTheVariant() {
        // The 2.0 repos download the v2 encoder plus the word timestamp heads by default;
        // "base" is the plain encoder set, and the 03-2026 decoder variants do not apply.
        let timestamps = ModelNames.CohereTranscribe.requiredModelsWithWordTimestamps
        XCTAssertEqual(
            timestamps,
            [
                "cohere_encoder_v3.mlmodelc", "cohere_decoder_cache_external_v5.mlmodelc",
                "cohere_cross_kv.mlmodelc", "vocab.json", "cohere_alignment_head.mlmodelc", "alignment_tokenizer.json",
            ])
        // Nano's q8 folder downloads the INT8 v5 decoder in place of the FP16 one (#1237).
        let nano = ModelNames.CohereTranscribe.requiredModelsNanoWithWordTimestamps
        XCTAssertEqual(
            nano,
            [
                "cohere_encoder_v3.mlmodelc", "cohere_decoder_cache_external_v5_int8.mlmodelc",
                "cohere_cross_kv.mlmodelc", "vocab.json", "cohere_alignment_head.mlmodelc", "alignment_tokenizer.json",
            ])
        for variant in [nil, "v1", "v2", "v3"] {
            XCTAssertEqual(
                ModelNames.getRequiredModelNames(for: .cohereTranscribe2NanoCoreml, variant: variant),
                nano, "variant \(variant ?? "nil")")
            XCTAssertEqual(
                ModelNames.getRequiredModelNames(for: .cohereTranscribe2Coreml, variant: variant),
                timestamps, "variant \(variant ?? "nil")")
        }
        // "base" drops only the head and its tokenizer, so it keeps the #1242 encoder and the
        // default decoder rather than the `pow` exports (#1272).
        let wordTimestampFiles: Set<String> = ["cohere_alignment_head.mlmodelc", "alignment_tokenizer.json"]
        for (repo, full) in [(Repo.cohereTranscribe2NanoCoreml, nano), (.cohereTranscribe2Coreml, timestamps)] {
            let base = ModelNames.getRequiredModelNames(for: repo, variant: "base")
            XCTAssertEqual(base, full.subtracting(wordTimestampFiles), "\(repo)")
            XCTAssertFalse(base.contains("cohere_encoder.mlmodelc"), "\(repo)")
            XCTAssertFalse(base.contains("cohere_decoder_cache_external_v3.mlmodelc"), "\(repo)")
        }
        // The 03-2026 repo has no heads and keeps its decoder variants.
        XCTAssertEqual(
            ModelNames.getRequiredModelNames(for: .cohereTranscribeCoreml, variant: nil),
            ModelNames.CohereTranscribe.requiredModels)
    }

    func testDecoderVariantDefaultsPerCheckpointAndStaticVariants() {
        // 2.0 repos default to v5, which takes the cross-attention K/V from cohere_cross_kv (#1237),
        // Nano to its INT8-weight copy (#1237); v4 is their `x * x` predecessor (#1242); 03-2026 keeps v3.
        XCTAssertEqual(CohereAsrConfig.Model.transcribe2Nano.defaultDecoderVariant, .v5Int8)
        XCTAssertEqual(CohereAsrConfig.Model.transcribe2.defaultDecoderVariant, .v5)
        XCTAssertEqual(CohereAsrConfig.Model.transcribeMarch2026.defaultDecoderVariant, .v3)
        XCTAssertEqual(CoherePipeline.DecoderVariant.v5.compiledFileName, "cohere_decoder_cache_external_v5.mlmodelc")
        XCTAssertEqual(
            CoherePipeline.DecoderVariant.v5Int8.compiledFileName, "cohere_decoder_cache_external_v5_int8.mlmodelc")
        XCTAssertTrue(CoherePipeline.DecoderVariant.v5Int8.usesStaticSelfMask)
        XCTAssertEqual(CoherePipeline.DecoderVariant.v4.compiledFileName, "cohere_decoder_cache_external_v4.mlmodelc")
        XCTAssertTrue(CoherePipeline.DecoderVariant.v5.usesStaticSelfMask)
        XCTAssertTrue(CoherePipeline.DecoderVariant.v4.usesStaticSelfMask)
        XCTAssertEqual(ModelNames.CohereTranscribe.encoderV3CompiledFile, "cohere_encoder_v3.mlmodelc")
        XCTAssertEqual(ModelNames.CohereTranscribe.crossKVCompiledFile, "cohere_cross_kv.mlmodelc")
    }

    func testOnlyV5TakesTheCrossAttentionKV() {
        let variants: [CoherePipeline.DecoderVariant] = [.v1, .v2, .v3, .v4, .v5, .v5Int8]
        XCTAssertEqual(variants.filter(\.takesCrossKV), [.v5, .v5Int8])
        XCTAssertEqual(
            CoherePipeline.crossKVNames(layers: 2), ["cross_k_0", "cross_v_0", "cross_k_1", "cross_v_1"])
    }

    func testWindowInputsWithoutCrossKVPassTheEncoderStates() throws {
        let hidden = try MLMultiArray(shape: [1, 438, 1024], dataType: .float16)
        let inputs = try CoherePipeline.windowInputs(encoderHidden: hidden, crossKV: nil, numLayers: 4)
        XCTAssertEqual(Array(inputs.keys), ["encoder_hidden_states"])
        XCTAssertTrue(inputs["encoder_hidden_states"]?.multiArrayValue === hidden)
    }

    // MARK: - Mask fill, logits copy and argmax helpers behind the decode loop

    func testIncrementalUnmaskMatchesTheMaskBuilderAtEveryStep() throws {
        for dtype in [MLMultiArrayDataType.float16, .float32] {
            let length = 12
            let live = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: length)], dataType: dtype)
            CoherePipeline.fill(live, range: 0..<length, with: CoherePipeline.maskedValue)
            for step in 0..<length {
                CoherePipeline.fill(live, range: step..<(step + 1), with: 0)
                let built = try CoherePipeline.buildSelfAttentionMask(
                    step: step, length: length, useStatic: true, dtype: dtype)
                for i in 0..<length {
                    XCTAssertEqual(live[i].floatValue, built[i].floatValue, "dtype \(dtype) step \(step) slot \(i)")
                }
            }
        }
        // An empty range is a no-op.
        let mask = try MLMultiArray(shape: [1, 1, 1, 4], dataType: .float32)
        CoherePipeline.zeroFill(mask)
        CoherePipeline.fill(mask, range: 2..<2, with: CoherePipeline.maskedValue)
        XCTAssertEqual((0..<4).map { mask[$0].floatValue }, [0, 0, 0, 0])
    }

    func testFloat16BitsRoundTrip() {
        XCTAssertEqual(CoherePipeline.float16Bits(0), 0)
        XCTAssertEqual(CoherePipeline.float16Bits(1.0), 0x3C00)
        XCTAssertEqual(CoherePipeline.float16Bits(-1.0e4), 0xF0E2)
    }

    func testCopyLogitsFloat32ReusesTheBufferAndWidensFloat16() throws {
        let values: [Float] = [-3.5, 0, 0.25, 7, -1.0e4]
        let f32 = try MLMultiArray(shape: [NSNumber(value: values.count)], dataType: .float32)
        let f16 = try MLMultiArray(shape: [NSNumber(value: values.count)], dataType: .float16)
        for (i, v) in values.enumerated() {
            f32[i] = NSNumber(value: v)
            f16[i] = NSNumber(value: v)
        }
        var out: [Float] = []
        CoherePipeline.copyLogitsFloat32(f32, into: &out)
        XCTAssertEqual(out, values)
        out.withUnsafeMutableBufferPointer { $0[0] = 99 }
        CoherePipeline.copyLogitsFloat32(f16, into: &out)
        XCTAssertEqual(out.count, values.count)
        for (o, v) in zip(out, values) { XCTAssertEqual(o, v, accuracy: 1e-3) }
    }

    func testArgmaxPointerAndArrayAgree() {
        let logits: [Float] = [0.5, 2, 2, -1, 1.5]
        XCTAssertEqual(CoherePipeline.argmax(logits), 1)
        logits.withUnsafeBufferPointer { buf in
            XCTAssertEqual(CoherePipeline.argmax(buf.baseAddress!, count: buf.count), 1)
        }
        XCTAssertEqual(CoherePipeline.argmax([]), 0)
    }

    func testRequiredModelsFollowDecoderVariant() {
        XCTAssertEqual(
            ModelNames.getRequiredModelNames(for: .cohereTranscribeCoreml, variant: nil),
            ModelNames.CohereTranscribe.requiredModels)
        XCTAssertEqual(
            ModelNames.getRequiredModelNames(for: .cohereTranscribeCoreml, variant: "v2"),
            ModelNames.CohereTranscribe.requiredModelsV2)
        XCTAssertEqual(
            ModelNames.getRequiredModelNames(for: .cohereTranscribeCoreml, variant: "v1"),
            ModelNames.CohereTranscribe.requiredModelsLegacy)
    }

    func testIOSurfaceCachesHaveExpectedShapeTypeAndPixelBuffer() throws {
        #if canImport(CoreVideo)
        let caches = try XCTUnwrap(
            CoherePipeline.makeIOSurfaceCaches(count: 4, kvHeads: 4, cacheLength: 256, headDim: 128, zero: true))
        XCTAssertEqual(caches.count, 4)
        for cache in caches {
            XCTAssertEqual(cache.shape.map(\.intValue), [1, 4, 256, 128])
            XCTAssertEqual(cache.dataType, .float16)
            let pixelBuffer = try XCTUnwrap(cache.pixelBuffer)
            // IOSurface-backed, so Core ML can use it as an output backing without a copy.
            XCTAssertNotNil(CVPixelBufferGetIOSurface(pixelBuffer))
            // 128 half floats per row is 256 bytes: no row padding, so the array is contiguous.
            XCTAssertEqual(cache.strides.map(\.intValue), [4 * 256 * 128, 256 * 128, 128, 1])
        }
        // `zero: true` really zeroes the bank (reading the pixel buffer here is fine for a test array).
        let probe = try XCTUnwrap(caches.first?.pixelBuffer)
        CVPixelBufferLockBaseAddress(probe, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(probe, .readOnly) }
        let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(probe))
        let bytes = CVPixelBufferGetBytesPerRow(probe) * CVPixelBufferGetHeight(probe)
        let buffer = UnsafeRawBufferPointer(start: base, count: bytes)
        XCTAssertEqual(bytes, 4 * 256 * 128 * 2)
        XCTAssertTrue(buffer.allSatisfy { $0 == 0 })
        #endif
    }
}
