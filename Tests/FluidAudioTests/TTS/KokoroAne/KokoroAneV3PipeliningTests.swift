#if TTS
@preconcurrency import CoreML
import Foundation
import XCTest

@testable import FluidAudio

/// The two-stage v3 pass: the value round trip between the stages (everywhere) and, with
/// `FLUIDAUDIO_RUN_KOKORO_V3=1`, that the pipelined text request renders what one pass at a time
/// renders (see `KokoroAneV3Tests` for the routing and cache knobs).
final class KokoroAneV3PipeliningTests: XCTestCase {

    private static var routing: KokoroAneComputeUnits {
        switch ProcessInfo.processInfo.environment["KOKORO_V3_TEST_UNITS"] {
        case "aneTailGpu": return .aneTailGpu
        case "aneTailCpu": return .aneTailCpu
        default: return .default
        }
    }

    // The encode stage hands the decode stage the fp16 `asr` as bits and the Prosody curves as floats;
    // rebuilt, they must be the arrays a single-threaded pass would have fed the models.
    func testFloat16BitsRoundTripBitForBit() throws {
        let values: [Float] = [0, -0, 1, -1, 0.1, 65504, 6.1e-5, 5.96e-8, 3.14159, -2.5e-3, 1e-7, 1024.5]
        let array = try KokoroAneV3Arrays.float16Array(shape: [1, 3, 4], from: values)
        let bits = KokoroAneV3Arrays.float16Bits(array)
        XCTAssertEqual(bits.count, 12)
        let rebuilt = try KokoroAneV3Arrays.float16Array(shape: [1, 3, 4], bits: bits)
        XCTAssertEqual(rebuilt.dataType, .float16)
        XCTAssertEqual(rebuilt.shape.map(\.intValue), [1, 3, 4])
        XCTAssertEqual(KokoroAneV3Arrays.float16Bits(rebuilt), bits)
        XCTAssertEqual(KokoroAneV3Arrays.readFloats(rebuilt), KokoroAneV3Arrays.readFloats(array))
        // Floats read from a Core ML fp32 output and converted to fp16 by the decode stage are the
        // same fp16 bits the single-threaded pass gets from converting the output directly.
        let output = try KokoroAneV3Arrays.float32Array(shape: [1, 12], from: values)
        let direct = try KokoroAneV3Arrays.float16Array(shape: [1, 12], from: output)
        let viaFloats = try KokoroAneV3Arrays.float16Array(shape: [1, 12], from: KokoroAneV3Arrays.readFloats(output))
        XCTAssertEqual(KokoroAneV3Arrays.float16Bits(direct), KokoroAneV3Arrays.float16Bits(viaFloats))
        // A non-fp16 source is converted.
        XCTAssertEqual(KokoroAneV3Arrays.float16Bits(output), bits)
    }

    func testPipelinedChunksMatchOnePassAtATime() async throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_KOKORO_V3"] == "1",
            "Explicitly enable the bounded real-model integration check")
        let directory = ProcessInfo.processInfo.environment["KOKORO_V3_TEST_CACHE"].map { URL(fileURLWithPath: $0) }
        let store = KokoroAneModelStore(directory: directory, computeUnits: Self.routing, version: .v3)
        let manager = KokoroAneManager(directory: directory, modelStore: store)
        try await manager.initialize()

        let paragraph = KokoroAneV3StreamTests.paragraph
        let phonemes = try await manager.phonemes(for: paragraph)
        let chunks = KokoroAneManager.chunks(
            of: phonemes, sources: nil, version: .v3, policy: .firstSentenceThenPacked,
            packCap: try await manager.packCap(speed: 1))
        XCTAssertGreaterThanOrEqual(chunks.count, 2)

        // Pipelined: chunk k+1 encodes while chunk k decodes.
        var pipelined: [KokoroAneSynthesisResult] = []
        for try await part in manager.synthesizeStreaming(text: paragraph) {
            pipelined.append(part)
        }
        XCTAssertEqual(pipelined.map(\.phonemes), chunks.map(\.phonemes))

        // One pass at a time, chunk by chunk, through the phoneme API: the same ids, voice row and
        // stages, with nothing else in flight.
        var sequential: [KokoroAneSynthesisResult] = []
        for (index, chunk) in chunks.enumerated() {
            let part = try await manager.synthesizeFromPhonemesDetailed(chunk.phonemes)
            sequential.append(index > 0 ? part.droppingLeadingSilence() : part)
        }

        var worst: Float = 0
        var signal: Double = 0
        var noise: Double = 0
        for (index, (fast, slow)) in zip(pipelined, sequential).enumerated() {
            XCTAssertEqual(fast.inputIds, slow.inputIds, "chunk \(index + 1)")
            XCTAssertEqual(fast.predictedDurations, slow.predictedDurations, "chunk \(index + 1)")
            XCTAssertEqual(fast.acousticFrames, slow.acousticFrames, "chunk \(index + 1)")
            XCTAssertEqual(fast.usedFastVocoder, slow.usedFastVocoder, "chunk \(index + 1)")
            XCTAssertEqual(fast.samples.count, slow.samples.count, "chunk \(index + 1)")
            guard fast.samples.count == slow.samples.count else { continue }
            for (a, b) in zip(fast.samples, slow.samples) {
                worst = max(worst, abs(a - b))
                signal += Double(b) * Double(b)
                noise += Double(a - b) * Double(a - b)
            }
        }
        let snr = noise > 0 ? 10 * log10(signal / noise) : .infinity
        print("KokoroAneV3PipeliningTests parity: max |diff| \(worst), SNR \(snr) dB over \(pipelined.count) chunks")
        // Same stages, same inputs: two passes over the same chunk differ by about 1e-3 on the fp16
        // stages (run to run), never by a shifted or missing frame.
        XCTAssertLessThan(worst, 0.01, "same chunks, same audio")
        XCTAssertGreaterThan(snr, 40, "pipelined audio against one pass at a time")

        // The one-shot API is the same pipelined pass, joined.
        let detailed = try await manager.synthesizeDetailed(text: paragraph)
        let joined = KokoroAneSynthesisResult.concatenating(pipelined)
        XCTAssertEqual(detailed.inputIds, joined.inputIds)
        XCTAssertEqual(detailed.predictedDurations, joined.predictedDurations)
        XCTAssertEqual(detailed.samples.count, joined.samples.count)

        // Leaving the stream after the first chunk cancels the chunk in flight and the encode
        // running ahead of it; the manager stays usable.
        var delivered = 0
        for try await _ in manager.synthesizeStreaming(text: paragraph) {
            delivered += 1
            break
        }
        XCTAssertEqual(delivered, 1)
        let after = try await manager.synthesizeDetailed(text: "Hello again.")
        XCTAssertGreaterThan(after.samples.count, 0)
        await manager.cleanup()
    }
}
#endif
