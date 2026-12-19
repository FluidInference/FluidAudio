import AVFoundation
import Foundation
import XCTest

@testable import FluidAudio

/// A recording keeps its final token wherever its length falls within the last 80 ms
/// encoder frame (#1269). The speech fixture is cut inside its trailing silence so that
/// its length mod 80 ms is 35, 65 and 75 ms; at 65 and 75 the "?" used to go missing.
///
/// Needs the Parakeet Unified models in the default model cache; skipped when they have
/// not been downloaded.
final class UnifiedFinalTokenTests: XCTestCase {

    private let config = UnifiedConfig()

    private var modelDirectory: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("FluidAudio/Models", isDirectory: true)
            .appendingPathComponent(config.family.repo.folderName, isDirectory: true)
    }

    private func requireModels(_ encoderFile: String) throws {
        let names = config.family
        for file in [encoderFile, names.decoderFile, names.jointDecisionFile, names.vocab] {
            guard FileManager.default.fileExists(atPath: modelDirectory.appendingPathComponent(file).path) else {
                throw XCTSkip("Parakeet Unified models are not downloaded (\(file))")
            }
        }
    }

    /// The fixture cut to whole encoder frames plus each remainder.
    private func clips(remaindersMs: [Int]) throws -> [[Float]] {
        let fixture = "02-release-readiness-19.8s"
        guard
            let url = Bundle.module.url(forResource: "Fixtures/\(fixture)", withExtension: "wav")
                ?? Bundle.module.url(forResource: fixture, withExtension: "wav")
        else {
            throw XCTSkip("fixture \(fixture).wav not bundled")
        }
        let samples = try AudioConverter().resampleAudioFile(url)
        let wholeFrames = (samples.count / config.frameSamples - 1) * config.frameSamples
        return remaindersMs.map { Array(samples.prefix(wholeFrames + $0 * config.sampleRate / 1000)) }
    }

    func testBatchKeepsTheFinalTokenAtEveryEndAlignment() async throws {
        try requireModels(config.family.offlineEncoderFile(precision: .int8))
        let manager = UnifiedAsrManager(config: config)
        try await manager.loadModels(from: modelDirectory)
        var texts: [String] = []
        for clip in try clips(remaindersMs: [35, 65, 75]) {
            texts.append(try await manager.transcribe(clip))
        }
        XCTAssertTrue(texts[0].hasSuffix("release?"), texts[0])
        XCTAssertEqual(texts[1], texts[0], "65 ms past the last whole frame")
        XCTAssertEqual(texts[2], texts[0], "75 ms past the last whole frame")
    }

    func testStreamingKeepsTheFinalTokenAtEveryEndAlignment() async throws {
        try requireModels(config.family.streamingEncoderFile(precision: .int8, contextSuffix: config.contextSuffix))
        let manager = StreamingUnifiedAsrManager(config: config)
        try await manager.loadModels(from: modelDirectory)
        var texts: [String] = []
        for clip in try clips(remaindersMs: [35, 65, 75]) {
            texts.append(try await Self.stream(clip, into: manager))
        }
        XCTAssertTrue(texts[0].hasSuffix("release?"), texts[0])
        XCTAssertEqual(texts[1], texts[0], "65 ms past the last whole frame")
        XCTAssertEqual(texts[2], texts[0], "75 ms past the last whole frame")
    }

    private static func stream(
        _ clip: [Float], into manager: isolated StreamingUnifiedAsrManager
    ) async throws -> String {
        try await manager.reset()
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(clip.count)))
        buffer.frameLength = AVAudioFrameCount(clip.count)
        let channel = try XCTUnwrap(buffer.floatChannelData?[0])
        clip.withUnsafeBufferPointer { channel.update(from: $0.baseAddress!, count: clip.count) }
        try manager.appendAudio(buffer)
        try await manager.processBufferedAudio()
        return try await manager.finish()
    }
}
