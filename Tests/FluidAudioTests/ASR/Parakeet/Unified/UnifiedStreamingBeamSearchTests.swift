import AVFoundation
import XCTest

@testable import FluidAudio

final class UnifiedStreamingBeamSearchTests: XCTestCase {
    // Uses the original public recording and its full pre-onset history. See
    // https://github.com/FluidInference/FluidAudio/issues/1194#issuecomment-7722245168
    func testBothSentenceOnsetsAcrossAppendsAndReset() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let wav = env["FLUIDAUDIO_1194_WAV"], let models = env["FLUIDAUDIO_LOCAL_TEST_MODELS"] else {
            throw XCTSkip("Set FLUIDAUDIO_1194_WAV and FLUIDAUDIO_LOCAL_TEST_MODELS")
        }
        let config = UnifiedConfig(leftFrames: 70, chunkFrames: 7, rightFrames: 7)
        let manager = StreamingUnifiedAsrManager(config: config, decoding: .beamSearch)
        try await manager.loadModels(from: URL(fileURLWithPath: models))
        let url = URL(fileURLWithPath: wav)
        let first = try await Self.stream(url, into: manager, appendFrames: 8_960)
        try await manager.reset()
        let second = try await Self.stream(url, into: manager, appendFrames: 20_000)
        XCTAssertEqual(first.map(\.tokenId), second.map(\.tokenId))
        XCTAssertEqual(first.map(\.startTime), second.map(\.startTime))
    }

    private static func stream(
        _ url: URL, into manager: isolated StreamingUnifiedAsrManager, appendFrames: AVAudioFrameCount
    )
        async throws -> [TokenTiming]
    {
        let file = try AVAudioFile(forReading: url)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: appendFrames))
        let limit = AVAudioFramePosition(2_508_800)
        var tokens: [TokenTiming] = []
        func words(_ text: String) -> String {
            text.lowercased().split { !$0.isLetter }.joined(separator: " ")
        }
        var checkedFirst = false
        while file.framePosition < limit {
            let count = min(appendFrames, AVAudioFrameCount(limit - file.framePosition))
            try file.read(into: buffer, frameCount: count)
            guard buffer.frameLength == count else {
                XCTFail("Input ended before the second onset. Use the original VoxPopuli 2018-09-11 WAV.")
                return tokens
            }
            try manager.appendAudio(buffer)
            try await manager.processBufferedAudio()
            tokens += manager.consumeTokenTimings()
            if !checkedFirst, file.framePosition >= 90 * 16_000 {
                let partial = words(manager.getPartialTranscript())
                XCTAssertTrue(partial.contains("greek people mr president i would like to use"), partial)
                checkedFirst = true
            }
        }
        let partial = words(manager.getPartialTranscript())
        XCTAssertTrue(partial.contains("why i think we need to be very constructive"), partial)
        let final = try await manager.finish()
        tokens += manager.consumeTokenTimings()
        let again = try await manager.finish()
        XCTAssertEqual(final, again)
        let finalDrain = manager.consumeTokenTimings()
        XCTAssertTrue(finalDrain.isEmpty)
        XCTAssertEqual(tokens.map(\.startTime), tokens.map(\.startTime).sorted())
        XCTAssertEqual(final, tokens.map(\.token).joined().trimmingCharacters(in: .whitespacesAndNewlines))
        return tokens
    }
}
