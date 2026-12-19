import Testing

@testable import FluidAudio

/// The valid mel length reported to the Parakeet Unified encoder, which sets how many
/// encoder frames (8 mel frames each) the RNNT decodes.
struct UnifiedMelLengthTests {

    private let hop = 160
    private let totalFrames = 15 * 16_000 / 160 + 1  // offline 15 s window

    private func encoderFrames(_ melFrames: Int) -> Int { (melFrames + 7) / 8 }

    @Test
    func midStreamWindowsKeepFloorLength() {
        let frames = UnifiedMelExtractor.validFrameCount(
            validCount: 51 * 1280, hopLength: hop, totalFrames: totalFrames, endsAudio: false)
        #expect(frames == 408)
    }

    @Test
    func recordingEndingOnAnEncoderFrameKeepsItsLastFrame() {
        // 4.08 s = exactly 51 encoder frames. The last word's tokens are emitted at
        // frame 51, which floor(L / hop) = 408 mel frames (51 encoder frames) cuts off.
        let frames = UnifiedMelExtractor.validFrameCount(
            validCount: 51 * 1280, hopLength: hop, totalFrames: totalFrames, endsAudio: true)
        #expect(frames == 409)
        #expect(encoderFrames(frames) == 52)
    }

    @Test
    func everyEndAlignmentGetsTheSameEncoderLength() {
        // Within one 80 ms encoder frame, the end of the recording always yields
        // ceil(samples / 1280) + (an extra frame only at the boundary).
        for extra in stride(from: 0, to: 1280, by: 160) {
            let frames = UnifiedMelExtractor.validFrameCount(
                validCount: 51 * 1280 + extra, hopLength: hop, totalFrames: totalFrames, endsAudio: true)
            #expect(encoderFrames(frames) == 52)
        }
    }

    @Test
    func theLastEncoderFrameNeverGetsSevenOrEightMelFrames() {
        // #1269: with 7 or 8 valid mel frames in the last encoder frame (a recording whose
        // length mod 80 ms is 60 ms or more), the RNNT dropped the final token.
        let counts = stride(from: 0, to: 1280, by: 160).map { extra in
            UnifiedMelExtractor.validFrameCount(
                validCount: 51 * 1280 + extra, hopLength: hop, totalFrames: totalFrames, endsAudio: true)
        }
        #expect(counts == [409, 410, 411, 412, 413, 414, 414, 414])
    }

    @Test
    func lengthIsCappedAtTheWindow() {
        let frames = UnifiedMelExtractor.validFrameCount(
            validCount: 15 * 16_000, hopLength: hop, totalFrames: totalFrames, endsAudio: true)
        #expect(frames == totalFrames)
    }

    @Test
    func emptyWindowHasNoFrames() {
        let frames = UnifiedMelExtractor.validFrameCount(
            validCount: 0, hopLength: hop, totalFrames: totalFrames, endsAudio: true)
        #expect(frames == 0)
    }
}
