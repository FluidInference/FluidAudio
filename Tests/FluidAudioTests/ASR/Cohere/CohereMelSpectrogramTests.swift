import Foundation
import XCTest

@testable import FluidAudio

final class CohereMelSpectrogramTests: XCTestCase {

    func testComputeProducesExpectedShapeAndNormalizedStats() {
        let mel = CohereMelSpectrogram()
        let sr = 16_000
        // 2 seconds of multi-tone signal
        var audio = [Float](repeating: 0, count: 2 * sr)
        for i in 0..<audio.count {
            let t = Float(i) / Float(sr)
            audio[i] = 0.4 * sin(2 * .pi * 440 * t) + 0.25 * sin(2 * .pi * 1320 * t)
        }

        let out = mel.compute(audio: audio)
        XCTAssertEqual(out.mel.count, 128)
        XCTAssertEqual(out.validFrames, 200)
        XCTAssertGreaterThanOrEqual(out.mel[0].count, out.validFrames)

        // Valid frames are per-feature CMVN normalized (mean ~ 0), trailing frames are zero.
        for m in 0..<128 {
            let valid = out.mel[m].prefix(out.validFrames)
            let mean = valid.reduce(0, +) / Float(valid.count)
            XCTAssertTrue(mean.isFinite)
            XCTAssertLessThan(abs(mean), 1e-4, "Bin \(m) mean should be ~0 after CMVN")
            for f in out.validFrames..<out.mel[m].count {
                XCTAssertEqual(out.mel[m][f], 0, "Trailing frame \(f) in bin \(m) should be zero")
            }
        }
    }

    func testComputeHandlesSilenceWithoutNaN() {
        let mel = CohereMelSpectrogram()
        let audio = [Float](repeating: 0, count: 16_000)
        let out = mel.compute(audio: audio)
        XCTAssertEqual(out.mel.count, 128)
        for row in out.mel {
            for v in row {
                XCTAssertTrue(v.isFinite)
            }
        }
    }
}
