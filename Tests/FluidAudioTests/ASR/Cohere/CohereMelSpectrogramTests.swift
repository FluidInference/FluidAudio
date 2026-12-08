import Foundation
import XCTest

@testable import FluidAudio

final class CohereMelSpectrogramTests: XCTestCase {

    /// Values the scalar front end (pre-vDSP) produced for this fixture; the
    /// Accelerate path must reproduce them to float rounding.
    func testMatchesTheScalarFrontEndOnRealSpeech() throws {
        guard let url = Bundle.module.url(forResource: "Fixtures/03-diff-explanation-16.9s.wav", withExtension: nil)
        else {
            XCTFail("fixture missing")
            return
        }
        let samples = try AudioConverter().resampleAudioFile(path: url.path)
        XCTAssertEqual(samples.count, 270_997)
        let out = CohereMelSpectrogram().compute(audio: samples)

        XCTAssertEqual(out.mel.count, 128)
        XCTAssertEqual(out.validFrames, 1693)
        XCTAssertEqual(out.mel[0].count, 1694)
        let golden: [(mel: Int, frame: Int, value: Float)] = [
            (0, 0, -0.415419), (0, 500, -1.760977), (17, 123, -0.962287),
            (64, 1000, -0.802913), (100, 1234, 0.008557), (127, 1692, -0.828006),
        ]
        for g in golden {
            XCTAssertEqual(out.mel[g.mel][g.frame], g.value, accuracy: 1e-4, "mel[\(g.mel)][\(g.frame)]")
        }
        // Whole-matrix checksum against the scalar implementation.
        let absSum = out.mel.map { $0.prefix(out.validFrames).reduce(0) { $0 + abs($1) } }.reduce(0, +)
        XCTAssertEqual(absSum, 180_922.06, accuracy: 2.0)
        // Per-feature CMVN leaves a zero mean over the valid frames, and the
        // padding frame after them is zero.
        for m in 0..<128 {
            let valid = out.mel[m].prefix(out.validFrames)
            XCTAssertLessThan(abs(valid.reduce(0, +) / Float(valid.count)), 1e-4, "bin \(m)")
            XCTAssertEqual(out.mel[m][out.validFrames], 0)
        }
    }

    func testDigitalSilenceStaysFinite() {
        let out = CohereMelSpectrogram().compute(audio: [Float](repeating: 0, count: 16_000))
        XCTAssertEqual(out.mel.count, 128)
        XCTAssertEqual(out.validFrames, 100)
        XCTAssertTrue(out.mel.allSatisfy { $0.allSatisfy(\.isFinite) })
    }
}
