import XCTest

@testable import FluidAudio

/// `PldaRho.mlmodelc` already returns `rho = X * sqrt(phi)` (its description:
/// "features scaled by sqrt(phi) for VBx clustering"; its final op:
/// `rho = mul(x = features, y = sqrt_phi)`). VBx must apply that scale once.
@available(macOS 14.0, iOS 17.0, *)
final class VBxRhoScalingTests: XCTestCase {

    /// X = [[2, -0.1], [1.5, 0.2], [-1, 2], [-1.5, 1.2]], Phi = [4, 0.25],
    /// AHC init [0, 0, 1, 1] with smoothing 7, Fa = 0.07, Fb = 0.8.
    /// Expected values are pyannote's `utils/vbx.py` `VBx(X, Phi, ...)`
    /// (equations 16-18, 23, 25) evaluated independently in double precision.
    func testModelRhoIsScaledExactlyOnce() throws {
        let result = try VBxClustering.runVBx(
            scaledRho: [4, -0.05, 3, 0.1, -2, 1, -3, 0.6],
            frameCount: 4,
            dimension: 2,
            phi: [4, 0.25],
            initialGamma: [1, 0, 1, 0, 0, 1, 0, 1],
            speakerCount: 2,
            maxIterations: 20,
            epsilon: 1e-4,
            Fa: 0.07,
            Fb: 0.8,
            initSmoothing: 7
        )

        let expectedGamma = [
            0.5027336043, 0.4972663957, 0.5027260691, 0.4972739309,
            0.5026900978, 0.4973099022, 0.5026763106, 0.4973236894,
        ]
        XCTAssertEqual(result.gamma.count, expectedGamma.count)
        for (actual, expected) in zip(result.gamma, expectedGamma) {
            XCTAssertEqual(actual, expected, accuracy: 1e-6)
        }
        XCTAssertEqual(result.pi[0], 0.5027065204, accuracy: 1e-6)
        XCTAssertEqual(result.elbos.count, 4)
        XCTAssertEqual(try XCTUnwrap(result.elbos.last), -1.4904150047, accuracy: 1e-6)
    }
}
