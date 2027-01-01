import Accelerate
import Foundation

/// Kaldi log-mel filterbank: 25 ms povey window, 10 ms hop, 80 bins over 20–7600 Hz, edges reflected, no dither.
struct TinyAsrFeatures {
    private static let frameLength = 400
    private static let fftLength = 512
    private static let preemphasis: Float = 0.97

    private let window: [Float]
    private let filters: [(start: Int, weights: [Float])]
    private let fft: vDSP.FFT<DSPSplitComplex>

    init() throws {
        guard let fft = vDSP.FFT(log2n: 9, radix: .radix2, ofType: DSPSplitComplex.self) else {
            throw ASRError.processingFailed("TinyASR could not create its FFT")
        }
        self.fft = fft
        window = (0..<Self.frameLength).map { n in
            let phase = 2 * Double.pi * Double(n) / Double(Self.frameLength - 1)
            return Float(pow(0.5 - 0.5 * cos(phase), 0.85))
        }
        filters = Self.melFilters()
    }

    /// Number of frames for `sampleCount` samples.
    static func frameCount(sampleCount: Int) -> Int {
        (sampleCount + TinyAsrConfig.hopLength / 2) / TinyAsrConfig.hopLength
    }

    /// Row-major `[frames, 80]` features of samples in [-1, 1].
    func extract(_ samples: [Float]) -> [Float] {
        let frames = Self.frameCount(sampleCount: samples.count)
        let bins = TinyAsrConfig.melBins
        var output = [Float](repeating: 0, count: frames * bins)
        var frame = [Float](repeating: 0, count: Self.fftLength)
        var power = [Float](repeating: 0, count: Self.fftLength / 2)
        for index in 0..<frames {
            fill(&frame, from: samples, frameIndex: index)
            powerSpectrum(of: frame, into: &power)
            for (bin, filter) in filters.enumerated() {
                let energy = vDSP.dot(filter.weights, power[filter.start..<filter.start + filter.weights.count])
                output[index * bins + bin] = log(max(energy, Float.ulpOfOne))
            }
        }
        return output
    }

    /// One windowed frame with its mean removed and pre-emphasis applied, zero-padded to the FFT length.
    private func fill(_ frame: inout [Float], from samples: [Float], frameIndex: Int) {
        let length = Self.frameLength
        let hop = TinyAsrConfig.hopLength
        let start = frameIndex * hop + hop / 2 - length / 2
        for n in 0..<length {
            frame[n] = samples[Self.reflected(start + n, count: samples.count)]
        }
        let mean = vDSP.mean(frame[0..<length])
        for n in 0..<length { frame[n] -= mean }
        for n in stride(from: length - 1, to: 0, by: -1) { frame[n] -= Self.preemphasis * frame[n - 1] }
        frame[0] -= Self.preemphasis * frame[0]
        for n in 0..<length { frame[n] *= window[n] }
    }

    /// Sample index mirrored back into range, the edge sample included.
    private static func reflected(_ index: Int, count: Int) -> Int {
        var index = index
        while index < 0 || index >= count {
            index = index < 0 ? -index - 1 : 2 * count - 1 - index
        }
        return index
    }

    private func powerSpectrum(of frame: [Float], into power: inout [Float]) {
        let half = Self.fftLength / 2
        var real = [Float](repeating: 0, count: half)
        var imaginary = [Float](repeating: 0, count: half)
        real.withUnsafeMutableBufferPointer { realBuffer in
            imaginary.withUnsafeMutableBufferPointer { imaginaryBuffer in
                guard let realBase = realBuffer.baseAddress, let imaginaryBase = imaginaryBuffer.baseAddress
                else { return }
                var split = DSPSplitComplex(realp: realBase, imagp: imaginaryBase)
                frame.withUnsafeBytes { raw in
                    vDSP.convert(
                        interleavedComplexVector: Array(raw.bindMemory(to: DSPComplex.self)),
                        toSplitComplexVector: &split)
                }
                fft.forward(input: split, output: &split)
                // The first imaginary slot carries the Nyquist term, which no filter uses.
                split.imagp[0] = 0
                vDSP.squareMagnitudes(split, result: &power)
            }
        }
        // vDSP's real FFT is scaled by two, so its power is scaled by four.
        vDSP.multiply(0.25, power, result: &power)
    }

    /// Triangular filters, linear on the mel scale.
    private static func melFilters() -> [(start: Int, weights: [Float])] {
        func mel(_ hertz: Double) -> Double { 1127 * log(1 + hertz / 700) }
        let binWidth = Double(TinyAsrConfig.sampleRate) / Double(fftLength)
        let low = mel(20)
        let step = (mel(7600) - low) / Double(TinyAsrConfig.melBins + 1)
        return (0..<TinyAsrConfig.melBins).map { bin in
            let left = low + Double(bin) * step
            let center = left + step
            let right = center + step
            var start = 0
            var weights: [Float] = []
            for index in 0..<fftLength / 2 {
                let value = mel(binWidth * Double(index))
                guard value > left, value < right else { continue }
                if weights.isEmpty { start = index }
                weights.append(Float(value <= center ? (value - left) / step : (right - value) / step))
            }
            return (start, weights)
        }
    }
}
