import CoreML
import XCTest

@testable import FluidAudio

/// On `.cpuOnly` the Paraformer preprocessor returned different features for the same waveform
/// on consecutive calls (M4 Pro, macOS 15.8.1), so transcripts changed between runs. Issue #1273.
final class ParaformerPreprocessorComputeUnitsTests: XCTestCase {

    private func cachedModelsDirectory() throws -> URL {
        let directory = MLModelConfigurationUtils.defaultModelsDirectory(for: .paraformerLargeZh)
        guard ParaformerModels.modelsExist(at: directory) else {
            throw XCTSkip("Paraformer models not cached at \(directory.path)")
        }
        return directory
    }

    private func fixtureSamples() throws -> [Float] {
        let name = "03-diff-explanation-16.9s.wav"
        guard
            let url = Bundle.module.url(forResource: "Fixtures/\(name)", withExtension: nil)
                ?? Bundle.module.url(forResource: name, withExtension: nil)
        else {
            throw XCTSkip("fixture \(name) missing from test bundle")
        }
        return try AudioConverter(sampleRate: Double(ParaformerConfig.sampleRate)).resampleAudioFile(url)
    }

    private func features(_ model: MLModel, _ samples: [Float]) throws -> [Float] {
        let wav = try MLMultiArray(shape: [1, NSNumber(value: samples.count)], dataType: .float32)
        let p = wav.dataPointer.assumingMemoryBound(to: Float32.self)
        for i in 0..<samples.count { p[i] = samples[i] * 32768 }
        let input = try MLDictionaryFeatureProvider(dictionary: ["waveform": MLFeatureValue(multiArray: wav)])
        guard let out = try model.prediction(from: input).featureValue(for: "features")?.multiArrayValue else {
            XCTFail("preprocessor returned no features")
            return []
        }
        return (0..<out.count).map { out[$0].floatValue }
    }

    func testDefaultPreprocessorComputeUnitsFollowThePlatform() {
        // The GPU only on macOS: an iOS app in the background may not use it.
        #if os(macOS)
        XCTAssertEqual(ParaformerModels.defaultPreprocessorComputeUnits, .cpuAndGPU)
        #else
        XCTAssertEqual(ParaformerModels.defaultPreprocessorComputeUnits, .cpuOnly)
        #endif
    }

    func testLoadUsesTheDefaultPreprocessorComputeUnits() throws {
        let models = try ParaformerModels.load(from: try cachedModelsDirectory())
        XCTAssertEqual(
            models.preprocessor.configuration.computeUnits, ParaformerModels.defaultPreprocessorComputeUnits)
    }

    func testPreprocessorComputeUnitsCanBeOverridden() throws {
        let models = try ParaformerModels.load(from: try cachedModelsDirectory(), preprocessorComputeUnits: .cpuOnly)
        XCTAssertEqual(models.preprocessor.configuration.computeUnits, .cpuOnly)
    }

    func testManagerLoadPassesPreprocessorComputeUnitsThrough() async throws {
        _ = try cachedModelsDirectory()
        let manager = try await ParaformerManager.load(preprocessorComputeUnits: .cpuOnly)
        let models = await manager.models
        XCTAssertEqual(models.preprocessor.configuration.computeUnits, .cpuOnly)
    }

    func testDefaultPreprocessorIsDeterministic() throws {
        let models = try ParaformerModels.load(from: try cachedModelsDirectory())
        let samples = try fixtureSamples()
        let first = try features(models.preprocessor, samples)
        let second = try features(models.preprocessor, samples)
        XCTAssertFalse(first.isEmpty)
        XCTAssertEqual(first, second)
    }
}
