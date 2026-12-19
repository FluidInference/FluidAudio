import XCTest

@testable import FluidAudio

@available(macOS 14.0, iOS 17.0, *)
final class DiarizationFeaturesTests: XCTestCase {

    // MARK: - Without models

    private func window(chunks: Int = 1, embeddingsPerChunk: Int = 1, key: String = "k") -> DiarizationFeatures {
        let frames = 4
        let weights = Array(
            repeating: Array(repeating: [Float(1), 0, 0], count: frames), count: chunks)
        let embeddings = (0..<chunks).flatMap { chunk in
            (0..<embeddingsPerChunk).map { _ in
                TimedEmbedding(
                    chunkIndex: chunk, speakerIndex: 0, startFrame: 0, endFrame: frames - 1,
                    frameWeights: Array(repeating: 1, count: frames),
                    startTime: Double(chunk), endTime: Double(chunk) + 0.4,
                    embedding256: Array(repeating: Float(chunk), count: 256),
                    rho128: Array(repeating: Double(chunk), count: 128))
            }
        }
        return DiarizationFeatures(
            configurationKey: key,
            segmentation: SegmentationOutput(
                logProbs: [], speakerWeights: weights, numChunks: chunks, numFrames: frames,
                numSpeakers: 3, chunkOffsets: (0..<chunks).map(Double.init), frameDuration: 0.1),
            timedEmbeddings: embeddings)
    }

    func testRoundTripsThroughJSON() throws {
        let original = window(chunks: 2)
        let decoded = try JSONDecoder().decode(
            DiarizationFeatures.self, from: JSONEncoder().encode(original))

        XCTAssertEqual(decoded.configurationKey, original.configurationKey)
        XCTAssertEqual(decoded.segmentation.speakerWeights, original.segmentation.speakerWeights)
        XCTAssertEqual(decoded.segmentation.chunkOffsets, original.segmentation.chunkOffsets)
        XCTAssertEqual(decoded.timedEmbeddings.map(\.rho128), original.timedEmbeddings.map(\.rho128))
        XCTAssertEqual(decoded.timedEmbeddings.map(\.startTime), original.timedEmbeddings.map(\.startTime))
    }

    func testStoresOnlyWhatClusteringReads() throws {
        let original = window(chunks: 1)
        let full = SegmentationOutput(
            logProbs: [Array(repeating: Array(repeating: -1, count: 3), count: original.segmentation.numFrames)],
            speakerWeights: original.segmentation.speakerWeights, numChunks: 1,
            numFrames: original.segmentation.numFrames, numSpeakers: original.segmentation.numSpeakers,
            chunkOffsets: original.segmentation.chunkOffsets, frameDuration: original.segmentation.frameDuration)
        let features = DiarizationFeatures(
            configurationKey: original.configurationKey, segmentation: full, timedEmbeddings: original.timedEmbeddings)
        let json = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(features)) as? [String: Any])
        let segmentation = try XCTUnwrap(json["segmentation"] as? [String: Any])
        XCTAssertEqual((segmentation["logProbs"] as? [Any])?.count, 0)
        let embeddings = try XCTUnwrap(json["timedEmbeddings"] as? [[String: Any]])
        XCTAssertNil(embeddings.first?["frameWeights"])
    }

    func testConcatenatesStoredAndFreshWindows() throws {
        let fresh = window(chunks: 1)
        let withLogProbs = DiarizationFeatures(
            configurationKey: fresh.configurationKey,
            segmentation: SegmentationOutput(
                logProbs: [Array(repeating: Array(repeating: -1, count: 3), count: fresh.segmentation.numFrames)],
                speakerWeights: fresh.segmentation.speakerWeights, numChunks: 1,
                numFrames: fresh.segmentation.numFrames, numSpeakers: fresh.segmentation.numSpeakers,
                chunkOffsets: fresh.segmentation.chunkOffsets, frameDuration: fresh.segmentation.frameDuration),
            timedEmbeddings: fresh.timedEmbeddings)
        let stored = try JSONDecoder().decode(DiarizationFeatures.self, from: JSONEncoder().encode(withLogProbs))

        let joined = try DiarizationFeatures.concatenating([stored, withLogProbs], startTimes: [0, 10])
        XCTAssertEqual(joined.windowCount, 2)
        XCTAssertTrue(joined.segmentation.logProbs.isEmpty)
    }

    func testDecodingRejectsAnotherFormatVersionFirst() throws {
        let json: [String: Any] = ["formatVersion": DiarizationFeatures.currentFormatVersion + 1]
        let data = try JSONSerialization.data(withJSONObject: json)
        XCTAssertThrowsError(try JSONDecoder().decode(DiarizationFeatures.self, from: data)) { error in
            guard case DecodingError.dataCorrupted(let context) = error else {
                return XCTFail("expected dataCorrupted, got \(error)")
            }
            XCTAssertTrue(context.debugDescription.contains("Unsupported"))
        }
    }

    func testDecodingRejectsDamagedData() throws {
        var json = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(window())) as? [String: Any])
        var embeddings = try XCTUnwrap(json["timedEmbeddings"] as? [[String: Any]])
        embeddings[0]["rho128"] = [1.0, 2.0]
        json["timedEmbeddings"] = embeddings
        let damaged = try JSONSerialization.data(withJSONObject: json)

        XCTAssertThrowsError(try JSONDecoder().decode(DiarizationFeatures.self, from: damaged))
    }

    func testConcatenatingShiftsTimesAndRenumbersChunks() throws {
        let joined = try DiarizationFeatures.concatenating(
            [window(chunks: 2), window(chunks: 1)], startTimes: [0, 30])

        XCTAssertEqual(joined.windowCount, 3)
        XCTAssertEqual(joined.segmentation.chunkOffsets, [0, 1, 30])
        XCTAssertEqual(joined.timedEmbeddings.map(\.chunkIndex), [0, 1, 2])
        XCTAssertEqual(joined.timedEmbeddings.map(\.startTime), [0, 1, 30])
        XCTAssertEqual(joined.timedEmbeddings.map(\.endTime), [0.4, 1.4, 30.4])
    }

    func testConcatenatingRefusesMixedSettingsAndUnorderedStarts() {
        XCTAssertThrowsError(
            try DiarizationFeatures.concatenating([window(key: "a"), window(key: "b")], startTimes: [0, 10]))
        XCTAssertThrowsError(try DiarizationFeatures.concatenating([window(), window()], startTimes: [10, 10]))
        XCTAssertThrowsError(try DiarizationFeatures.concatenating([window(), window()], startTimes: [0]))
        XCTAssertThrowsError(try DiarizationFeatures.concatenating([], startTimes: []))
    }

    func testConfigurationKeyFollowsFeatureSettingsOnly() {
        let base = OfflineDiarizerConfig.default
        var clustering = base
        clustering.clustering.threshold += 0.1
        var onset = base
        onset.segmentation.speechOnsetThreshold += 0.1
        var overlap = base
        overlap.embedding.excludeOverlap.toggle()
        var ratio = base
        ratio.embedding.minActiveRatio = 0.05

        XCTAssertEqual(
            DiarizationFeatures.configurationKey(for: base), DiarizationFeatures.configurationKey(for: clustering))
        XCTAssertEqual(
            DiarizationFeatures.configurationKey(for: base), DiarizationFeatures.configurationKey(for: onset),
            "the powerset segmentation ignores the onset threshold")
        XCTAssertNotEqual(
            DiarizationFeatures.configurationKey(for: base), DiarizationFeatures.configurationKey(for: overlap))
        XCTAssertNotEqual(
            DiarizationFeatures.configurationKey(for: base), DiarizationFeatures.configurationKey(for: ratio),
            "the ratio decides which embeddings exist")
        XCTAssertFalse(
            DiarizationFeatures.configurationKey(for: base).contains("minActiveRatio"),
            "left out at 0.2, so keys stored before it was configurable still match")
        XCTAssertTrue(
            DiarizationFeatures.configurationKey(for: base).contains(ModelNames.OfflineDiarizer.embeddingPath))
    }

    // MARK: - With models

    private func requireOfflineDiarizerModels() throws {
        let repoDir = OfflineDiarizerModels.defaultModelsDirectory()
            .appendingPathComponent(Repo.diarizer.folderName, isDirectory: true)
        let allPresent = ModelNames.OfflineDiarizer.requiredModels.allSatisfy {
            FileManager.default.fileExists(atPath: repoDir.appendingPathComponent($0).path)
        }
        guard allPresent else {
            throw XCTSkip("Offline diarizer models not available")
        }
    }

    /// About 21 s: the fixture three times over, so two whole windows fit.
    private func longFixture() throws -> [Float] {
        let audio = try DiarizationTestFixtures.fixtureAudio(sampleRate: 16_000)
        return audio + audio + audio
    }

    func testPrepareWindowMatchesTheFirstChunkOfPrepare() async throws {
        try requireOfflineDiarizerModels()
        let manager = OfflineDiarizerManager()
        let audio = Array(try longFixture().prefix(OfflineDiarizerConfig.default.samplesPerWindow))

        let windowed = try await manager.prepareWindow(audio: audio)
        let whole = try await manager.prepare(audio: audio)

        XCTAssertEqual(windowed.windowCount, 1)
        XCTAssertEqual(windowed.segmentation.speakerWeights[0], whole.segmentation.speakerWeights[0])
        let wholeFirst = whole.timedEmbeddings.filter { $0.chunkIndex == 0 }
        XCTAssertFalse(windowed.timedEmbeddings.isEmpty)
        XCTAssertEqual(windowed.timedEmbeddings.map(\.speakerIndex), wholeFirst.map(\.speakerIndex))
        for (lhs, rhs) in zip(windowed.timedEmbeddings, wholeFirst) {
            for (a, b) in zip(lhs.rho128, rhs.rho128) {
                XCTAssertEqual(a, b, accuracy: 1e-3)
            }
        }
    }

    func testShortWindowKeepsNoSpeechInPadding() async throws {
        try requireOfflineDiarizerModels()
        let manager = OfflineDiarizerManager()
        let audio = Array(try longFixture().prefix(4 * 16_000))

        let features = try await manager.prepareWindow(audio: audio)
        let s = features.segmentation

        for (index, frame) in s.speakerWeights[0].enumerated() where Double(index + 1) * s.frameDuration > 4 {
            XCTAssertEqual(frame, [Float](repeating: 0, count: s.numSpeakers), "frame \(index)")
        }
        for embedding in features.timedEmbeddings {
            XCTAssertLessThanOrEqual(embedding.endTime, 4 + s.frameDuration)
        }
    }

    func testStoredWindowsClusterLikeFreshOnes() async throws {
        try requireOfflineDiarizerModels()
        let manager = OfflineDiarizerManager()
        let audio = try longFixture()
        let window = OfflineDiarizerConfig.default.samplesPerWindow
        let starts = [0, window / 2, audio.count - window]

        var fresh: [DiarizationFeatures] = []
        for start in starts {
            fresh.append(try await manager.prepareWindow(audio: Array(audio[start..<start + window])))
        }
        let stored = try fresh.map {
            try PropertyListDecoder().decode(DiarizationFeatures.self, from: PropertyListEncoder().encode($0))
        }
        let times = starts.map { Double($0) / 16_000 }
        let source = ArrayAudioSampleSource(samples: audio)

        let fromFresh = try manager.cluster(
            PreparedDiarization(features: try .concatenating(fresh, startTimes: times), audioSource: source))
        let fromStored = try manager.cluster(
            PreparedDiarization(features: try .concatenating(stored, startTimes: times), audioSource: source))

        XCTAssertFalse(fromFresh.segments.isEmpty)
        XCTAssertEqual(fromFresh.segments.map(\.speakerId), fromStored.segments.map(\.speakerId))
        XCTAssertEqual(fromFresh.segments.map(\.startTimeSeconds), fromStored.segments.map(\.startTimeSeconds))
        XCTAssertEqual(fromFresh.segments.map(\.endTimeSeconds), fromStored.segments.map(\.endTimeSeconds))
        XCTAssertLessThanOrEqual(
            try XCTUnwrap(fromFresh.segments.map(\.endTimeSeconds).max()), Float(audio.count) / 16_000 + 0.1)
        XCTAssertGreaterThan(try XCTUnwrap(fromFresh.segments.map(\.endTimeSeconds).max()), Float(times[2]))
    }

    func testStoredFeaturesFromPrepareClusterIdentically() async throws {
        try requireOfflineDiarizerModels()
        let manager = OfflineDiarizerManager()
        let audio = try longFixture()

        let prepared = try await manager.prepare(audio: audio)
        let stored = try JSONDecoder().decode(
            DiarizationFeatures.self, from: JSONEncoder().encode(prepared.features))
        let original = try manager.cluster(prepared)
        let rebuilt = try manager.cluster(
            PreparedDiarization(features: stored, audioSource: ArrayAudioSampleSource(samples: audio)))

        XCTAssertEqual(original.segments.map(\.speakerId), rebuilt.segments.map(\.speakerId))
        XCTAssertEqual(original.segments.map(\.startTimeSeconds), rebuilt.segments.map(\.startTimeSeconds))
        XCTAssertEqual(original.segments.map(\.endTimeSeconds), rebuilt.segments.map(\.endTimeSeconds))
        XCTAssertEqual(original.segments.map(\.embedding), rebuilt.segments.map(\.embedding))
    }

    func testClusterRefusesFeaturesFromOtherSettings() async throws {
        try requireOfflineDiarizerModels()
        var other = OfflineDiarizerConfig.default
        other.embedding.excludeOverlap.toggle()
        let preparer = OfflineDiarizerManager(config: other)
        let clusterer = OfflineDiarizerManager()
        try await clusterer.prepareModels()
        let audio = Array(try longFixture().prefix(16_000 * 10))

        let features = try await preparer.prepareWindow(audio: audio)

        XCTAssertThrowsError(
            try clusterer.cluster(
                PreparedDiarization(features: features, audioSource: ArrayAudioSampleSource(samples: audio))))
    }
}
