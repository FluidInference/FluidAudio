import XCTest

@testable import FluidAudio

@available(macOS 14.0, iOS 17.0, *)
final class OfflineDiarizerTwoPhaseTests: XCTestCase {
    func testProcessMatchesPrepareThenCluster() async throws {
        try requireOfflineDiarizerModels()

        let manager = OfflineDiarizerManager()
        let audio = try DiarizationTestFixtures.fixtureAudio(sampleRate: 16_000)

        let prepared = try await manager.prepare(audio: audio)
        let twoPhase = try manager.cluster(prepared)
        let singleCall = try await manager.process(audio: audio)

        assertBitIdentical(singleCall, twoPhase, context: "process vs prepare+cluster")
    }

    func testClusterIsDeterministicAcrossRepeatedCalls() async throws {
        try requireOfflineDiarizerModels()

        let manager = OfflineDiarizerManager()
        let audio = try DiarizationTestFixtures.fixtureAudio(sampleRate: 16_000)

        let prepared = try await manager.prepare(audio: audio)
        let first = try manager.cluster(prepared)

        for run in 2...3 {
            let repeated = try manager.cluster(prepared)
            assertBitIdentical(first, repeated, context: "cluster call #\(run)")
        }
    }

    func testPldaRhoMatchesPreparedRowsAcrossBatchBoundary() async throws {
        try requireOfflineDiarizerModels()
        let models = try await OfflineDiarizerModels.load()
        let manager = OfflineDiarizerManager()
        manager.initialize(models: models)

        let url = try XCTUnwrap(
            Bundle.module.url(forResource: "Fixtures/01-validation-request-21.4s", withExtension: "wav"))
        let audio = try AudioConverter(sampleRate: 16_000).resampleAudioFile(url)
        let prepared = try await manager.prepare(audio: audio)
        let embeddings = prepared.features.timedEmbeddings
        guard embeddings.count > 1 else { return XCTFail("Expected multiple speech embeddings") }

        // #1304: one warmup row, a full batch of 32, then a partial batch of 3.
        let rows = (0..<35).map { embeddings[$0 % embeddings.count] }
        let transform = PLDATransform(pldaRhoModel: models.pldaRhoModel, psi: models.pldaPsi)
        let rho = try await transform.transform(rows.map(\.embedding256))

        XCTAssertEqual(rho.count, rows.count)
        for (actual, row) in zip(rho, rows) {
            XCTAssertEqual(actual.count, 128)
            XCTAssertGreaterThan(transform.score(actual, row.rho128), 0.9999)
        }
    }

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

    /// Asserts two diarization results are bit-identical in every deterministic field.
    ///
    /// Excluded by design: `TimedSpeakerSegment.id` (a fresh `UUID` per value) and
    /// `timings` (wall-clock measurements).
    private func assertBitIdentical(
        _ lhs: DiarizationResult,
        _ rhs: DiarizationResult,
        context: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(
            lhs.segments.count, rhs.segments.count,
            "[\(context)] segment count", file: file, line: line)

        for (index, (lhsSegment, rhsSegment)) in zip(lhs.segments, rhs.segments).enumerated() {
            XCTAssertEqual(
                lhsSegment.speakerId, rhsSegment.speakerId,
                "[\(context)] segments[\(index)].speakerId", file: file, line: line)
            XCTAssertEqual(
                lhsSegment.startTimeSeconds, rhsSegment.startTimeSeconds,
                "[\(context)] segments[\(index)].startTimeSeconds", file: file, line: line)
            XCTAssertEqual(
                lhsSegment.endTimeSeconds, rhsSegment.endTimeSeconds,
                "[\(context)] segments[\(index)].endTimeSeconds", file: file, line: line)
            XCTAssertEqual(
                lhsSegment.qualityScore, rhsSegment.qualityScore,
                "[\(context)] segments[\(index)].qualityScore", file: file, line: line)
            XCTAssertEqual(
                lhsSegment.embedding, rhsSegment.embedding,
                "[\(context)] segments[\(index)].embedding", file: file, line: line)
        }

        XCTAssertEqual(
            lhs.speakerDatabase, rhs.speakerDatabase,
            "[\(context)] speakerDatabase", file: file, line: line)

        XCTAssertEqual(
            lhs.chunkEmbeddings == nil, rhs.chunkEmbeddings == nil,
            "[\(context)] chunkEmbeddings presence", file: file, line: line)
        if let lhsChunks = lhs.chunkEmbeddings, let rhsChunks = rhs.chunkEmbeddings {
            XCTAssertEqual(
                lhsChunks.count, rhsChunks.count,
                "[\(context)] chunkEmbeddings count", file: file, line: line)
            for (index, (lhsChunk, rhsChunk)) in zip(lhsChunks, rhsChunks).enumerated() {
                XCTAssertEqual(
                    lhsChunk.speakerId, rhsChunk.speakerId,
                    "[\(context)] chunkEmbeddings[\(index)].speakerId", file: file, line: line)
                XCTAssertEqual(
                    lhsChunk.embedding256, rhsChunk.embedding256,
                    "[\(context)] chunkEmbeddings[\(index)].embedding256", file: file, line: line)
                XCTAssertEqual(
                    lhsChunk.rho128, rhsChunk.rho128,
                    "[\(context)] chunkEmbeddings[\(index)].rho128", file: file, line: line)
            }
        }
    }
}
