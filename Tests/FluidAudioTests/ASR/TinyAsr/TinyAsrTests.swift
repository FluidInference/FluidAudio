import CoreML
import Foundation
import XCTest

@testable import FluidAudio

final class TinyAsrTests: XCTestCase {

    // MARK: - Window

    func testLargestWindowFitsTheEncoder() {
        let samples = TinyAsrConfig.maxWindowSamples + TinyAsrConfig.trailingSilence
        let frames = TinyAsrFeatures.frameCount(sampleCount: samples)
        XCTAssertLessThanOrEqual(frames, TinyAsrConfig.windowFrames)
        XCTAssertEqual((frames - TinyAsrConfig.frontEndFrames) % TinyAsrConfig.frameMultiple, 0)
        XCTAssertGreaterThan(TinyAsrConfig.maxWindowSamples, TinyAsrConfig.pauseContextSamples)
    }

    func testFrameCountRoundsToTheNearestHop() {
        XCTAssertEqual(TinyAsrFeatures.frameCount(sampleCount: 79), 0)
        XCTAssertEqual(TinyAsrFeatures.frameCount(sampleCount: 80), 1)
        XCTAssertEqual(TinyAsrFeatures.frameCount(sampleCount: 16_000), 100)
    }

    func testSilenceSitsOnTheLogFloor() throws {
        let features = try TinyAsrFeatures().extract([Float](repeating: 0, count: 1600))
        XCTAssertEqual(features.count, 10 * TinyAsrConfig.melBins)
        XCTAssertTrue(features.allSatisfy { $0 == log(Float.ulpOfOne) })
    }

    // MARK: - Segmentation

    private func tokens(_ pieces: [(String, TimeInterval)]) -> [TokenTiming] {
        pieces.map { TokenTiming(token: $0.0, tokenId: 1, startTime: $0.1, endTime: $0.1 + 0.04, confidence: 1) }
    }

    func testWordsGroupPiecesAndDropBareSpaces() {
        let words = TinyAsrSegmenter.words(from: tokens([("▁नम", 0), ("स्ते", 0.2), (",", 0.4), ("▁", 0.5), ("▁जी", 1)]))
        XCTAssertEqual(words.map { $0.map(\.token).joined() }, ["▁नमस्ते,", "▁जी"])
    }

    func testCutPrefersTheLastSentenceEnd() {
        let words = TinyAsrSegmenter.words(
            from: tokens([("▁a", 0), (".", 0.4), ("▁b", 1), ("۔", 1.2), ("▁c", 2), ("▁d", 9), (".", 9.2)]))
        let cut = TinyAsrSegmenter.cut(words, position: 0, windowEnd: 228_800)
        XCTAssertEqual(cut.wordCount, 2)
        XCTAssertEqual(cut.sample, 25_600)
        XCTAssertEqual(cut.contextSamples, TinyAsrConfig.sentenceContextSamples)
    }

    func testCutSeesASentenceEndInsideQuotes() {
        let words = TinyAsrSegmenter.words(from: tokens([("▁a", 0), (".", 0.2), ("\"", 0.24), ("▁b", 1), ("▁c", 5)]))
        XCTAssertEqual(TinyAsrSegmenter.cut(words, position: 0, windowEnd: 228_800).wordCount, 1)
    }

    func testCutFallsBackToTheLongestPause() {
        let words = TinyAsrSegmenter.words(from: tokens([("▁a", 0), ("▁b", 0.4), ("▁c", 2.4), ("▁d", 2.8)]))
        let cut = TinyAsrSegmenter.cut(words, position: 0, windowEnd: 228_800)
        XCTAssertEqual(cut.wordCount, 2)
        XCTAssertEqual(cut.sample, 22_400)
        XCTAssertEqual(cut.contextSamples, TinyAsrConfig.pauseContextSamples)
    }

    func testSilentWindowHearsItsLastSecondAgain() {
        let cut = TinyAsrSegmenter.cut([], position: 0, windowEnd: 228_800)
        XCTAssertEqual(
            cut, .init(wordCount: 0, sample: 212_800, contextSamples: TinyAsrConfig.sentenceContextSamples))
    }

    func testLoneWordIsKeptUnlessItReachesTheWindowEnd() {
        let early = TinyAsrSegmenter.words(from: tokens([("▁a", 2), (".", 2.2)]))
        XCTAssertEqual(TinyAsrSegmenter.cut(early, position: 0, windowEnd: 228_800).wordCount, 1)
        XCTAssertEqual(TinyAsrSegmenter.cut(early, position: 0, windowEnd: 228_800).sample, 212_800)

        let late = TinyAsrSegmenter.words(from: tokens([("▁a", 13), ("b", 14)]))
        XCTAssertEqual(TinyAsrSegmenter.cut(late, position: 0, windowEnd: 228_800).wordCount, 0)
        XCTAssertEqual(TinyAsrSegmenter.cut(late, position: 0, windowEnd: 228_800).sample, 200_000)

        // A full stop written late, on a word the window started with.
        let first = TinyAsrSegmenter.words(from: tokens([("▁a", 0.1), ("।", 14)]))
        XCTAssertEqual(TinyAsrSegmenter.cut(first, position: 0, windowEnd: 228_800).wordCount, 1)
    }

    func testContextWordsAreDropped() {
        let words = TinyAsrSegmenter.words(from: tokens([("▁a", 1), ("▁b", 2), ("▁c", 3)]))
        XCTAssertEqual(TinyAsrSegmenter.words(words, startingAt: 2).count, 2)
    }

    // MARK: - Silence

    func testSpeechKeepsGoingUntilTheLowerProbability() {
        let speech = TinyAsrSilence.speech(
            probabilities: [0.4, 0.6, 0.4, 0.3, 0.4, 0.9], chunkSize: 100, sampleCount: 550)
        XCTAssertEqual(speech, [100..<300, 500..<550])
    }

    func testLongSilencesAreShortenedAndTimesMapBack() {
        let second = TinyAsrConfig.sampleRate
        let audio = [Float](repeating: 0, count: 40 * second)
        let shortened = TinyAsrSilence.shorten(
            audio, speech: [5 * second..<6 * second, 7 * second..<8 * second, 20 * second..<21 * second])
        XCTAssertEqual(shortened.kept, [64_000..<140_800, 307_200..<348_800])
        XCTAssertEqual(shortened.samples.count, 76_800 + 41_600)
        XCTAssertEqual(shortened.originalTime(1), 5, accuracy: 0.001)
        XCTAssertEqual(shortened.originalTime(4.8 + 0.8), 20, accuracy: 0.001)
    }

    func testNothingIsKeptWithoutSpeech() {
        XCTAssertTrue(TinyAsrSilence.shorten([0, 0, 0], speech: []).samples.isEmpty)
    }

    // MARK: - Word times

    func testWordsEndAtTheirSoundAndStartWhereThePreviousEnded() {
        let words = TinyAsrWordTimes.wordTimings(
            from: tokens([("▁a", 1), ("b", 1.2), ("▁c", 1.6), (".", 2)]), speech: nil)
        XCTAssertEqual(words.map(\.word), ["ab", "c."])
        XCTAssertEqual(words[0].startTime, 0.68, accuracy: 0.001)
        XCTAssertEqual(words[0].endTime, 0.92, accuracy: 0.001)
        XCTAssertEqual(words[1].startTime, 1.28, accuracy: 0.001)
        XCTAssertEqual(words[1].endTime, 1.32, accuracy: 0.001)
    }

    func testWordTimesLeaveOutSilence() {
        let words = TinyAsrWordTimes.wordTimings(
            from: tokens([("▁a", 1), ("b", 2)]), speech: [16_000..<24_000])
        XCTAssertEqual(words[0].startTime, 1, accuracy: 0.001)
        XCTAssertEqual(words[0].endTime, 1.5, accuracy: 0.05)
    }

    // MARK: - Text

    private func finished(_ text: String, startsSentence: Bool = false) -> String {
        let words = TinyAsrSegmenter.words(
            from: tokens(text.split(separator: " ").enumerated().map { ("▁" + $1, Double($0)) }))
        return TinyAsrText.finished(words, startsSentence: startsSentence).map(TinyAsrSegmenter.text)
            .joined(separator: " ")
    }

    func testQuotationMarksPairUp() {
        XCTAssertEqual(finished("Проект «Кто сверху"), "Проект Кто сверху")
        XCTAssertEqual(finished("Фильм Одиссея» собрал"), "Фильм Одиссея собрал")
        XCTAssertEqual(finished("фильм »Одиссея« собрал"), "фильм «Одиссея» собрал")
        XCTAssertEqual(finished("«Да», сказал он"), "«Да», сказал он")
        XCTAssertEqual(finished("сказал « да"), "сказал да")
    }

    func testSentencesStartWithACapital() {
        XCTAssertEqual(finished("«привет» мир", startsSentence: true), "«Привет» мир")
        XCTAssertEqual(finished("20th century", startsSentence: true), "20th century")
        XCTAssertEqual(finished("hello", startsSentence: false), "hello")
    }

    // MARK: - Packs

    func testEveryPackIsOneFolderOfTheSharedHubRepo() {
        for pack in TinyAsrPack.allCases {
            XCTAssertEqual(pack.repo.remotePath, "Amit-I/tinyasr-coreml")
            XCTAssertEqual(pack.repo.subPath, pack.rawValue)
            XCTAssertEqual(pack.repo.folderName, "tinyasr-" + pack.rawValue)
            XCTAssertNotEqual(pack.repo.revision, "main")
        }
    }

    func testRequiredModelsFollowPrecisionAndPack() {
        XCTAssertEqual(
            ModelNames.getRequiredModelNames(for: .tinyAsrHiMrUr, variant: "int4"),
            ["encoder_int4.mlmodelc", "decoder.mlmodelc", "joint.mlmodelc"])
        XCTAssertEqual(
            ModelNames.getRequiredModelNames(for: .tinyAsrEnRuUk, variant: "fp16"),
            ["encoder_fp16.mlmodelc", "decoder.mlmodelc", "joint.mlmodelc", "end_of_turn.mlmodelc"])
    }

    func testDefaultEncoderRunsOnTheNeuralEngineEverywhere() {
        XCTAssertEqual(
            ModelNames.getRequiredModelNames(for: .tinyAsrKo, variant: nil),
            ModelNames.getRequiredModelNames(for: .tinyAsrKo, variant: "fp16"))
        XCTAssertNoThrow(try TinyAsrEncoderPrecision.fp16.checkSupported())
        XCTAssertEqual(TinyAsrEncoderPrecision.fp16.computeUnits, .cpuAndNeuralEngine)
    }

    func testLanguagesFollowThePackSettings() throws {
        let json = """
            {"pack": "en-es-it-pt", "contextSize": 2, "stateSize": 0, "hasDurations": false, "hasEndOfTurn": true,
             "languages": [{"code": "en", "fullStop": ".", "units": "word"}, {"code": "es", "fullStop": "."}]}
            """
        let settings = try JSONDecoder().decode(TinyAsrPackSettings.self, from: Data(json.utf8))
        XCTAssertEqual(try settings.index(of: .spanish), 1)
        XCTAssertThrowsError(try settings.index(of: .korean))
    }

    // MARK: - Live session

    private let chunk = VadManager.chunkSize

    /// A session that has heard `speech` chunks of speech, then `quiet` chunks of silence.
    private func session(speech: Int, quiet: Int = 0) -> TinyAsrLiveSession {
        var session = TinyAsrLiveSession()
        session.append([Float](repeating: 0, count: (speech + quiet) * chunk))
        for index in 0..<speech + quiet {
            session.advance(by: chunk, probability: index < speech ? 1 : 0, vadState: nil)
        }
        return session
    }

    private func decode(_ session: inout TinyAsrLiveSession, _ pieces: [(String, TimeInterval)]) throws {
        let region = try XCTUnwrap(session.openRegion())
        session.update(with: tokens(pieces), region: region, decodedSamples: nil)
    }

    func testOpenWordsChangeUntilTheSpeakerFinishes() throws {
        var session = session(speech: 8, quiet: 2)
        try decode(&session, [("▁hello", 0.5), ("▁word", 1)])
        XCTAssertEqual(session.transcript, "Hello word")
        XCTAssertEqual(session.finalText, "")
        try decode(&session, [("▁hello", 0.5), ("▁world", 1), (",", 1.2)])
        session.endSentence(fullStop: ".")
        XCTAssertEqual(session.finalText, "Hello world.")
        XCTAssertEqual(session.finalWords.map(\.word), ["Hello", "world."])
        XCTAssertFalse(session.hasSpoken)
        XCTAssertNil(session.openRegion())
    }

    func testSentenceIsFinalOnceTwoDecodesAgreeAndTheNextHasStarted() throws {
        var session = session(speech: 16)
        let pieces = [("▁one", 0.5), (".", 1.0), ("▁two", 2.0), ("▁three", 3.0)]
        try decode(&session, pieces)
        XCTAssertEqual(session.finalText, "")
        try decode(&session, pieces)
        XCTAssertEqual(session.finalText, "One.")
        XCTAssertEqual(session.transcript, "One. Two three")
    }

    func testBlankDecodeKeepsTheOpenWords() throws {
        var session = session(speech: 4)
        try decode(&session, [("▁yes", 0.5)])
        try decode(&session, [])
        XCTAssertEqual(session.transcript, "Yes")
    }

    func testOnlyTheLastSecondOfSilenceIsKept() {
        let session = session(speech: 0, quiet: 400)
        XCTAssertFalse(session.hasSpoken)
        XCTAssertEqual(session.turnAudio.count, TinyAsrConfig.sampleRate)
    }

    // MARK: - Real models

    /// Set `FLUIDAUDIO_TINYASR_MODELS` to the model directory and `FLUIDAUDIO_TINYASR_AUDIO` to a directory of
    /// `hi_in*.wav` recordings.
    func testTranscribesRealSpeech() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let modelPath = environment["FLUIDAUDIO_TINYASR_MODELS"],
            let audioPath = environment["FLUIDAUDIO_TINYASR_AUDIO"]
        else {
            throw XCTSkip("FLUIDAUDIO_TINYASR_MODELS and FLUIDAUDIO_TINYASR_AUDIO are not set")
        }
        let files = try FileManager.default.contentsOfDirectory(
            at: URL(fileURLWithPath: audioPath), includingPropertiesForKeys: nil
        ).filter { $0.lastPathComponent.hasPrefix("hi_in") && $0.pathExtension == "wav" }
        let file = try XCTUnwrap(files.min { $0.path < $1.path })
        let samples = try AudioConverter(sampleRate: 16_000).resampleAudioFile(file)
        let manager = try TinyAsrManager(
            models: TinyAsrModels.load(from: URL(fileURLWithPath: modelPath)), vad: await VadManager())

        for width in [1, TinyAsrConfig.maxBeamWidth] {
            let once = try await manager.transcribeDetailed(audio: samples, language: .hindi, beamWidth: width)
            XCTAssertFalse(once.text.isEmpty)
            XCTAssertEqual(once.text, once.wordTimings.map(\.word).joined(separator: " "))
            XCTAssertEqual(once.tokenTimings.map(\.startTime), once.tokenTimings.map(\.startTime).sorted())

            // The same speech several times over crosses window cuts and must not lose or repeat much text.
            let repeats = 4
            let long = try await manager.transcribeDetailed(
                audio: Array(repeatElement(samples, count: repeats).joined()), language: .hindi, beamWidth: width)
            let ratio = Double(long.wordTimings.count) / Double(once.wordTimings.count * repeats)
            XCTAssertEqual(ratio, 1, accuracy: 0.1)
        }
        let empty = try await manager.transcribe(audio: [], language: .hindi)
        XCTAssertEqual(empty, "")
    }

    /// Live text must be close to the recording's. Uses the same variables.
    func testLiveTranscriptMatchesTheRecording() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let modelPath = environment["FLUIDAUDIO_TINYASR_MODELS"],
            let audioPath = environment["FLUIDAUDIO_TINYASR_AUDIO"]
        else {
            throw XCTSkip("FLUIDAUDIO_TINYASR_MODELS and FLUIDAUDIO_TINYASR_AUDIO are not set")
        }
        let files = try FileManager.default.contentsOfDirectory(
            at: URL(fileURLWithPath: audioPath), includingPropertiesForKeys: nil
        ).filter { $0.lastPathComponent.hasPrefix("hi_in") && $0.pathExtension == "wav" }
        let file = try XCTUnwrap(files.min { $0.path < $1.path })
        let samples = try AudioConverter(sampleRate: 16_000).resampleAudioFile(file)
        let models = try TinyAsrModels.load(from: URL(fileURLWithPath: modelPath))
        let vad = try await VadManager()
        let recorded = try await TinyAsrManager(models: models, vad: vad).transcribe(audio: samples, language: .hindi)

        let live = StreamingTinyAsrManager(pack: .hindiMarathiUrdu, language: .hindi)
        try await live.loadModels(models, vad: vad)
        for start in stride(from: 0, to: samples.count, by: 1600) {
            await live.appendSamples(Array(samples[start..<min(start + 1600, samples.count)]))
            try await live.processBufferedAudio()
        }
        let text = try await live.finish()
        let expected = recorded.split(separator: " ")
        let changes = text.split(separator: " ").difference(from: expected).count
        XCTAssertLessThan(Double(changes) / Double(expected.count), 0.3, "\(text) | \(recorded)")
        let words = await live.getWordTimings()
        XCTAssertEqual(words.map(\.startTime), words.map(\.startTime).sorted())
        await live.reset()
        let empty = await live.getPartialTranscript()
        XCTAssertEqual(empty, "")
    }
}
