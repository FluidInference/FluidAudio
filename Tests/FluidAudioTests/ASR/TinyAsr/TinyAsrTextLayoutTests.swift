import Foundation
import XCTest

@testable import FluidAudio

/// Paragraph breaks and spoken-language detection.
final class TinyAsrTextLayoutTests: XCTestCase {

    // MARK: - Paragraphs

    private func breaks(_ paragraphs: [Float]) -> [TinyAsrParagraphs.Break] {
        paragraphs.map { TinyAsrParagraphs.Break(space: 1 - $0, line: 0, paragraph: $0) }
    }

    func testSentencesEndAtClosingPunctuation() {
        XCTAssertEqual(
            TinyAsrParagraphs.sentences(in: "He said \"go.\" We use e.g. this one. Well... Yes? नमस्ते। जी"),
            ["He said \"go.\"", "We use e.g. this one.", "Well... Yes?", "नमस्ते।", "जी"])
    }

    func testLikelyBreaksStartParagraphs() {
        XCTAssertEqual(
            TinyAsrParagraphs.separators(for: breaks([0.9, 0.1, 0.8, 0.2]), lengths: [100, 100, 100, 100]),
            ["", " ", "\n\n", " "])
    }

    func testShortParagraphsAreNotSplitOff() {
        XCTAssertEqual(
            TinyAsrParagraphs.separators(for: breaks([0, 0.9, 0.9]), lengths: [200, 50, 50]), ["", " ", "\n\n"])
        XCTAssertEqual(
            TinyAsrParagraphs.separators(for: breaks([0, 0, 0.9]), lengths: [50, 50, 50]), ["", " ", " "])
    }

    func testLongParagraphsSplitWhereABreakIsLikeliest() {
        var chances = [Float](repeating: 0.05, count: 10)
        chances[5] = 0.3
        let separators = TinyAsrParagraphs.separators(
            for: breaks(chances), lengths: [Int](repeating: 100, count: 10))
        XCTAssertEqual(separators.firstIndex(of: "\n\n"), 5)
        XCTAssertEqual(separators.filter { $0 == "\n\n" }.count, 1)
    }

    func testLineBreaks() {
        let items = [
            TinyAsrParagraphs.Break(space: 1, line: 0, paragraph: 0), .init(space: 0.2, line: 0.5, paragraph: 0.3),
        ]
        XCTAssertEqual(TinyAsrParagraphs.separators(for: items, lengths: [10, 10]), ["", "\n"])
    }

    func testFeaturesFillTheModelInput() {
        let features = TinyAsrParagraphFeatures(["Is it 5?", "Is it five?"])
        XCTAssertEqual(features.grams.count, 64 * 320)
        XCTAssertEqual(features.scalars.count, 64 * 15)
        XCTAssertEqual(features.scalars[2], 1)
        XCTAssertEqual(features.scalars[6], 1)
        XCTAssertEqual(features.scalars[15 + 6], 0)
        XCTAssertGreaterThan(features.scalars[15 + 8], 0)
    }

    /// `FLUIDAUDIO_TINYASR_PARAGRAPHS` holds `models/` and `ref/`: texts with the reference runtime's output for them.
    func testParagraphsMatchTheReferenceRuntime() throws {
        guard let path = ProcessInfo.processInfo.environment["FLUIDAUDIO_TINYASR_PARAGRAPHS"] else {
            throw XCTSkip("Set FLUIDAUDIO_TINYASR_PARAGRAPHS")
        }
        let root = URL(fileURLWithPath: path)
        let paragraphs = try TinyAsrParagraphs(directory: root.appendingPathComponent("models"))
        let texts = try FileManager.default.contentsOfDirectory(
            at: root.appendingPathComponent("ref"), includingPropertiesForKeys: nil
        ).filter { $0.pathExtension == "txt" }
        XCTAssertFalse(texts.isEmpty)
        for url in texts {
            let text = try String(contentsOf: url, encoding: .utf8)
            let expected = try String(
                contentsOf: url.deletingPathExtension().appendingPathExtension("out"), encoding: .utf8
            )
            .components(separatedBy: "---\n")
            let code = String(url.lastPathComponent.prefix(2))
            let lines = text.split(separator: "\n").prefix(60).map(String.init)
            let found = try paragraphs.breaks(before: lines, language: code)
            let reference = expected[0].split(separator: "\n").map { $0.split(separator: " ").compactMap { Float($0) } }
            XCTAssertEqual(found.count, reference.count)
            let worst = zip(found, reference).map { max(abs($0.line - $1[1]), abs($0.paragraph - $1[2])) }.max() ?? 1
            print("\(url.lastPathComponent): largest difference \(worst)")
            XCTAssertLessThan(worst, 0.02)
            let language = try XCTUnwrap(TinyAsrLanguage(rawValue: code))
            XCTAssertEqual(try paragraphs.format(text, language: language), expected[1])
        }
    }

    // MARK: - Language

    private let languages: [TinyAsrLanguageDetector.Language] = [
        .init(code: "en", close: []), .init(code: "ru", close: ["uk"]), .init(code: "uk", close: ["ru"]),
        .init(code: "ku-Sorani", close: []), .init(code: "ku-Kurmanji", close: []), .init(code: "other", close: []),
    ]

    private func pick(_ probabilities: [Float], _ candidates: [String]) -> TinyAsrDetectedLanguage? {
        TinyAsrLanguageDetector.pick(probabilities: probabilities, languages: languages, candidates: candidates)
    }

    func testTheAnswerIsAlwaysACandidate() {
        let ukrainian: [Float] = [0.1, 0.2, 0.6, 0, 0, 0.1]
        XCTAssertEqual(pick(ukrainian, [])?.code, "uk")
        XCTAssertEqual(pick(ukrainian, ["en", "ru", "uk"])?.code, "uk")
        XCTAssertEqual(pick(ukrainian, ["en"])?.code, "en")
        XCTAssertNil(pick(ukrainian, ["xx"]))
    }

    func testCloseLanguagesCountForACandidate() throws {
        let answer = try XCTUnwrap(pick([0.1, 0.2, 0.6, 0, 0, 0.1], ["en", "ru"]))
        XCTAssertEqual(answer.code, "ru")
        XCTAssertEqual(answer.probability, 0.8, accuracy: 1e-5)
    }

    func testVariantsAnswerByTheMoreExactCode() {
        XCTAssertEqual(pick([1, 0, 0, 0, 0, 0], ["en-GB", "ru"])?.code, "en-GB")
        XCTAssertEqual(pick([0, 0, 0, 0.7, 0.3, 0], ["ku"])?.code, "ku-Sorani")
    }

    func testSpeechIsWidenedAndJoined() {
        XCTAssertEqual(
            TinyAsrLanguageDetector.padded([1_000..<5_000, 10_000..<20_000, 50_000..<60_000], sampleCount: 61_000),
            [0..<23_200, 46_800..<61_000])
    }
}
