import XCTest

@testable import FluidAudio

final class CustomVocabularyTests: XCTestCase {

    // MARK: - CustomVocabularyTerm Creation

    func testTermDefaultInit() {
        let term = CustomVocabularyTerm(text: "NVIDIA")
        XCTAssertEqual(term.text, "NVIDIA")
        XCTAssertNil(term.weight)
        XCTAssertNil(term.aliases)
        XCTAssertNil(term.tokenIds)
        XCTAssertNil(term.ctcTokenIds)
        XCTAssertNil(term.minSimilarity)
    }

    func testTermFullInit() {
        let term = CustomVocabularyTerm(
            text: "Bose",
            weight: 5.0,
            aliases: ["boz", "boss"],
            tokenIds: [100, 200],
            ctcTokenIds: [50, 60],
            minSimilarity: 0.45
        )
        XCTAssertEqual(term.text, "Bose")
        XCTAssertEqual(term.weight, 5.0)
        XCTAssertEqual(term.aliases, ["boz", "boss"])
        XCTAssertEqual(term.tokenIds, [100, 200])
        XCTAssertEqual(term.ctcTokenIds, [50, 60])
        XCTAssertEqual(term.minSimilarity ?? -1, 0.45, accuracy: 0.001)
    }

    // MARK: - Per-Term minSimilarity (#647)

    func testTermMinSimilarityClampedToRange() {
        XCTAssertEqual(
            CustomVocabularyTerm(text: "Caivex", minSimilarity: -0.5).minSimilarity ?? -1, 0.0, accuracy: 0.001)
        XCTAssertEqual(
            CustomVocabularyTerm(text: "Andre", minSimilarity: 1.7).minSimilarity ?? -1, 1.0, accuracy: 0.001)
        XCTAssertEqual(CustomVocabularyTerm(text: "Mid", minSimilarity: 0.6).minSimilarity ?? -1, 0.6, accuracy: 0.001)
    }

    func testTextLowercased() {
        XCTAssertEqual(CustomVocabularyTerm(text: "NVIDIA").textLowercased, "nvidia")
        XCTAssertEqual(CustomVocabularyTerm(text: "McDonald's").textLowercased, "mcdonald's")
    }

    func testTextLowercasedEmptyString() {
        XCTAssertEqual(CustomVocabularyTerm(text: "").textLowercased, "")
    }

    // MARK: - Codable Conformance

    func testTermEncodeDecode() throws {
        let original = CustomVocabularyTerm(
            text: "TensorRT",
            weight: 3.0,
            aliases: ["tensor-rt"],
            tokenIds: [10, 20],
            ctcTokenIds: [30, 40],
            minSimilarity: 0.52
        )

        let data = try JSONEncoder().encode(original)
        let decoded = try JSONDecoder().decode(CustomVocabularyTerm.self, from: data)

        XCTAssertEqual(decoded.text, original.text)
        XCTAssertEqual(decoded.weight, original.weight)
        XCTAssertEqual(decoded.aliases, original.aliases)
        XCTAssertEqual(decoded.tokenIds, original.tokenIds)
        XCTAssertEqual(decoded.ctcTokenIds, original.ctcTokenIds)
        XCTAssertEqual(decoded.minSimilarity ?? -1, 0.52, accuracy: 0.001)
        XCTAssertEqual(decoded.textLowercased, "tensorrt")
    }

    func testTermDecodeWithMissingOptionals() throws {
        let json = """
            {"text": "Nequi"}
            """.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(CustomVocabularyTerm.self, from: json)
        XCTAssertEqual(decoded.text, "Nequi")
        XCTAssertNil(decoded.weight)
        XCTAssertNil(decoded.aliases)
        XCTAssertNil(decoded.tokenIds)
        XCTAssertNil(decoded.ctcTokenIds)
        XCTAssertNil(decoded.minSimilarity)
    }

    func testTermDecodeMinSimilarityFromJSON() throws {
        let json = """
            {"text": "Caivex", "minSimilarity": 0.42}
            """.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(CustomVocabularyTerm.self, from: json)
        XCTAssertEqual(decoded.minSimilarity ?? -1, 0.42, accuracy: 0.001)
    }

    func testTermDecodeSetsLowercased() throws {
        let json = """
            {"text": "PyTorch"}
            """.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(CustomVocabularyTerm.self, from: json)
        XCTAssertEqual(decoded.textLowercased, "pytorch")
    }

    // MARK: - CustomVocabularyContext Creation

    func testContextDefaultInit() {
        let terms = [
            CustomVocabularyTerm(text: "NVIDIA"),
            CustomVocabularyTerm(text: "AMD"),
        ]
        let context = CustomVocabularyContext(terms: terms)
        XCTAssertEqual(context.terms.count, 2)
        XCTAssertEqual(context.alpha, ContextBiasingConstants.defaultAlpha, accuracy: 0.01)
        XCTAssertEqual(context.minCtcScore, ContextBiasingConstants.defaultMinVocabCtcScore, accuracy: 0.01)
        XCTAssertEqual(context.minSimilarity, ContextBiasingConstants.defaultMinSimilarity, accuracy: 0.01)
        XCTAssertEqual(
            context.minCombinedConfidence, ContextBiasingConstants.defaultMinCombinedConfidence, accuracy: 0.01)
    }

    func testContextCustomInit() {
        let context = CustomVocabularyContext(
            terms: [],
            alpha: 0.8,
            minCtcScore: -10.0,
            minSimilarity: 0.7,
            minCombinedConfidence: 0.75,
            minTermLength: 5
        )
        XCTAssertEqual(context.alpha, 0.8, accuracy: 0.01)
        XCTAssertEqual(context.minCtcScore, -10.0, accuracy: 0.01)
        XCTAssertEqual(context.minSimilarity, 0.7, accuracy: 0.01)
        XCTAssertEqual(context.minCombinedConfidence, 0.75, accuracy: 0.01)
        XCTAssertEqual(context.minTermLength, 5)
    }

    func testContextMinTermLengthDefault() {
        let context = CustomVocabularyContext(terms: [])
        XCTAssertEqual(context.minTermLength, 3)
    }

    // MARK: - load(from:) Per-Term minSimilarity

    func testLoadPreservesPerTermMinSimilarity() throws {
        let json = """
            {
              "terms": [
                {"text": "Caivex", "minSimilarity": 0.40, "ctcTokenIds": [1, 2, 3]},
                {"text": "Andre", "minSimilarity": 0.80, "ctcTokenIds": [4, 5]},
                {"text": "Mobius", "ctcTokenIds": [6, 7]}
              ]
            }
            """
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("vocab-647-\(UUID().uuidString).json")
        try json.write(to: url, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: url) }

        let context = try CustomVocabularyContext.load(from: url)
        XCTAssertEqual(context.terms.count, 3)

        let byText = Dictionary(uniqueKeysWithValues: context.terms.map { ($0.text, $0) })
        XCTAssertEqual(byText["Caivex"]?.minSimilarity ?? -1, 0.40, accuracy: 0.001)
        XCTAssertEqual(byText["Andre"]?.minSimilarity ?? -1, 0.80, accuracy: 0.001)
        // Term without an override keeps nil → falls back to vocabulary-level threshold.
        let mobius = try XCTUnwrap(byText["Mobius"])
        XCTAssertNil(mobius.minSimilarity)
    }

    // MARK: - loadVocabularyFile Format Detection (JSON vs simple text)

    func testLoadVocabularyFileDetectsJSON() throws {
        let json = """
            {
              "minSimilarity": 0.6,
              "terms": [
                {"text": "Caivex", "minSimilarity": 0.40},
                {"text": "Andre"}
              ]
            }
            """
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("vocab-647-json-\(UUID().uuidString).json")
        try json.write(to: url, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: url) }

        let context = try CustomVocabularyContext.loadVocabularyFile(at: url)
        XCTAssertEqual(context.terms.count, 2)
        // Vocabulary-level threshold from JSON is honored.
        XCTAssertEqual(context.minSimilarity, 0.6, accuracy: 0.001)
        let byText = Dictionary(uniqueKeysWithValues: context.terms.map { ($0.text, $0) })
        XCTAssertEqual(byText["Caivex"]?.minSimilarity ?? -1, 0.40, accuracy: 0.001)
        XCTAssertNil(try XCTUnwrap(byText["Andre"]).minSimilarity)
    }

    func testJsonVocabularyKeepsExistingCtcTokenIds() throws {
        let json = """
            {
              "minSimilarity": 0.6,
              "terms": [
                {"text": "Bose", "ctcTokenIds": [7, 8, 9], "tokenIds": [20],
                 "weight": 2, "aliases": ["boz"], "minSimilarity": 0.4},
                {"text": "NVIDIA"},
                {"text": "PyTorch", "ctcTokenIds": []}
              ]
            }
            """
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("vocab-ctc-\(UUID().uuidString).json")
        try json.write(to: url, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: url) }

        let loaded = try CustomVocabularyContext.loadVocabularyFile(at: url)
        var encoded: [String] = []
        let result = loaded.tokenizingCtcOnlyVocabulary { term in
            encoded.append(term)
            return self.fakeEncode(term)
        }

        XCTAssertEqual(encoded, ["NVIDIA", "PyTorch"])
        XCTAssertEqual(
            result.terms.map(\.ctcTokenIds),
            [[7, 8, 9], fakeEncode("NVIDIA"), fakeEncode("PyTorch")]
        )
        let first = try XCTUnwrap(result.terms.first)
        XCTAssertNil(first.tokenIds)
        XCTAssertEqual(first.weight, 2)
        XCTAssertEqual(first.aliases, ["boz"])
        XCTAssertEqual(first.minSimilarity ?? -1, 0.4, accuracy: 0.001)
        XCTAssertEqual(result.minSimilarity, 0.6, accuracy: 0.001)
    }

    func testLoadVocabularyFileDetectsJSONWithLeadingWhitespace() throws {
        let json = "\n\n   {\"terms\": [{\"text\": \"Caivex\", \"minSimilarity\": 0.4}]}"
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("vocab-647-ws-\(UUID().uuidString).json")
        try json.write(to: url, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: url) }

        let context = try CustomVocabularyContext.loadVocabularyFile(at: url)
        XCTAssertEqual(context.terms.count, 1)
        XCTAssertEqual(context.terms.first?.minSimilarity ?? -1, 0.4, accuracy: 0.001)
    }

    func testLoadVocabularyFileDetectsSimpleText() throws {
        let text = """
            # comment line
            NVIDIA
            Bose: boz, boss
            """
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("vocab-647-txt-\(UUID().uuidString).txt")
        try text.write(to: url, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: url) }

        let context = try CustomVocabularyContext.loadVocabularyFile(at: url)
        XCTAssertEqual(context.terms.count, 2)
        let byText = Dictionary(uniqueKeysWithValues: context.terms.map { ($0.text, $0) })
        XCTAssertNotNil(byText["NVIDIA"])
        XCTAssertEqual(byText["Bose"]?.aliases, ["boz", "boss"])
        // Simple text format has no per-term threshold field.
        XCTAssertNil(try XCTUnwrap(byText["NVIDIA"]).minSimilarity)
    }

    // MARK: - Edge Cases

    func testTermWithEmptyAliases() {
        let term = CustomVocabularyTerm(text: "X", aliases: [])
        XCTAssertNotNil(term.aliases)
        XCTAssertTrue(term.aliases?.isEmpty == true)
    }

    // MARK: - Automatic CTC tokenization (#851)

    private func fakeEncode(_ text: String) -> [Int] {
        // Deterministic stand-in for CtcTokenizer.encode: one id per character.
        text.unicodeScalars.map { Int($0.value) }
    }

    func testTokenizingMissingCtcTokensFillsUntokenizedTerms() {
        let context = CustomVocabularyContext(
            terms: [CustomVocabularyTerm(text: "NVIDIA"), CustomVocabularyTerm(text: "PyTorch", weight: 2)],
            minSimilarity: 0.42, minTermLength: 4)
        let result = context.tokenizingMissingCtcTokens(using: fakeEncode)
        XCTAssertEqual(result.tokenized, 2)
        XCTAssertTrue(result.dropped.isEmpty)
        XCTAssertEqual(result.context.terms.map(\.text), ["NVIDIA", "PyTorch"])
        XCTAssertEqual(result.context.terms[0].ctcTokenIds, fakeEncode("NVIDIA"))
        XCTAssertEqual(result.context.terms[1].weight, 2, "per-term settings survive")
        XCTAssertEqual(result.context.minSimilarity, 0.42, accuracy: 0.001, "thresholds survive")
        XCTAssertEqual(result.context.minTermLength, 4)
    }

    func testTokenizingMissingCtcTokensLeavesPreTokenizedTermsAlone() {
        let pre = CustomVocabularyTerm(text: "Bose", ctcTokenIds: [7, 8, 9])
        let result = CustomVocabularyContext(terms: [pre]).tokenizingMissingCtcTokens(using: fakeEncode)
        XCTAssertEqual(result.tokenized, 0)
        XCTAssertEqual(result.context.terms[0].ctcTokenIds, [7, 8, 9])
    }

    /// TDT `tokenIds` index a different vocabulary; they must not stand in for CTC ids.
    func testTokenizingMissingCtcTokensIgnoresTdtTokenIds() {
        let tdtOnly = CustomVocabularyTerm(text: "Bose", tokenIds: [100, 200])
        let result = CustomVocabularyContext(terms: [tdtOnly]).tokenizingMissingCtcTokens(using: fakeEncode)
        XCTAssertEqual(result.tokenized, 1)
        XCTAssertEqual(result.context.terms[0].ctcTokenIds, fakeEncode("Bose"))
        XCTAssertEqual(result.context.terms[0].tokenIds, [100, 200])
    }

    func testTokenizingMissingCtcTokensDropsTermsThatEncodeToNothing() {
        let result = CustomVocabularyContext(terms: [
            CustomVocabularyTerm(text: "keep"), CustomVocabularyTerm(text: "drop"),
        ]).tokenizingMissingCtcTokens(using: { $0 == "drop" ? [] : self.fakeEncode($0) })
        XCTAssertEqual(result.context.terms.map(\.text), ["keep"])
        XCTAssertEqual(result.dropped, ["drop"])
    }

    // MARK: - Spotter detections surfaced as ctcDetectedTerms (#899)

    func testDetectedTermTextsAreTimeOrderedAndDeduplicated() {
        func detection(_ text: String, at start: TimeInterval) -> CtcKeywordSpotter.KeywordDetection {
            CtcKeywordSpotter.KeywordDetection(
                term: CustomVocabularyTerm(text: text), score: -3, totalFrames: 100,
                startFrame: Int(start * 12.5), endFrame: Int(start * 12.5) + 5,
                startTime: start, endTime: start + 0.4)
        }
        let texts = VocabularyBoostingSession.detectedTermTexts([
            detection("PyTorch", at: 9.0), detection("Codex", at: 2.0), detection("codex", at: 12.0),
        ])
        XCTAssertEqual(texts, ["Codex", "PyTorch"])
        XCTAssertEqual(VocabularyBoostingSession.detectedTermTexts([]), [])
    }

    // MARK: - Session thresholds (#967)

    func testDetectedTermTextsDropDetectionsBelowTheFloor() {
        func detection(_ text: String, score: Float, at start: TimeInterval) -> CtcKeywordSpotter.KeywordDetection {
            CtcKeywordSpotter.KeywordDetection(
                term: CustomVocabularyTerm(text: text), score: score, totalFrames: 100,
                startFrame: Int(start * 12.5), endFrame: Int(start * 12.5) + 5,
                startTime: start, endTime: start + 0.4)
        }
        let detections = [
            detection("Codex", score: -9, at: 1.0), detection("Tuist", score: -1, at: 2.0),
            detection("codex", score: -2, at: 3.0), detection("Qwen", score: -14, at: 4.0),
        ]
        // A later, stronger repeat still lists the term once, at its first surviving position.
        XCTAssertEqual(VocabularyBoostingSession.detectedTermTexts(detections, minScore: -5), ["Tuist", "codex"])
        XCTAssertEqual(
            VocabularyBoostingSession.detectedTermTexts(detections), ["Codex", "Tuist", "Qwen"],
            "no floor keeps the previous behaviour")
        XCTAssertEqual(VocabularyBoostingSession.detectedTermTexts(detections, minScore: 0), [])
    }

    func testThresholdOverridesKeepTheVocabularyFloorAndDefaults() {
        let defaults = VocabularyBoostingSession.Thresholds.default
        XCTAssertNil(defaults.cbw)
        XCTAssertNil(defaults.minSimilarity)
        XCTAssertEqual(defaults.marginSeconds, 0.5)
        XCTAssertEqual(defaults.detectionMinScore, VocabularyBoostingSession.Thresholds.defaultDetectionMinScore)
        XCTAssertEqual(VocabularyBoostingSession.Thresholds.defaultDetectionMinScore, -6.5, "calibrated in #967")

        let size = ContextBiasingConstants.rescorerConfig(forVocabSize: 51).minSimilarity
        XCTAssertEqual(
            VocabularyBoostingSession.minSimilarity(override: nil, sizeDefault: size, vocabularyFloor: 0.52), size)
        XCTAssertEqual(
            VocabularyBoostingSession.minSimilarity(override: 0.7, sizeDefault: size, vocabularyFloor: 0.52), 0.7)
        XCTAssertEqual(
            VocabularyBoostingSession.minSimilarity(override: 0.3, sizeDefault: size, vocabularyFloor: 0.52), 0.52,
            "a looser override cannot go below the vocabulary's own threshold")
    }

    func testRescoreParametersUseOverridesOrTheSizeDefaults() {
        let size = ContextBiasingConstants.rescorerConfig(forVocabSize: 51)
        let defaults = VocabularyBoostingSession.rescoreParameters(.default, sizeConfig: size, vocabularyFloor: 0.52)
        XCTAssertEqual(defaults.cbw, size.cbw)
        XCTAssertEqual(defaults.minSimilarity, max(size.minSimilarity, 0.52))
        XCTAssertEqual(defaults.marginSeconds, 0.5)

        let dictation = VocabularyBoostingSession.rescoreParameters(
            .init(cbw: 0, minSimilarity: 0.7, marginSeconds: 0.1), sizeConfig: size, vocabularyFloor: 0.52)
        XCTAssertEqual(dictation.cbw, 0)
        XCTAssertEqual(dictation.minSimilarity, 0.7)
        XCTAssertEqual(dictation.marginSeconds, 0.1)
    }

    // MARK: - Bounded nearest-word fallback (#899)

    private func word(_ text: String, _ start: Double, _ end: Double) -> VocabularyRescorer.WordTiming {
        VocabularyRescorer.WordTiming(word: text, startTime: start, endTime: end, tokenRange: nil)
    }

    /// The #899 shape: a spurious detection in the first half second of the
    /// window, whose nearest word starts much later. Unbounded, it snapped to
    /// "Hey" 0.68 s away (and to "validate" on another machine).
    func testFallbackRejectsWordOutsideRadius() {
        let words = [word("Hey,", 0.90, 1.10), word("before", 1.10, 1.40), word("we", 1.40, 1.50)]
        let center = (0.16 + 0.48) / 2
        let nearest = VocabularyRescorer.nearestWord(in: words, toCenter: center)
        XCTAssertEqual(nearest?.index, 0)
        XCTAssertEqual(nearest?.delta ?? 0, 0.68, accuracy: 0.01)
        XCTAssertNil(VocabularyRescorer.fallbackWordIndex(in: words, toCenter: center))
        XCTAssertNil(VocabularyRescorer.fallbackWordIndex(in: words, toCenter: center, radius: 0.5))
    }

    /// A genuine near miss (CTC/TDT timestamp skew) still maps to the word.
    func testFallbackAcceptsWordWithinRadius() {
        let words = [word("Codex", 9.10, 9.50), word("and", 9.50, 9.60)]
        // Detection just before the word, centre 0.35 s from the word centre.
        XCTAssertEqual(VocabularyRescorer.fallbackWordIndex(in: words, toCenter: 8.95), 0)
        XCTAssertNil(VocabularyRescorer.fallbackWordIndex(in: words, toCenter: 8.95, radius: 0.2))
        XCTAssertNil(VocabularyRescorer.fallbackWordIndex(in: [], toCenter: 1.0))
    }
}
