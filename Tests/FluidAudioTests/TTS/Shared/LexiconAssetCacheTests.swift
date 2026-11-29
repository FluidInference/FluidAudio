import Foundation
import XCTest

@testable import FluidAudio

/// The derived lexicon cache `LexiconAssetCache` writes next to the Misaki JSON:
/// same maps from either source, invalidated by the JSON bytes or the token
/// filter, and never trusted when corrupt.
final class LexiconAssetCacheTests: XCTestCase {

    private var directory: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("LexiconAssetCacheTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: directory.path)
        try? FileManager.default.removeItem(at: directory)
    }

    /// Real-schema payload with one token (`Q`) outside the allowed set.
    private let sampleJSON = """
        {"lower": {"to": ["t", "u"], "metal": ["m", "ˈ", "ɛ", "ɾ", "ə", "l"],
                   "hello": ["h", "ə", "l", "ˈ", "O"], "odd": ["ˈ", "ɑ", "d", "Q"]},
         "caseSensitive": {"AI": ["ˈ", "A", "ˌ", "I"], "NASA": ["n", "ˈ", "æ", "s", "ə", "Q"]}}
        """
    private let allowedTokens = Set("tumˈɛɾəlhOɑdAˌInæs".map(String.init))
    private let expectedLower: [String: [String]] = [
        "to": ["t", "u"], "metal": ["m", "ˈ", "ɛ", "ɾ", "ə", "l"],
        "hello": ["h", "ə", "l", "ˈ", "O"], "odd": ["ˈ", "ɑ", "d"],
    ]
    private let expectedCaseSensitive: [String: [String]] = [
        "AI": ["ˈ", "A", "ˌ", "I"], "NASA": ["n", "ˈ", "æ", "s", "ə"],
    ]

    private var jsonURL: URL { directory.appendingPathComponent("us_lexicon_cache.json") }

    private func writeJSON(_ json: String) throws {
        try Data(json.utf8).write(to: jsonURL)
    }

    private func derivedURL(allowed: Set<String>? = nil) throws -> URL {
        let key = LexiconDerivedCache.Key(json: try Data(contentsOf: jsonURL), allowedTokens: allowed ?? allowedTokens)
        return LexiconDerivedCache.url(for: jsonURL, key: key)
    }

    private func derivedFiles() throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: directory.path).filter { $0.contains(".derived-") }.sorted()
    }

    @discardableResult
    private func load(allowed: Set<String>? = nil) async throws -> (LexiconAssetCache, LexiconAssetCache.Source?) {
        let cache = LexiconAssetCache()
        try await cache.ensureLoaded(kokoroDirectory: directory, allowedTokens: allowed ?? allowedTokens)
        return (cache, await cache.lastSource)
    }

    private func assertExpectedMaps(_ cache: LexiconAssetCache) async {
        let maps = await cache.lexicons()
        XCTAssertEqual(maps.word, expectedLower)
        XCTAssertEqual(maps.caseSensitive, expectedCaseSensitive)
    }

    // MARK: - Round trip

    func testFirstLoadWritesDerivedCacheAndSecondLoadReadsIt() async throws {
        try writeJSON(sampleJSON)
        XCTAssertEqual(try derivedFiles(), [])

        let (fromJSON, firstSource) = try await load()
        XCTAssertEqual(firstSource, .json)
        await assertExpectedMaps(fromJSON)
        let derived = try derivedURL()
        XCTAssertEqual(try derivedFiles(), [derived.lastPathComponent])
        XCTAssertTrue(derived.lastPathComponent.hasPrefix("us_lexicon_cache.derived-"))
        XCTAssertTrue(derived.lastPathComponent.hasSuffix(".bin"))

        let (fromDerived, secondSource) = try await load()
        XCTAssertEqual(secondSource, .derivedCache)
        await assertExpectedMaps(fromDerived)
        // The second load left the file alone.
        XCTAssertEqual(try derivedFiles(), [derived.lastPathComponent])
    }

    func testDerivedCacheIsKeyedByTheTokenFilter() async throws {
        try writeJSON(sampleJSON)
        let narrow = allowedTokens.subtracting(["ɾ", "ˌ"])

        let (wide, _) = try await load()
        let (narrowCache, narrowSource) = try await load(allowed: narrow)
        XCTAssertEqual(narrowSource, .json, "another filter must not read the first filter's cache")
        XCTAssertEqual(try derivedFiles().count, 2)

        let (narrowAgain, narrowAgainSource) = try await load(allowed: narrow)
        XCTAssertEqual(narrowAgainSource, .derivedCache)
        let wideMaps = await wide.lexicons()
        let narrowMaps = await narrowCache.lexicons()
        let narrowAgainMaps = await narrowAgain.lexicons()
        XCTAssertEqual(wideMaps.word["metal"], ["m", "ˈ", "ɛ", "ɾ", "ə", "l"])
        XCTAssertEqual(narrowMaps.word["metal"], ["m", "ˈ", "ɛ", "ə", "l"])
        XCTAssertEqual(narrowMaps.caseSensitive["AI"], ["ˈ", "A", "I"])
        XCTAssertEqual(narrowAgainMaps.word, narrowMaps.word)
        XCTAssertEqual(narrowAgainMaps.caseSensitive, narrowMaps.caseSensitive)
        // Both filters' caches stay: neither is stale.
        XCTAssertEqual(try derivedFiles().count, 2)
    }

    // MARK: - Invalidation

    func testChangedJsonBypassesAndReplacesTheStaleDerivedCache() async throws {
        try writeJSON(sampleJSON)
        try await load()
        let staleName = try derivedURL().lastPathComponent

        // Same schema, one more entry: the JSON digest changes.
        try writeJSON(
            sampleJSON.replacingOccurrences(
                of: "\"to\": [\"t\", \"u\"]", with: "\"to\": [\"t\", \"u\"], \"new\": [\"n\", \"u\"]"))
        let (cache, source) = try await load()
        XCTAssertEqual(source, .json)
        let maps = await cache.lexicons()
        XCTAssertEqual(maps.word["new"], ["n", "u"])
        XCTAssertEqual(maps.word.count, expectedLower.count + 1)

        let freshName = try derivedURL().lastPathComponent
        XCTAssertNotEqual(freshName, staleName)
        XCTAssertEqual(try derivedFiles(), [freshName], "the stale cache of the replaced JSON is removed")

        let (_, again) = try await load()
        XCTAssertEqual(again, .derivedCache)
    }

    func testCorruptDerivedCacheFallsBackToJsonAndIsRewritten() async throws {
        try writeJSON(sampleJSON)
        try await load()
        let derived = try derivedURL()
        let good = try Data(contentsOf: derived)

        var flipped = good
        flipped[flipped.count - 1] ^= 0x01
        let corruptions: [(String, Data)] = [
            ("bit flip in the body", flipped),
            ("truncated body", good.prefix(good.count - 7)),
            ("truncated header", good.prefix(50)),
            ("garbage", Data("not a derived lexicon cache".utf8)),
            ("empty", Data()),
        ]
        let key = LexiconDerivedCache.Key(json: try Data(contentsOf: jsonURL), allowedTokens: allowedTokens)
        for (label, bytes) in corruptions {
            try bytes.write(to: derived)
            XCTAssertNil(LexiconDerivedCache.load(from: derived, key: key), label)
            let (cache, source) = try await load()
            XCTAssertEqual(source, .json, label)
            await assertExpectedMaps(cache)
            // Rewritten from the JSON: valid again, same maps (entry order may differ).
            XCTAssertEqual(try Data(contentsOf: derived).count, good.count, label)
            let rewritten = try LexiconDerivedCache.decode(try Data(contentsOf: derived), key: key)
            XCTAssertEqual(rewritten.lower, expectedLower, label)
            XCTAssertEqual(rewritten.caseSensitive, expectedCaseSensitive, label)
            let (_, again) = try await load()
            XCTAssertEqual(again, .derivedCache, label)
        }
    }

    func testDecodeRejectsAnotherKeyAndAnotherVersion() throws {
        let maps: LexiconDerivedCache.Maps = (expectedLower, expectedCaseSensitive)
        let key = LexiconDerivedCache.Key(json: Data(sampleJSON.utf8), allowedTokens: allowedTokens)
        let data = try LexiconDerivedCache.encode(maps, key: key)

        let decoded = try LexiconDerivedCache.decode(data, key: key)
        XCTAssertEqual(decoded.lower, expectedLower)
        XCTAssertEqual(decoded.caseSensitive, expectedCaseSensitive)

        let otherJSON = LexiconDerivedCache.Key(json: Data("{}".utf8), allowedTokens: allowedTokens)
        XCTAssertThrowsError(try LexiconDerivedCache.decode(data, key: otherJSON)) {
            XCTAssertEqual($0 as? LexiconDerivedCache.DecodeError, .keyMismatch)
        }
        let otherFilter = LexiconDerivedCache.Key(json: Data(sampleJSON.utf8), allowedTokens: ["t"])
        XCTAssertThrowsError(try LexiconDerivedCache.decode(data, key: otherFilter)) {
            XCTAssertEqual($0 as? LexiconDerivedCache.DecodeError, .keyMismatch)
        }

        var otherVersion = data
        otherVersion[4] = 9
        XCTAssertThrowsError(try LexiconDerivedCache.decode(otherVersion, key: key)) {
            XCTAssertEqual($0 as? LexiconDerivedCache.DecodeError, .unsupportedVersion(9))
        }
    }

    func testReadOnlyDirectoryLoadsFromJsonWithoutWriting() async throws {
        try XCTSkipIf(geteuid() == 0, "root ignores directory permissions")
        try writeJSON(sampleJSON)
        try FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: directory.path)

        let (cache, source) = try await load()
        XCTAssertEqual(source, .json)
        await assertExpectedMaps(cache)
        XCTAssertEqual(try derivedFiles(), [])

        let (again, againSource) = try await load()
        XCTAssertEqual(againSource, .json)
        await assertExpectedMaps(again)
    }

    // MARK: - Format

    func testEncodeDecodeRoundTripWithMoreThanTwoHundredFiftySixTokens() throws {
        // 300 distinct tokens force two-byte indexes; multi-scalar tokens and
        // an empty phoneme list exercise the length fields.
        let tokens = (0..<300).map { String(UnicodeScalar(0x0250 + $0) ?? "x") } + ["t͡ʃ", "d͡ʒ"]
        var lower: [String: [String]] = ["silent": []]
        for (i, token) in tokens.enumerated() {
            lower["word\(i)"] = [token, tokens[(i * 7) % tokens.count], "t͡ʃ"]
        }
        let caseSensitive: [String: [String]] = ["Élan": ["A", "l", "ˈ", "æ", "n"], "": ["ə"]]
        let key = LexiconDerivedCache.Key(json: Data("x".utf8), allowedTokens: Set(tokens))

        let data = try LexiconDerivedCache.encode((lower, caseSensitive), key: key)
        let decoded = try LexiconDerivedCache.decode(data, key: key)
        XCTAssertEqual(decoded.lower, lower)
        XCTAssertEqual(decoded.caseSensitive, caseSensitive)
    }

    func testKeyFileTagChangesWithJsonBytesAndFilterOnly() {
        let a = LexiconDerivedCache.Key(json: Data("a".utf8), allowedTokens: ["x", "y"])
        let sameAsA = LexiconDerivedCache.Key(json: Data("a".utf8), allowedTokens: ["y", "x"])
        let otherJSON = LexiconDerivedCache.Key(json: Data("b".utf8), allowedTokens: ["x", "y"])
        let otherFilter = LexiconDerivedCache.Key(json: Data("a".utf8), allowedTokens: ["x"])
        XCTAssertEqual(a, sameAsA)
        XCTAssertEqual(a.fileTag, sameAsA.fileTag)
        XCTAssertEqual(a.fileTag.count, 33)
        XCTAssertEqual(a.fileTag.prefix(16), otherFilter.fileTag.prefix(16))
        XCTAssertNotEqual(a.fileTag.suffix(16), otherFilter.fileTag.suffix(16))
        XCTAssertNotEqual(a.fileTag.prefix(16), otherJSON.fileTag.prefix(16))
        XCTAssertEqual(a.fileTag.suffix(16), otherJSON.fileTag.suffix(16))
    }

    // MARK: - Real lexicon

    /// The shipped `us_lexicon_cache.json` filtered to the English ANE vocab:
    /// the derived cache must reproduce the JSON decode entry for entry. Skips
    /// when either file is not cached locally.
    func testRealUsLexiconDerivedCacheMatchesTheJsonDecode() async throws {
        let models = try TtsCacheDirectory.ensure().appendingPathComponent("Models")
        let realJSON = models.appendingPathComponent("kokoro/us_lexicon_cache.json")
        let vocabURL = try KokoroAneResourceDownloader.repositoryDirectory(variant: .english)
            .appendingPathComponent(ModelNames.KokoroAne.vocab)
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: realJSON.path)
                && FileManager.default.fileExists(atPath: vocabURL.path),
            "us_lexicon_cache.json or the English ANE vocab.json is not cached")
        try FileManager.default.copyItem(at: realJSON, to: jsonURL)
        let allowed = Set(try KokoroAneVocab.load(from: vocabURL).map.keys.map(String.init))

        struct Payload: Decodable {
            let lower: [String: [String]]
            let caseSensitive: [String: [String]]
        }
        let payload = try JSONDecoder().decode(Payload.self, from: Data(contentsOf: jsonURL))
        let expectedLower = payload.lower.mapValues { $0.filter { allowed.contains($0) } }
        let expectedCase = payload.caseSensitive.mapValues { $0.filter { allowed.contains($0) } }

        let jsonStart = Date()
        let (fromJSON, firstSource) = try await load(allowed: allowed)
        let jsonSeconds = Date().timeIntervalSince(jsonStart)
        XCTAssertEqual(firstSource, .json)
        let derivedStart = Date()
        let (fromDerived, secondSource) = try await load(allowed: allowed)
        let derivedSeconds = Date().timeIntervalSince(derivedStart)
        XCTAssertEqual(secondSource, .derivedCache)

        for cache in [fromJSON, fromDerived] {
            let maps = await cache.lexicons()
            XCTAssertEqual(maps.word.count, expectedLower.count)
            XCTAssertEqual(maps.caseSensitive.count, expectedCase.count)
            XCTAssertTrue(maps.word == expectedLower)
            XCTAssertTrue(maps.caseSensitive == expectedCase)
        }
        let size =
            try FileManager.default.attributesOfItem(atPath: try derivedURL(allowed: allowed).path)[.size] as? Int
        print(
            "LexiconAssetCache real us_lexicon_cache.json: JSON load \(Int(jsonSeconds * 1000)) ms (incl. derived write), "
                + "derived load \(Int(derivedSeconds * 1000)) ms, derived file \(size ?? 0) bytes, "
                + "\(expectedLower.count) + \(expectedCase.count) entries")
    }
}
