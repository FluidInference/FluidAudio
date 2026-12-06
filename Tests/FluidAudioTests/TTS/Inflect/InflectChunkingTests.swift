import XCTest

@testable import FluidAudio

/// Model-free check that `InflectManager.synthesize(ipa:)` never builds a chunk
/// the synthesizer rejects for exceeding the 512-token encoder axis (#1227).
final class InflectChunkingTests: XCTestCase {

    private func assertChunksFitEncoder(_ ipa: String, file: StaticString = #filePath, line: UInt = #line) {
        let chunks = InflectManager.phonemeChunks(ipa)
        XCTAssertGreaterThan(chunks.count, 1, file: file, line: line)
        for chunk in chunks {
            XCTAssertLessThanOrEqual(
                InflectSymbols.encode(chunk).count, InflectConstants.encoderTokens, file: file, line: line)
        }
        let speakable = { (text: String) in text.unicodeScalars.filter { !$0.properties.isWhitespace }.map { $0 } }
        XCTAssertEqual(speakable(chunks.joined()), speakable(ipa), file: file, line: line)
    }

    func testSyllabicConsonantsInWordsFitEncoder() {
        // `n̩` and `l̩` are one Character but two symbols each.
        let phrase = "ə ˈlɪtl̩ ˈkɒtn̩ ˈbʌtn̩ ənd ə ˈbɒtl̩"
        assertChunksFitEncoder(Array(repeating: phrase, count: 10).joined(separator: " "))
    }

    func testUnbrokenSyllabicRunFitsEncoder() {
        assertChunksFitEncoder(String(repeating: "n\u{0329}", count: 128))
    }
}
