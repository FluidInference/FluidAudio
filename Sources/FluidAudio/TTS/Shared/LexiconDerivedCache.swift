#if TTS
import CryptoKit
import Foundation

/// Compact on-disk form of a filtered Misaki lexicon, written next to the JSON
/// it was derived from so later launches skip the JSON decode.
///
/// ``LexiconAssetCache`` JSON-decodes `us_lexicon_cache.json` (10 MB, 188k
/// entries; ~470 ms on an M5 Pro, +100 MB transient) and filters every phoneme
/// list to the backend's vocab. The derived cache stores that filtered result
/// as flat bytes with the phoneme tokens interned, so a load is one pass over
/// ~4 MB and two dictionary fills. The file name carries the first 16 hex
/// digits of two SHA-256 digests, of the JSON bytes and of the allowed-token
/// set, and the header repeats both in full, so a changed lexicon or another
/// backend's vocab never reads a stale cache. A body digest catches truncation
/// and bit flips; any mismatch or malformed byte makes ``load(from:key:)``
/// return nil and the caller re-derives from the JSON.
///
/// Layout, little-endian: magic `FALX`, format version u32, JSON SHA-256
/// (32 B), filter SHA-256 (32 B), body SHA-256 (32 B); body: token table
/// (count u32, each u8 length + UTF-8), index width u8 (1 or 2), the lower
/// section, the case-sensitive section. A section is count u32 then entries
/// of key (u16 length + UTF-8), token count u16, token indexes.
enum LexiconDerivedCache {

    private static let logger = AppLogger(category: "LexiconDerivedCache")
    private static let magic: [UInt8] = Array("FALX".utf8)
    private static let digestLength = 32
    static let formatVersion: UInt32 = 1

    typealias Maps = (lower: [String: [String]], caseSensitive: [String: [String]])

    /// One derivation: the JSON bytes it came from and the token filter applied.
    struct Key: Equatable, Sendable {
        let jsonDigest: [UInt8]
        let filterDigest: [UInt8]

        init(json: Data, allowedTokens: Set<String>) {
            jsonDigest = Array(SHA256.hash(data: json))
            var hasher = SHA256()
            for token in allowedTokens.sorted() {
                let utf8 = Array(token.utf8)
                hasher.update(data: Self.littleEndianBytes(UInt32(utf8.count)))
                hasher.update(data: utf8)
            }
            filterDigest = Array(hasher.finalize())
        }

        /// `<json16>-<filter16>`: the digests' first 16 hex digits.
        var fileTag: String { "\(Self.hex(jsonDigest.prefix(8)))-\(Self.hex(filterDigest.prefix(8)))" }

        private static func hex<S: Sequence>(_ bytes: S) -> String where S.Element == UInt8 {
            bytes.map { String(format: "%02x", $0) }.joined()
        }

        private static func littleEndianBytes(_ value: UInt32) -> [UInt8] {
            withUnsafeBytes(of: value.littleEndian) { Array($0) }
        }
    }

    /// `<stem>.derived-<json16>-<filter16>.bin` in the JSON's directory.
    static func url(for jsonURL: URL, key: Key) -> URL {
        jsonURL.deletingLastPathComponent()
            .appendingPathComponent("\(stem(of: jsonURL)).derived-\(key.fileTag).bin")
    }

    private static func stem(of jsonURL: URL) -> String {
        jsonURL.deletingPathExtension().lastPathComponent
    }

    // MARK: - Load

    /// The maps stored at `url`, or nil when the file is missing, was derived
    /// from other JSON bytes or another token filter, or fails validation.
    static func load(from url: URL, key: Key) -> Maps? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        do {
            let data = try Data(contentsOf: url, options: .mappedIfSafe)
            return try decode(data, key: key)
        } catch {
            logger.warning("Ignoring derived lexicon cache \(url.lastPathComponent): \(error.localizedDescription)")
            return nil
        }
    }

    enum DecodeError: Error, LocalizedError, Equatable {
        case truncated
        case badMagic
        case unsupportedVersion(UInt32)
        case keyMismatch
        case bodyDigestMismatch
        case badIndexWidth(UInt8)
        case badTokenIndex
        case trailingBytes

        var errorDescription: String? {
            switch self {
            case .truncated: return "truncated"
            case .badMagic: return "not a derived lexicon cache"
            case .unsupportedVersion(let version): return "format version \(version) is not \(formatVersion)"
            case .keyMismatch: return "derived from other JSON bytes or another token filter"
            case .bodyDigestMismatch: return "body digest mismatch"
            case .badIndexWidth(let width): return "token index width \(width)"
            case .badTokenIndex: return "token index out of range"
            case .trailingBytes: return "trailing bytes after the last section"
            }
        }
    }

    static func decode(_ data: Data, key: Key) throws -> Maps {
        try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Maps in
            var reader = Reader(bytes: raw)
            guard Array(try reader.take(magic.count)) == magic else { throw DecodeError.badMagic }
            let version = try reader.u32()
            guard version == formatVersion else { throw DecodeError.unsupportedVersion(version) }
            let jsonDigest = Array(try reader.take(digestLength))
            let filterDigest = Array(try reader.take(digestLength))
            guard jsonDigest == key.jsonDigest, filterDigest == key.filterDigest else {
                throw DecodeError.keyMismatch
            }
            let bodyDigest = Array(try reader.take(digestLength))
            let body = UnsafeRawBufferPointer(rebasing: raw[reader.offset...])
            guard Array(SHA256.hash(data: body)) == bodyDigest else { throw DecodeError.bodyDigestMismatch }

            let tokenCount = try reader.count(minimumBytesPerItem: 1)
            var table: [String] = []
            table.reserveCapacity(tokenCount)
            for _ in 0..<tokenCount {
                table.append(try reader.string(Int(try reader.u8())))
            }
            let width = try reader.u8()
            guard width == 1 || width == 2 else { throw DecodeError.badIndexWidth(width) }

            let lower = try section(&reader, table: table, width: width)
            let caseSensitive = try section(&reader, table: table, width: width)
            guard reader.offset == raw.count else { throw DecodeError.trailingBytes }
            return (lower, caseSensitive)
        }
    }

    private static func section(_ reader: inout Reader, table: [String], width: UInt8) throws -> [String: [String]] {
        let count = try reader.count(minimumBytesPerItem: 4)
        var map = [String: [String]](minimumCapacity: count)
        for _ in 0..<count {
            let word = try reader.string(Int(try reader.u16()))
            let tokenCount = Int(try reader.u16())
            var tokens: [String] = []
            tokens.reserveCapacity(tokenCount)
            for _ in 0..<tokenCount {
                let index = width == 1 ? Int(try reader.u8()) : Int(try reader.u16())
                guard index < table.count else { throw DecodeError.badTokenIndex }
                tokens.append(table[index])
            }
            map[word] = tokens
        }
        return map
    }

    private struct Reader {
        let bytes: UnsafeRawBufferPointer
        var offset = 0

        var remaining: Int { bytes.count - offset }

        mutating func take(_ count: Int) throws -> UnsafeRawBufferPointer {
            guard count >= 0, count <= remaining else { throw DecodeError.truncated }
            defer { offset += count }
            return UnsafeRawBufferPointer(rebasing: bytes[offset..<offset + count])
        }

        mutating func u8() throws -> UInt8 {
            try take(1)[0]
        }

        mutating func u16() throws -> UInt16 {
            let b = try take(2)
            return UInt16(b[0]) | UInt16(b[1]) << 8
        }

        mutating func u32() throws -> UInt32 {
            let b = try take(4)
            return UInt32(b[0]) | UInt32(b[1]) << 8 | UInt32(b[2]) << 16 | UInt32(b[3]) << 24
        }

        /// A u32 item count that the remaining bytes can actually hold, so a
        /// corrupt count never drives a huge allocation.
        mutating func count(minimumBytesPerItem: Int) throws -> Int {
            let count = Int(try u32())
            guard count <= remaining / minimumBytesPerItem else { throw DecodeError.truncated }
            return count
        }

        mutating func string(_ byteCount: Int) throws -> String {
            String(decoding: try take(byteCount), as: UTF8.self)
        }
    }

    // MARK: - Write

    /// Best-effort atomic write of `maps` to `url`; failures (read-only
    /// directory, limits exceeded) are logged, never thrown. Derived caches of
    /// the same JSON stem whose JSON digest differs are removed, since that
    /// lexicon file has been replaced.
    static func write(_ maps: Maps, key: Key, to url: URL) {
        let data: Data
        do {
            data = try encode(maps, key: key)
            try data.write(to: url, options: .atomic)
        } catch {
            logger.info("Not caching the derived lexicon \(url.lastPathComponent): \(error.localizedDescription)")
            return
        }
        logger.info("Wrote derived lexicon cache \(url.lastPathComponent) (\(data.count) bytes)")
        removeStaleSiblings(of: url, key: key)
    }

    enum EncodeError: Error, LocalizedError, Equatable {
        case limitExceeded(String)

        var errorDescription: String? {
            switch self {
            case .limitExceeded(let what): return "\(what) exceeds the format limit"
            }
        }
    }

    static func encode(_ maps: Maps, key: Key) throws -> Data {
        var tokenSet: Set<String> = []
        for tokens in maps.lower.values { tokenSet.formUnion(tokens) }
        for tokens in maps.caseSensitive.values { tokenSet.formUnion(tokens) }
        let table = tokenSet.sorted()
        guard table.count <= Int(UInt16.max) else { throw EncodeError.limitExceeded("token table") }
        var index: [String: Int] = [:]
        index.reserveCapacity(table.count)
        for (i, token) in table.enumerated() { index[token] = i }
        let width: UInt8 = table.count <= Int(UInt8.max) + 1 ? 1 : 2

        var body = Writer()
        body.u32(UInt32(table.count))
        for token in table {
            guard token.utf8.count <= Int(UInt8.max) else { throw EncodeError.limitExceeded("token length") }
            body.u8(UInt8(token.utf8.count))
            body.bytes(token.utf8)
        }
        body.u8(width)
        try section(maps.lower, into: &body, index: index, width: width)
        try section(maps.caseSensitive, into: &body, index: index, width: width)

        var file = Writer()
        file.bytes(magic)
        file.u32(formatVersion)
        file.bytes(key.jsonDigest)
        file.bytes(key.filterDigest)
        file.bytes(SHA256.hash(data: body.storage))
        file.bytes(body.storage)
        return Data(file.storage)
    }

    private static func section(
        _ map: [String: [String]], into writer: inout Writer, index: [String: Int], width: UInt8
    ) throws {
        guard map.count <= Int(UInt32.max) else { throw EncodeError.limitExceeded("entry count") }
        writer.u32(UInt32(map.count))
        for (word, tokens) in map {
            guard word.utf8.count <= Int(UInt16.max) else { throw EncodeError.limitExceeded("word length") }
            guard tokens.count <= Int(UInt16.max) else { throw EncodeError.limitExceeded("phoneme count") }
            writer.u16(UInt16(word.utf8.count))
            writer.bytes(word.utf8)
            writer.u16(UInt16(tokens.count))
            for token in tokens {
                // Every token was collected into the table above.
                let i = index[token] ?? 0
                if width == 1 { writer.u8(UInt8(i)) } else { writer.u16(UInt16(i)) }
            }
        }
    }

    private struct Writer {
        var storage: [UInt8] = []

        mutating func u8(_ value: UInt8) {
            storage.append(value)
        }

        mutating func u16(_ value: UInt16) {
            storage.append(UInt8(truncatingIfNeeded: value))
            storage.append(UInt8(truncatingIfNeeded: value >> 8))
        }

        mutating func u32(_ value: UInt32) {
            for shift in stride(from: 0, to: 32, by: 8) {
                storage.append(UInt8(truncatingIfNeeded: value >> UInt32(shift)))
            }
        }

        mutating func bytes<S: Sequence>(_ sequence: S) where S.Element == UInt8 {
            storage.append(contentsOf: sequence)
        }
    }

    /// Removes `<stem>.derived-*.bin` siblings whose JSON digest is not `key`'s.
    /// Caches of the same JSON for other token filters (other backends) stay.
    private static func removeStaleSiblings(of url: URL, key: Key) {
        let directory = url.deletingLastPathComponent()
        let name = url.lastPathComponent
        let suffix = ".derived-\(key.fileTag).bin"
        guard name.hasSuffix(suffix) else { return }
        let prefix = "\(name.dropLast(suffix.count)).derived-"
        let currentJsonTag = String(key.fileTag.prefix(16))
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: directory.path) else { return }
        for name in names where name.hasPrefix(prefix) && name.hasSuffix(".bin") && name != url.lastPathComponent {
            let tag = name.dropFirst(prefix.count)
            guard tag.count > 16, !tag.hasPrefix(currentJsonTag) else { continue }
            let stale = directory.appendingPathComponent(name)
            if (try? FileManager.default.removeItem(at: stale)) != nil {
                logger.info("Removed stale derived lexicon cache \(name)")
            }
        }
    }
}
#endif
