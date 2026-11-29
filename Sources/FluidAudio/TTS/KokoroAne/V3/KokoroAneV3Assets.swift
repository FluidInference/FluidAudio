#if TTS
import CryptoKit
import Foundation

/// Pinned source-package downloads, compiled locally by the v3 runtime.
/// Kept separate from legacy caches so different checkpoints cannot be mixed.
enum KokoroAneV3Assets {
    /// The pinned `ANE-v3` release. `8707eee7` adds the 100/140/180/240 decoder and fold pairs to `7b391e2d`
    /// (which added the 128-token Albert, the 160-frame decoder and the first `fold/` packages to `6c0750dd`)
    /// in the English manifest alone; the Japanese and Mandarin manifests are still the `6c0750dd` files, so
    /// an existing cache is adopted by ``adoptEarlierRelease(directory:)``.
    static let revision = "8707eee7982d47e7d8010b20af482dff78ef3ca4"
    /// Releases this one only extends (no file changed or removed), newest first: their cache root is
    /// renamed to ``revision`` once instead of being fetched again (200-800 MB per language).
    static let earlierRevisions = [
        "7b391e2db8bb430c1932089b62d6ac4ef4f2ae89", "6c0750dd02ef9d981fb82f147d784a3f171755ee",
    ]
    static let baseRevision = "006395f65025af251858b1ab0a7178a6a1e73f9f"
    /// The fp32 `KokoroVocoder_v2` (#1135) was published after ``baseRevision`` was pinned, so it is
    /// fetched from its own immutable revision (the commit that added it to `ANE`, `ANE-ja` and
    /// `ANE-zh`) into the same `base/` folder; see ``vocoderFloat32Prefix(_:)``.
    static let vocoderFloat32Revision = "89102029b6d998c48a76a613805905a9704f1055"
    static let repository = "FluidInference/kokoro-82m-coreml"
    private static let logger = AppLogger(category: "KokoroAneV3Assets")

    struct File: Codable, Sendable {
        let path: String
        let bytes: Int
        let sha256: String
    }
    struct Manifest: Decodable, Sendable {
        struct Base: Decodable, Sendable {
            let repoId: String
            let revision: String
            let directory: String
            let models: [String]
            enum CodingKeys: String, CodingKey {
                case repoId = "repo_id"
                case revision, directory, models
            }
        }
        let schemaVersion: Int
        let language: String
        let base: Base
        let files: [File]
        enum CodingKeys: String, CodingKey {
            case schemaVersion = "schema_version"
            case language, base, files
        }
    }
    struct TreeFile: Codable, Sendable {
        struct LFS: Codable, Sendable { let oid: String }
        let type: String
        let path: String
        let size: Int?
        let oid: String?
        let lfs: LFS?
    }

    /// The checkpoint whose v3 assets a variant runs on. Spanish and French use the English
    /// ones, as they share the English bundle in the legacy chain: the v3 manifests ship the
    /// same packages for every Kokoro-82M v1.0 language (the Japanese one differs only in its
    /// fixtures), so the two share the English download and cache and bring their own voices.
    static func assetVariant(_ variant: KokoroAneVariant) -> KokoroAneVariant {
        switch variant {
        case .spanish, .french: return .english
        case .english, .japanese, .mandarin: return variant
        }
    }

    static let originalBaseModels: Set<String> = [
        "KokoroAlbert", "KokoroPostAlbert", "KokoroAlignment", "KokoroProsody",
        "KokoroNoise_v2", "KokoroVocoder", "KokoroTail",
    ]

    static func language(_ variant: KokoroAneVariant) -> String {
        switch variant {
        case .english: return "en"
        case .japanese: return "ja"
        case .mandarin: return "zh"
        case .spanish: return "es"
        case .french: return "fr"
        }
    }

    static func prefix(_ variant: KokoroAneVariant) -> String {
        variant == .english ? "ANE-v3" : "ANE-v3/\(language(variant))"
    }

    /// `<Models>/kokoro-82m-coreml/ANE-v3`, one folder per pinned release under it.
    static func releasesDirectory(directory: URL?) throws -> URL {
        let root = try directory ?? TtsCacheDirectory.ensure().appendingPathComponent("Models")
        return root.appendingPathComponent("kokoro-82m-coreml/ANE-v3", isDirectory: true)
    }

    static func cacheDirectory(variant: KokoroAneVariant, directory: URL?) throws -> URL {
        try releasesDirectory(directory: directory)
            .appendingPathComponent("\(revision)/\(language(assetVariant(variant)))")
    }

    /// One-time migration from an ``earlierRevisions`` cache: when `ANE-v3/<revision>/` does not exist
    /// yet and `ANE-v3/<earlier>/` does, the earlier root is renamed, every language in it at once; the
    /// newest earlier root found is taken, so a cache two releases old moves straight to ``revision``.
    /// Correct because the current release only adds files to the earlier one: the base stages and
    /// voices come from ``baseRevision`` either way, ``ensure(variant:directory:fastVocoder:foldedGenerator:fp32Vocoder:)``
    /// re-fetches the manifest and verifies every file it keeps against the new hashes (a compiled bundle
    /// stands for its source, #1043). A rename that fails leaves the cache to be filled from scratch.
    /// Returns the adopted revision, `nil` when nothing was renamed.
    @discardableResult
    static func adoptEarlierRelease(directory: URL?) throws -> String? {
        let releases = try releasesDirectory(directory: directory)
        let current = releases.appendingPathComponent(revision, isDirectory: true)
        guard !FileManager.default.fileExists(atPath: current.path) else { return nil }
        for earlier in earlierRevisions {
            let source = releases.appendingPathComponent(earlier, isDirectory: true)
            var isDirectory: ObjCBool = false
            guard FileManager.default.fileExists(atPath: source.path, isDirectory: &isDirectory), isDirectory.boolValue
            else { continue }
            do {
                try FileManager.default.moveItem(at: source, to: current)
            } catch {
                // A concurrent load may have renamed it first; anything else means a fresh download.
                guard !FileManager.default.fileExists(atPath: current.path) else { return nil }
                logger.warning(
                    "Could not adopt the ANE-v3 \(earlier.prefix(8)) cache for release \(revision.prefix(8)) "
                        + "(\(error.localizedDescription)); fetching it afresh")
                return nil
            }
            logger.info(
                "Adopted the ANE-v3 \(earlier.prefix(8)) cache for release \(revision.prefix(8)): \(current.path)")
            return earlier
        }
        return nil
    }

    static func validatePath(_ path: String) throws {
        guard !path.isEmpty, !path.hasPrefix("/"), !path.contains("\\"),
            !path.contains("?"), !path.contains("#"), !path.contains("%"),
            path.split(separator: "/", omittingEmptySubsequences: false).allSatisfy({
                !$0.isEmpty && $0 != "." && $0 != ".."
            })
        else { throw KokoroAneError.downloadFailed("Unsafe asset path: \(path)") }
    }

    static func remoteURL(_ path: String, revision: String) throws -> URL {
        try validatePath(path)
        guard let url = URL(string: "\(ModelRegistry.baseURL)/\(repository)/resolve/\(revision)/\(path)") else {
            throw KokoroAneError.downloadFailed("Invalid asset URL")
        }
        return url
    }

    static func fetch(_ path: String, revision: String) async throws -> Data {
        try await ModelHub.fetchFile(
            from: remoteURL(path, revision: revision), description: "Kokoro ANE-v3 \(path)")
    }

    static func matches(_ data: Data, file: File) -> Bool {
        data.count == file.bytes && SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() == file.sha256
    }

    /// A compiled bundle is load-ready when its directory holds
    /// `coremldata.bin`. `KokoroAneV3Pipeline` publishes each bundle with a
    /// single atomic rename, so the marker alone proves the compile landed;
    /// a `<name>.mlmodelc.<uuid>` staging copy or an empty directory does not.
    /// (`ModelCache.validateCompiledModelLayout` also checks the program files,
    /// which a downloaded bundle can be missing.)
    static func isCompiledBundle(at url: URL) -> Bool {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory), isDirectory.boolValue
        else { return false }
        return FileManager.default.fileExists(atPath: url.appendingPathComponent("coremldata.bin").path)
    }

    /// For a file inside a source package (`fast/KokoroAlbert_32.mlpackage/Manifest.json`,
    /// `base/KokoroAlbert.mlpackage/Data/...`), the sibling compiled bundle the
    /// pipeline writes (`<root>/fast/KokoroAlbert_32.mlmodelc`). `nil` for any
    /// file outside a `.mlpackage`: loose assets, and the published compiled
    /// bundles (Prosody_v2, Tail_v2, zh Noise_v2, Vocoder_v2) that have no source.
    static func compiledBundleURL(forSourceFile path: String, root: URL) -> URL? {
        guard let range = path.range(of: ".mlpackage/") else { return nil }
        return root.appendingPathComponent(String(path[..<range.lowerBound]) + ".mlmodelc")
    }

    /// `KokoroAneV3Pipeline` compiles each source `.mlpackage` once and loads
    /// only the sibling `.mlmodelc` on every later launch; the source is never
    /// read again. Once that bundle exists, `ensure` skips hashing and
    /// refetching the source (#1043), which also lets an app delete the
    /// `.mlpackage` sources after the first load. Deleting the compiled bundle
    /// instead makes the next load fetch and compile the source again.
    static func hasCompiledBundle(forSourceFile path: String, root: URL) -> Bool {
        guard let bundle = compiledBundleURL(forSourceFile: path, root: root) else { return false }
        return isCompiledBundle(at: bundle)
    }

    /// Keep `<root>/<relative>` matching its pinned hash: reuse a verified local
    /// copy, otherwise fetch, verify and write it atomically. Files inside a
    /// source package whose compiled bundle already exists are skipped.
    private static func ensureFile(
        _ relative: String, root: URL,
        fetch: () async throws -> Data, matches: (Data) -> Bool
    ) async throws {
        try Task.checkCancellation()
        if hasCompiledBundle(forSourceFile: relative, root: root) { return }
        let target = root.appendingPathComponent(relative)
        if let cached = try? Data(contentsOf: target, options: .mappedIfSafe), matches(cached) {
            return
        }
        let bytes = try await fetch()
        guard matches(bytes) else {
            throw KokoroAneError.downloadFailed("Checksum mismatch: \(relative)")
        }
        try FileManager.default.createDirectory(
            at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        try bytes.write(to: target, options: .atomic)
    }

    /// Assets only the fast vocoder uses: the masked decoder buckets, the
    /// SourceGenerator package and its native-source parameters. A Metal-free
    /// routing without the folded generator never loads them (#1103), so it
    /// neither fetches nor re-hashes them.
    static func isFastVocoderFile(_ path: String) -> Bool {
        isDecoderFile(path) || isSourceGeneratorFile(path)
    }

    /// The masked decoder buckets and the native-source parameters, which the
    /// fast vocoder (GPU route) and the folded ANE generator (Metal-free route) share.
    static func isDecoderFile(_ path: String) -> Bool {
        path.hasPrefix("decoder/") || path == "fast/native-source.json"
    }

    /// The SourceGenerator package: the fast vocoder's dynamic-shape GPU generator,
    /// which the folded generator replaces on a Metal-free routing.
    static func isSourceGeneratorFile(_ path: String) -> Bool {
        path.hasPrefix("fast/KokoroSourceGenerator.mlpackage/")
    }

    /// The fold packages (`fold/KokoroGeneratorFold_<bucket>`), the Metal-free route's all-ANE
    /// generator. The GPU route, whose SourceGenerator replaces them, neither fetches nor re-hashes them.
    static func isFoldedGeneratorFile(_ path: String) -> Bool {
        path.hasPrefix("fold/")
    }

    /// Decoder buckets (acoustic frames) whose `decoder/KokoroDecoderPre_<bucket>` and
    /// `fold/KokoroGeneratorFold_<bucket>` pairs the English manifest pins at ``revision``: every 20 frames
    /// (0.5 s) from 100 to 200, then 240 (6 s). `KokoroAneV3Pipeline` discovers every pair in the cache
    /// and loads each on first use, and the text API packs sentences up to the largest one. Exported by
    /// model-lab `models/kokoro-ane-fold` with the published 120/160/200 recipe (fold latency 0.26 ms per
    /// frame, no fixed cost, M5 Pro).
    static let bucketPairs = [100, 120, 140, 160, 180, 200, 240]

    /// The fold packages the English manifest pins at ``revision``, one per bucket in ``bucketPairs``.
    static let foldPackages = bucketPairs.map { "fold/KokoroGeneratorFold_\($0)" }

    /// Source packages a manifest must pin. Every language has the original five; the English manifest
    /// (shared by Spanish and French) also pins the 128-token Albert (since `7b391e2d`) and the decoder and
    /// fold packages of every bucket in ``bucketPairs`` (the seven pairs since `8707eee7`). The Japanese
    /// manifest predates them, and Mandarin runs a different checkpoint (v1.1-zh), which the fold packages
    /// do not hold. Any other `decoder/` or `fold/` package a manifest lists is fetched too
    /// (``selectedFiles(_:fastVocoder:foldedGenerator:)``), and any pair on disk is served, so a later
    /// release can add buckets without a code change here beyond the pin.
    static func requiredPackages(language: String) -> [String] {
        let shared = [
            "fast/KokoroAlbert_32", "fast/KokoroAlbert_64", "fast/KokoroSourceGenerator",
            "decoder/KokoroDecoderPre_120", "decoder/KokoroDecoderPre_200",
        ]
        guard language == "en" else { return shared }
        let decoders = bucketPairs.map { "decoder/KokoroDecoderPre_\($0)" }.filter { !shared.contains($0) }
        return shared + ["fast/KokoroAlbert_128"] + decoders + foldPackages
    }

    /// Manifest files a routing needs, besides `vocab.json` and the bundled voices: `fastVocoder` (GPU
    /// route) takes the Albert buckets, the decoders and the SourceGenerator, never the fold packages;
    /// `foldedGenerator` (Metal-free route) takes the Albert buckets, the decoders and the fold packages,
    /// not the SourceGenerator; the base chain takes the Albert buckets alone.
    static func selectedFiles(_ manifest: Manifest, fastVocoder: Bool, foldedGenerator: Bool = false) throws -> [File] {
        guard manifest.schemaVersion == 1 else { throw KokoroAneError.downloadFailed("Unsupported v3 manifest") }
        for file in manifest.files { try validatePath(file.path) }
        let selected = manifest.files.filter {
            ["fast/", "decoder/", "fold/"].contains(where: $0.path.hasPrefix) && $0.path.contains(".mlpackage/")
                || $0.path == "fast/native-source.json" || $0.path == "vocab.json"
                || (!$0.path.contains("/") && $0.path.hasSuffix(".bin"))
        }
        guard Set(selected.map(\.path)).count == selected.count,
            selected.contains(where: { $0.path == "fast/native-source.json" }),
            requiredPackages(language: manifest.language).allSatisfy({ name in
                selected.contains(where: { $0.path == name + ".mlpackage/Manifest.json" })
            })
        else { throw KokoroAneError.downloadFailed("Incomplete v3 manifest") }
        if fastVocoder { return selected.filter { !isFoldedGeneratorFile($0.path) } }
        if foldedGenerator { return selected.filter { !isSourceGeneratorFile($0.path) } }
        return selected.filter { !isFastVocoderFile($0.path) && !isFoldedGeneratorFile($0.path) }
    }

    /// SHA-256 of the variant's `manifest.json` at ``revision``. Only the English manifest changed in
    /// `8707eee7` (152 entries, 128 in `7b391e2d`); the Japanese and Mandarin ones are the `6c0750dd` files.
    static func manifestHash(_ variant: KokoroAneVariant) -> String {
        switch assetVariant(variant) {
        case .english, .spanish, .french:
            return "8c832ff9daa04c638ec32e39a3edf795612a63e13ff102181e69a918a2551367"
        case .japanese: return "588ef27b57d604b66f4b45a13f1ec2d03f42dbf2df64bae09574c586bf3a58db"
        case .mandarin: return "b27d67089f99d4de1d965d349a619c04d08acf1a16e917223864ae479c0f9702"
        }
    }

    /// Fetches, verifies and keeps the variant's cache (``cacheDirectory(variant:directory:)``) for a
    /// routing (``selectedFiles(_:fastVocoder:foldedGenerator:)``): `foldedGenerator` adds the decoders
    /// and the `fold/` packages of the Metal-free route, `fp32Vocoder` the published `KokoroVocoder_v2`
    /// compiled bundle, from ``vocoderFloat32Revision``, to the base stages (``KokoroAneVocoderPrecision``).
    /// An ``earlierRevisions`` cache is adopted first (``adoptEarlierRelease(directory:)``).
    static func ensure(
        variant: KokoroAneVariant, directory: URL?, fastVocoder: Bool, foldedGenerator: Bool = false,
        fp32Vocoder: Bool = false
    ) async throws -> URL {
        let assets = assetVariant(variant)
        try adoptEarlierRelease(directory: directory)
        let root = try cacheDirectory(variant: variant, directory: directory)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let manifestURL = root.appendingPathComponent("manifest.json")
        let expectedHash = manifestHash(assets)
        var data = (try? Data(contentsOf: manifestURL)) ?? Data()
        if SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() != expectedHash {
            data = try await fetch("\(prefix(assets))/manifest.json", revision: revision)
        }
        guard SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == expectedHash else {
            throw KokoroAneError.downloadFailed("Invalid pinned v3 manifest checksum")
        }
        let manifest = try JSONDecoder().decode(Manifest.self, from: data)
        guard manifest.language == language(assets), manifest.base.repoId == repository,
            manifest.base.revision == baseRevision,
            manifest.base.directory == (assets == .mandarin ? "ANE-zh" : "ANE"),
            Set(manifest.base.models) == originalBaseModels
        else { throw KokoroAneError.downloadFailed("Unexpected v3 checkpoint dependencies") }
        for file in try selectedFiles(manifest, fastVocoder: fastVocoder, foldedGenerator: foldedGenerator) {
            try await ensureFile(
                file.path, root: root,
                fetch: { try await fetch("\(prefix(assets))/\(file.path)", revision: revision) },
                matches: { matches($0, file: file) })
        }
        for file in try await baseIndex(manifest: manifest, root: root) {
            try await ensureFile(
                "base/" + String(file.path.dropFirst(manifest.base.directory.count + 1)), root: root,
                fetch: { try await fetch(file.path, revision: baseRevision) },
                matches: { matches($0, treeFile: file) })
        }
        if fp32Vocoder {
            let index = try await pinnedIndex(
                directory: manifest.base.directory, revision: vocoderFloat32Revision,
                prefixes: [vocoderFloat32Prefix(manifest)], cache: "vocoder-v2-index-v3.json", root: root)
            for file in index {
                try await ensureFile(
                    "base/" + String(file.path.dropFirst(manifest.base.directory.count + 1)), root: root,
                    fetch: { try await fetch(file.path, revision: vocoderFloat32Revision) },
                    matches: { matches($0, treeFile: file) })
            }
        }
        if assets == .english {
            let file = File(
                path: "vocab.json", bytes: 1416,
                sha256: "8d65b0188b77eafc60751dac42bbac7ab5f5685074af44db91d1877b42dc1d7c")
            let vocab = root.appendingPathComponent(file.path)
            let cached = (try? Data(contentsOf: vocab)) ?? Data()
            if !matches(cached, file: file) {
                let bytes = try await fetch("ANE/vocab.json", revision: baseRevision)
                guard matches(bytes, file: file) else {
                    throw KokoroAneError.downloadFailed("Invalid English vocab checksum")
                }
                try bytes.write(to: vocab, options: .atomic)
            }
        }

        _ = try await ensureVoice(variant.defaultVoice, variant: variant, root: root)
        try data.write(to: manifestURL, options: .atomic)
        return root
    }

    static func matches(_ data: Data, treeFile file: TreeFile) -> Bool {
        guard data.count == file.size else { return false }
        if let lfs = file.lfs {
            return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() == lfs.oid
        }
        var blob = Data("blob \(data.count)\0".utf8)
        blob.append(data)
        return Insecure.SHA1.hash(data: blob).map { String(format: "%02x", $0) }.joined() == file.oid
    }

    /// Folders of the base stages v3 loads. Alignment runs natively (`KokoroAneV3Alignment`,
    /// #1172), so its graph is neither fetched nor required, and a cache whose sources were
    /// deleted after compiling starts offline.
    static func basePackagePrefixes(_ manifest: Manifest) -> [String] {
        // Adopt the SDK's fp32 prosody and COLA-corrected tail from the same
        // immutable revision. Their source packages are not published. Mandarin
        // Noise_v2 also has an incomplete source package, so use its compiled bundle.
        manifest.base.models.filter { $0 != "KokoroAlignment" }.map { original in
            let name = original == "KokoroProsody" || original == "KokoroTail" ? original + "_v2" : original
            let compiled =
                name == "KokoroProsody_v2" || name == "KokoroTail_v2"
                || (manifest.base.directory == "ANE-zh" && name == "KokoroNoise_v2")
            return "\(manifest.base.directory)/\(name).\(compiled ? "mlmodelc" : "mlpackage")/"
        }
    }

    /// The published compiled fp32 Vocoder next to the variant's base stages, at ``vocoderFloat32Revision``.
    static func vocoderFloat32Prefix(_ manifest: Manifest) -> String {
        "\(manifest.base.directory)/KokoroVocoder_v2.mlmodelc/"
    }

    private static func baseIndex(manifest: Manifest, root: URL) async throws -> [TreeFile] {
        try await pinnedIndex(
            directory: manifest.base.directory, revision: baseRevision, prefixes: basePackagePrefixes(manifest),
            cache: "base-index-v3.json", root: root)
    }

    /// The files under `prefixes` in the repository tree of `directory` at `revision`, listed once and
    /// kept in `<root>/<cache>`; throws when a prefix lacks the files its bundle kind needs.
    private static func pinnedIndex(
        directory: String, revision: String, prefixes: [String], cache cacheName: String, root: URL
    ) async throws -> [TreeFile] {
        let cache = root.appendingPathComponent(cacheName)
        let all: [TreeFile]
        if let data = try? Data(contentsOf: cache), let cached = try? JSONDecoder().decode([TreeFile].self, from: data)
        {
            all = cached
        } else {
            var items: [TreeFile] = []
            var next: URL? = try ModelRegistry.apiModels(
                repository, "tree/\(revision)/\(directory)?recursive=true&limit=1000")
            var visited = Set<URL>()
            while let url = next {
                guard visited.insert(url).inserted else {
                    throw KokoroAneError.downloadFailed("Repeated asset listing page")
                }
                let (data, response) = try await ModelHub.fetchWithAuth(from: url)
                guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                    throw KokoroAneError.downloadFailed("Unable to list pinned base packages")
                }
                items += try JSONDecoder().decode([TreeFile].self, from: data)
                next = HFClient.nextPageURL(from: http)
                if let next, !next.absoluteString.hasPrefix(ModelRegistry.baseURL + "/api/models/" + repository + "/") {
                    throw KokoroAneError.downloadFailed("Invalid pagination URL")
                }
            }
            all = items
        }
        let selected = all.filter { item in item.type == "file" && prefixes.contains(where: { item.path.hasPrefix($0) })
        }
        for item in selected { try validatePath(item.path) }
        guard
            prefixes.allSatisfy({ prefix in
                let required =
                    prefix.hasSuffix(".mlmodelc/")
                    ? ["coremldata.bin", "model.mil", "weights/weight.bin"]
                    : [
                        "Manifest.json", "Data/com.apple.CoreML/model.mlmodel",
                        "Data/com.apple.CoreML/weights/weight.bin",
                    ]
                return required.allSatisfy { file in selected.contains(where: { $0.path == prefix + file }) }
            })
        else {
            throw KokoroAneError.downloadFailed("Pinned base packages are incomplete")
        }
        try JSONEncoder().encode(selected).write(to: cache, options: .atomic)
        return selected
    }

    static func validateVoice(_ voice: String, variant: KokoroAneVariant) throws {
        let prefixes: [String]
        switch variant {
        case .english: prefixes = ["af_", "am_", "bf_", "bm_"]
        case .japanese: prefixes = ["jf_", "jm_"]
        case .mandarin: prefixes = ["zf_", "zm_"]
        case .spanish: prefixes = ["ef_", "em_"]
        case .french: prefixes = ["ff_"]
        }
        guard prefixes.contains(where: voice.hasPrefix),
            voice.utf8.allSatisfy({ (48...57).contains($0) || (97...122).contains($0) || $0 == 95 })
        else {
            throw KokoroAneError.invalidVoicePack("Voice '\(voice)' does not belong to \(variant.rawValue)")
        }
    }

    static func decodeVoiceRows(_ json: Data) throws -> Data {
        let rows = try JSONDecoder().decode([String: [Float]].self, from: json)
        var output = Data(capacity: 510 * 256 * 4)
        for index in 1...KokoroAneConstants.voicePackRows {
            guard let row = rows[String(index)], row.count == KokoroAneConstants.voicePackCols,
                row.allSatisfy(\.isFinite)
            else {
                throw KokoroAneError.invalidVoicePack("Invalid voice row \(index)")
            }
            for value in row {
                var bits = value.bitPattern.littleEndian
                withUnsafeBytes(of: &bits) { output.append(contentsOf: $0) }
            }
        }
        return output
    }

    static func validVoiceData(_ data: Data) -> Bool {
        guard data.count == KokoroAneConstants.voicePackRows * KokoroAneConstants.voicePackCols * 4 else {
            return false
        }
        return data.withUnsafeBytes { bytes in
            stride(from: 0, to: bytes.count, by: 4).allSatisfy {
                Float(bitPattern: UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: $0, as: UInt32.self)))
                    .isFinite
            }
        }
    }

    static func ensureVoice(_ voice: String, variant: KokoroAneVariant, root: URL) async throws -> URL {
        try validateVoice(voice, variant: variant)
        let bundled = root.appendingPathComponent("\(voice).bin")
        if let bytes = try? Data(contentsOf: bundled), validVoiceData(bytes) { return bundled }
        let local = root.appendingPathComponent("voices/\(voice).bin")
        if let bytes = try? Data(contentsOf: local), validVoiceData(bytes) { return local }
        let folder: String
        switch variant {
        case .english, .spanish, .french: folder = "ANE"
        case .japanese: folder = "ANE-ja/voices"
        case .mandarin: folder = "ANE-zh/voices"
        }
        let data: Data
        if assetVariant(variant) == .english && voice != KokoroAneVariant.english.defaultVoice {
            // The original English repository publishes the other voices, Spanish and French
            // included, as numbered JSON rows 1...510 (row 1 corresponds to phoneme length 1).
            let json = try await fetch("voices/\(voice).json", revision: baseRevision)
            data = try decodeVoiceRows(json)
        } else {
            data = try await fetch("\(folder)/\(voice).bin", revision: baseRevision)
        }
        guard validVoiceData(data) else {
            throw KokoroAneError.invalidVoicePack("Invalid downloaded voice size")
        }
        try FileManager.default.createDirectory(
            at: local.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: local, options: .atomic)
        return local
    }
}
#endif
