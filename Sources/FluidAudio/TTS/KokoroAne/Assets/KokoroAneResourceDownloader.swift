#if TTS
import Foundation

/// Downloads the laishere/kokoro 7-stage CoreML chain + auxiliary files
/// (`vocab.json`, voice packs) from HuggingFace.
public enum KokoroAneResourceDownloader {

    private static let logger = AppLogger(category: "KokoroAneResourceDownloader")

    /// Default cache subdirectory under the platform cache root.
    /// Resolves to `~/.cache/fluidaudio/Models/` on macOS,
    /// `<App caches>/fluidaudio/Models/` on iOS.
    public static let modelsSubdirectory = "Models"

    /// Resolve a variant's cache directory without downloading its CoreML
    /// chain. Auxiliary frontends use this to remain independently lazy.
    static func repositoryDirectory(
        variant: KokoroAneVariant,
        directory: URL? = nil
    ) throws -> URL {
        let modelsDirectory = try directory ?? defaultModelsDirectory()
        return modelsDirectory.appendingPathComponent(variant.repo.folderName)
    }

    /// Ensure all required mlmodelc + vocab + default voice files are present.
    /// Returns the repo directory containing them.
    ///
    /// - Parameter additionalModelNames: Opt-in bundles fetched on top of the
    ///   variant's required set (e.g. the fp32 Vocoder, #1135).
    @discardableResult
    public static func ensureModels(
        variant: KokoroAneVariant = .english,
        directory: URL? = nil,
        additionalModelNames: Set<String> = [],
        progressHandler: ProgressHandler? = nil
    ) async throws -> URL {
        let modelsDirectory = try directory ?? defaultModelsDirectory()
        let repo = variant.repo
        let repoDir = try repositoryDirectory(variant: variant, directory: modelsDirectory)

        var required: Set<String>
        switch variant {
        case .english, .spanish, .french:
            required = ModelNames.KokoroAne.requiredModels
        case .mandarin:
            required = ModelNames.KokoroAne.requiredModelsZh
        case .japanese:
            required = ModelNames.KokoroAne.requiredModelsJa
        }
        required.formUnion(additionalModelNames)

        // ModelHub deliberately skips existing files. Repair legacy compiled
        // bundles before the existence-only fast path so caches created before
        // the flexible-shape models were published do not remain broken on the
        // OS 27 E5 runtime forever (#738).
        try await KokoroAneModelCacheMigrationCoordinator.shared.repairIfNeeded(
            repo: repo,
            modelsDirectory: modelsDirectory,
            repoDirectory: repoDir,
            progressHandler: progressHandler
        )

        let allPresent = required.allSatisfy { name in
            FileManager.default.fileExists(atPath: repoDir.appendingPathComponent(name).path)
        }

        if !allPresent {
            logger.info("Downloading laishere Kokoro models (\(variant.rawValue)) from HuggingFace...")
            try await ModelHub.download(
                repo,
                to: modelsDirectory,
                additionalModelNames: additionalModelNames,
                progressHandler: progressHandler
            )
        } else {
            logger.info("laishere Kokoro models (\(variant.rawValue)) found in cache at \(repoDir.path)")
        }

        return repoDir
    }

    /// Ensure the Mandarin G2P binary dictionaries (`pinyin_phrases.bin`,
    /// `pinyin_single.bin`) are resident under `<repoDir>/g2p/`. The
    /// uncompressed `.bin` artefacts are pulled from
    /// `FluidInference/kokoro-82m-coreml/ANE-zh/assets/` (co-located with
    /// the CoreML weights so the Mandarin variant has a single HF
    /// dependency).
    ///
    /// Returns `<repoDir>/g2p/`. Idempotent.
    @discardableResult
    public static func ensureMandarinG2P(
        repoDirectory: URL,
        progressHandler: ProgressHandler? = nil
    ) async throws -> URL {
        let g2pDir = repoDirectory.appendingPathComponent(KokoroAneConstants.g2pSubdir)
        if !FileManager.default.fileExists(atPath: g2pDir.path) {
            try FileManager.default.createDirectory(
                at: g2pDir, withIntermediateDirectories: true)
        }

        let needed = [
            (
                local: KokoroAneConstants.g2pPinyinPhrasesFile,
                remote: KokoroAneConstants.g2pPinyinPhrasesRemoteFile
            ),
            (
                local: KokoroAneConstants.g2pPinyinSingleFile,
                remote: KokoroAneConstants.g2pPinyinSingleRemoteFile
            ),
        ]

        for entry in needed {
            let localURL = g2pDir.appendingPathComponent(entry.local)
            if FileManager.default.fileExists(atPath: localURL.path) { continue }

            logger.info(
                "Downloading Mandarin G2P asset '\(entry.remote)' from "
                    + "\(KokoroAneConstants.g2pRemoteRepo)/\(KokoroAneConstants.g2pRemoteSubdir)/...")
            let remotePath = "\(KokoroAneConstants.g2pRemoteSubdir)/\(entry.remote)"
            let remoteURL = try ModelRegistry.resolveModel(
                KokoroAneConstants.g2pRemoteRepo, remotePath)
            let data = try await AssetDownloader.fetchData(
                from: remoteURL,
                description: "Mandarin G2P asset \(entry.remote)",
                logger: logger
            )
            try data.write(to: localURL, options: [.atomic])
            logger.info("Cached \(entry.local) (\(data.count / 1024) KB)")
        }

        return g2pDir
    }

    /// Ensure the Japanese frontend assets (trimmed unidic-lite MeCab
    /// dictionary + Cutlet word list) are resident under `<repoDir>/g2p/`,
    /// pulled from `FluidInference/kokoro-82m-coreml/ANE-ja/assets/` the way
    /// the Mandarin tables are. Fetched only when plain Japanese text is
    /// synthesized; the IPA bypass never needs them. Idempotent.
    @discardableResult
    public static func ensureJapaneseG2P(
        repoDirectory: URL
    ) async throws -> URL {
        let g2pDir = repoDirectory.appendingPathComponent(KokoroAneConstants.g2pSubdir)
        if !FileManager.default.fileExists(atPath: g2pDir.path) {
            try FileManager.default.createDirectory(at: g2pDir, withIntermediateDirectories: true)
        }
        for name in KokoroAneConstants.japaneseG2PFiles {
            let localURL = g2pDir.appendingPathComponent(name)
            if FileManager.default.fileExists(atPath: localURL.path) {
                do {
                    try JapaneseMecabDictionary.validateAsset(named: name, at: localURL)
                    continue
                } catch {
                    // A truncated or empty cached file must not make the
                    // downloader skip the fetch (it keeps existing files).
                    logger.warning("Cached Japanese G2P asset '\(name)' rejected (\(error)); re-downloading")
                    try? FileManager.default.removeItem(at: localURL)
                }
            }
            logger.info(
                "Downloading Japanese G2P asset '\(name)' from "
                    + "\(KokoroAneConstants.g2pRemoteRepo)/\(KokoroAneConstants.japaneseG2PRemoteSubdir)/...")
            let remoteURL = try ModelRegistry.resolveModel(
                KokoroAneConstants.g2pRemoteRepo, "\(KokoroAneConstants.japaneseG2PRemoteSubdir)/\(name)")
            _ = try await AssetDownloader.ensure(
                .init(
                    description: "Japanese G2P asset \(name)",
                    remoteURL: remoteURL,
                    destinationURL: localURL,
                    transferMode: .file()
                ),
                logger: logger
            )
        }
        return g2pDir
    }

    /// Ensure a Kokoro lexicon cache (`us_`/`fr_`/`es_lexicon_cache.json`,
    /// same `{lower, caseSensitive}` schema) is in the shared kokoro cache
    /// directory, fetched from the `kokoro-82m-coreml` repo root. Returns the
    /// local file URL.
    @discardableResult
    public static func ensureLexiconCache(
        _ fileName: String,
        directory: URL? = nil
    ) async throws -> URL {
        let modelsDirectory = try directory ?? defaultModelsDirectory()
        let kokoroDir = modelsDirectory.appendingPathComponent(Repo.kokoro.folderName)
        try FileManager.default.createDirectory(at: kokoroDir, withIntermediateDirectories: true)
        let localURL = kokoroDir.appendingPathComponent(fileName)
        if FileManager.default.fileExists(atPath: localURL.path) {
            return localURL
        }
        let remoteURL = try ModelRegistry.resolveModel(Repo.kokoro.remotePath, fileName)
        _ = try await AssetDownloader.ensure(
            .init(description: fileName, remoteURL: remoteURL, destinationURL: localURL),
            logger: logger)
        return localURL
    }

    /// Files a compiled `.mlmodelc` bundle needs to load.
    static let compiledBundleFiles = [
        "coremldata.bin", "model.mil", "metadata.json", "weights/weight.bin", "analytics/coremldata.bin",
    ]

    /// Ensure the CharsiuG2P CoreML pair (`MultilingualG2PEncoder.mlmodelc`,
    /// `MultilingualG2PDecoder.mlmodelc`) is in the shared kokoro cache
    /// directory, where ``MultilingualG2PModel`` loads it from. The French
    /// frontend uses it for words missing from the lexicon.
    public static func ensureMultilingualG2PAssets(
        directory: URL? = nil,
        progressHandler: ProgressHandler? = nil
    ) async throws {
        let modelsDirectory = try directory ?? defaultModelsDirectory()
        let kokoroDir = modelsDirectory.appendingPathComponent(Repo.kokoro.folderName)
        for bundle in ModelNames.MultilingualG2P.requiredModels.sorted() {
            let bundleDir = kokoroDir.appendingPathComponent(bundle)
            // Every file of the compiled bundle, not just the weights: files
            // download in parallel, so an interrupted first fetch can leave
            // weight.bin without model.mil. ModelHub skips files already present.
            let complete = compiledBundleFiles.allSatisfy {
                FileManager.default.fileExists(atPath: bundleDir.appendingPathComponent($0).path)
            }
            if complete { continue }
            logger.info("Downloading \(bundle) from HuggingFace...")
            try await ModelHub.download(
                .kokoro, subdirectory: bundle, to: kokoroDir, progressHandler: progressHandler)
        }
    }

    /// Best-effort fetch of the jieba HMM tables (start / trans / emit)
    /// into the same `<repoDir>/g2p/` cache.
    ///
    /// Returns the cache directory when all three artefacts are
    /// resident locally (either pre-cached or freshly downloaded).
    /// Returns `nil` when any artefact is missing both locally and
    /// remotely — the caller is expected to fall back to the
    /// FMM/single-char-only segmentation path. The Mandarin variant
    /// stays usable in that case; HMM is a quality booster, not a
    /// hard dependency.
    public static func ensureMandarinJiebaHmm(
        repoDirectory: URL
    ) async -> URL? {
        let g2pDir = repoDirectory.appendingPathComponent(KokoroAneConstants.g2pSubdir)
        if !FileManager.default.fileExists(atPath: g2pDir.path) {
            do {
                try FileManager.default.createDirectory(
                    at: g2pDir, withIntermediateDirectories: true)
            } catch {
                logger.warning(
                    "Could not create jieba HMM cache dir: \(error.localizedDescription)")
                return nil
            }
        }

        let needed = [
            (
                local: KokoroAneConstants.jiebaHmmStartFile,
                remote: KokoroAneConstants.jiebaHmmStartRemoteFile
            ),
            (
                local: KokoroAneConstants.jiebaHmmTransFile,
                remote: KokoroAneConstants.jiebaHmmTransRemoteFile
            ),
            (
                local: KokoroAneConstants.jiebaHmmEmitFile,
                remote: KokoroAneConstants.jiebaHmmEmitRemoteFile
            ),
        ]

        for entry in needed {
            let localURL = g2pDir.appendingPathComponent(entry.local)
            if FileManager.default.fileExists(atPath: localURL.path) { continue }
            do {
                logger.info(
                    "Downloading jieba HMM asset '\(entry.remote)' from "
                        + "\(KokoroAneConstants.g2pRemoteRepo)/\(KokoroAneConstants.g2pRemoteSubdir)/...")
                let remotePath = "\(KokoroAneConstants.g2pRemoteSubdir)/\(entry.remote)"
                let remoteURL = try ModelRegistry.resolveModel(
                    KokoroAneConstants.g2pRemoteRepo, remotePath)
                let data = try await AssetDownloader.fetchData(
                    from: remoteURL,
                    description: "jieba HMM asset \(entry.remote)",
                    logger: logger
                )
                try data.write(to: localURL, options: [.atomic])
                logger.info("Cached \(entry.local) (\(data.count / 1024) KB)")
            } catch {
                logger.warning(
                    "Jieba HMM asset '\(entry.remote)' unavailable "
                        + "(\(error.localizedDescription)); HMM segmentation disabled.")
                return nil
            }
        }
        return g2pDir
    }

    /// Ensure the Mandarin g2pW polyphone disambiguator assets are
    /// resident under `<repoDir>/g2pw/`. Returns the directory URL on
    /// success, or `nil` if any required artefact is unavailable
    /// (network failure, asset not yet published, …) so callers can
    /// fall back to the dict-only Mandarin pipeline without throwing.
    ///
    /// The CoreML bundle (`g2pw.mlmodelc/`) is a directory and is
    /// expected to land via the bulk `ensureModels` repo grab once the
    /// asset is added to the `requiredModelsZh` set. This helper only
    /// fetches the two auxiliary text files (`vocab.txt`,
    /// `POLYPHONIC_CHARS.txt`) that ship alongside the model and then
    /// validates the bundle is on disk.
    @discardableResult
    public static func ensureMandarinG2pw(
        repoDirectory: URL
    ) async -> URL? {
        let g2pwDir = repoDirectory.appendingPathComponent(KokoroAneConstants.g2pwSubdir)
        if !FileManager.default.fileExists(atPath: g2pwDir.path) {
            do {
                try FileManager.default.createDirectory(
                    at: g2pwDir, withIntermediateDirectories: true)
            } catch {
                logger.info(
                    "g2pW assets unavailable (could not create cache dir: \(error.localizedDescription))"
                )
                return nil
            }
        }

        let needed = [
            (
                local: KokoroAneConstants.g2pwVocabFile,
                remote: KokoroAneConstants.g2pwVocabRemoteFile
            ),
            (
                local: KokoroAneConstants.g2pwPolyphonicCharsFile,
                remote: KokoroAneConstants.g2pwPolyphonicCharsRemoteFile
            ),
        ]

        for entry in needed {
            let localURL = g2pwDir.appendingPathComponent(entry.local)
            if FileManager.default.fileExists(atPath: localURL.path) { continue }

            do {
                let remotePath = "\(KokoroAneConstants.g2pwRemoteSubdir)/\(entry.remote)"
                let remoteURL = try ModelRegistry.resolveModel(
                    KokoroAneConstants.g2pRemoteRepo, remotePath)
                let data = try await AssetDownloader.fetchData(
                    from: remoteURL,
                    description: "Mandarin g2pW asset \(entry.remote)",
                    logger: logger
                )
                try data.write(to: localURL, options: [.atomic])
                logger.info("Cached \(entry.local) (\(data.count / 1024) KB)")
            } catch {
                logger.info(
                    "g2pW asset '\(entry.local)' unavailable (\(error.localizedDescription))"
                        + " — Mandarin G2P will run dict-only"
                )
                return nil
            }
        }

        // The CoreML bundle is required for the model to actually run.
        // Without it, return nil and let the caller skip g2pW entirely.
        let modelURL =
            repoDirectory
            .appendingPathComponent(KokoroAneConstants.g2pwSubdir)
            .appendingPathComponent(KokoroAneConstants.g2pwModelBundle)
        if !FileManager.default.fileExists(atPath: modelURL.path) {
            logger.info(
                "g2pW CoreML bundle missing at \(modelURL.path) — Mandarin G2P will run dict-only"
            )
            return nil
        }
        return g2pwDir
    }

    /// Ensure the shared G2P CoreML assets (encoder + decoder + vocab) exist
    /// in the kokoro cache directory. KokoroAne reuses `G2PModel` for text →
    /// IPA conversion, and `G2PModel.loadIfNeeded` only reads from cache —
    /// it never downloads. Without this call, a first-time KokoroAne user
    /// (who has never run the regular kokoro backend) would fail with
    /// `G2PModelError.vocabLoadFailed`.
    public static func ensureG2PAssets(
        directory: URL? = nil,
        progressHandler: ProgressHandler? = nil
    ) async throws {
        let modelsDirectory = try directory ?? defaultModelsDirectory()
        let kokoroDir = modelsDirectory.appendingPathComponent(Repo.kokoro.folderName)
        let allPresent = ModelNames.G2P.requiredModels.allSatisfy { name in
            FileManager.default.fileExists(atPath: kokoroDir.appendingPathComponent(name).path)
        }
        if allPresent {
            return
        }
        logger.info("Downloading shared kokoro G2P assets from HuggingFace...")
        // Fetches exactly `ModelNames.G2P.requiredModels` (the required set
        // for `.kokoro` regardless of variant). `Repo.kokoro` opts out of
        // ModelHub's loose root `.json` sweep, so the per-language lexicon
        // caches beside these assets are not pulled here; each frontend
        // fetches its own via `ensureLexiconCache` / `ensureEnglishLexicon`
        // (#1044).
        try await ModelHub.download(
            .kokoro,
            to: modelsDirectory,
            variant: "g2p-only",
            progressHandler: progressHandler
        )
    }

    /// Best-effort fetch of Kokoro's preprocessed Misaki lexicon cache
    /// (`us_lexicon_cache.json`, or `gb_lexicon_cache.json` with `british`)
    /// into the shared kokoro cache directory (next to the G2P CoreML
    /// assets — same file StyleTTS2 consumes via `LexiconAssetCache`).
    ///
    /// Returns the kokoro cache directory when the file is resident
    /// (pre-cached or freshly downloaded), or `nil` when it is missing
    /// and could not be fetched — the English frontend then falls back
    /// to BART-G2P-only phonemization. The lexicon is a pronunciation
    /// quality booster (Misaki weak forms for function words, issue
    /// #691), not a hard dependency.
    public static func ensureEnglishLexicon(
        directory: URL? = nil,
        british: Bool = false
    ) async -> URL? {
        let filename = LexiconAssetCache.englishFileName(british: british)
        do {
            let modelsDirectory = try directory ?? defaultModelsDirectory()
            let kokoroDir = modelsDirectory.appendingPathComponent(Repo.kokoro.folderName)
            try FileManager.default.createDirectory(
                at: kokoroDir, withIntermediateDirectories: true)

            let localURL = kokoroDir.appendingPathComponent(filename)
            if FileManager.default.fileExists(atPath: localURL.path) {
                return kokoroDir
            }

            let remoteURL = try ModelRegistry.resolveModel(Repo.kokoro.remotePath, filename)
            let descriptor = AssetDownloader.Descriptor(
                description: filename,
                remoteURL: remoteURL,
                destinationURL: localURL
            )
            _ = try await AssetDownloader.ensure(descriptor, logger: logger)
            return kokoroDir
        } catch {
            logger.warning(
                "English lexicon cache unavailable (\(error.localizedDescription)) — "
                    + "falling back to BART G2P only")
            return nil
        }
    }

    /// Ensure a specific voice pack `.bin` file exists, downloading if missing.
    /// Default voice for each variant is included in `requiredModels(Zh)`; this
    /// helper covers any additional voice that ships separately.
    ///
    /// Mandarin (`ANE-zh/`) and Japanese voice packs live under a `voices/`
    /// subdirectory, both remotely and on disk. English (`ANE/`) voice packs
    /// sit at the bundle root, and only `af_heart.bin` is published there:
    /// any other English voice is fetched from the repo-root
    /// `voices/<name>.json` (the Kokoro-82M v1.0 set, see
    /// `KokoroAneConstants.englishVoices`) and converted on first use (#896).
    /// Throws `KokoroAneError.voiceNotFound` with the known list otherwise.
    @discardableResult
    public static func ensureVoicePack(
        _ voice: String,
        repoDirectory: URL,
        variant: KokoroAneVariant = .english
    ) async throws -> URL {
        let sanitized = voice.filter { $0.isLetter || $0.isNumber || $0 == "_" }
        guard !sanitized.isEmpty else {
            throw KokoroAneError.downloadFailed("Invalid voice name: \(voice)")
        }
        let filename = "\(sanitized).bin"
        let relativePath = variant.useVoicesSubdir ? "voices/\(filename)" : filename
        let localURL = repoDirectory.appendingPathComponent(relativePath)

        if FileManager.default.fileExists(atPath: localURL.path) {
            return localURL
        }

        // The `try?` fetches below would turn this into `voiceNotFound`.
        guard !ModelHub.offlineMode else {
            throw DownloadError.networkDisabled(operation: "ensureVoicePack(\(sanitized))")
        }

        // Ensure the parent dir (`voices/`) exists for Mandarin voices that
        // are downloaded individually rather than via the bulk repo grab.
        let parentDir = localURL.deletingLastPathComponent()
        if !FileManager.default.fileExists(atPath: parentDir.path) {
            try FileManager.default.createDirectory(
                at: parentDir, withIntermediateDirectories: true)
        }

        logger.info("Downloading voice pack '\(sanitized)' (\(variant.rawValue)) from HuggingFace...")
        let repo = variant.repo
        let remoteFilePath: String
        if let sub = repo.subPath {
            remoteFilePath = "\(sub)/\(relativePath)"
        } else {
            remoteFilePath = relativePath
        }
        let expectedBytes =
            KokoroAneConstants.voicePackRows * KokoroAneConstants.voicePackCols
            * MemoryLayout<Float>.size

        // 1. The variant bundle's own pre-converted `.bin` (Mandarin/Japanese
        //    ship every voice this way; English ships only `af_heart`).
        if let remoteURL = try? ModelRegistry.resolveModel(repo.remotePath, remoteFilePath),
            let data = try? await AssetDownloader.fetchData(
                from: remoteURL, description: "\(sanitized) voice pack", logger: logger),
            data.count == expectedBytes
        {
            try data.write(to: localURL, options: [.atomic])
            logger.info("Downloaded voice pack '\(sanitized)' (\(data.count / 1024) KB)")
            return localURL
        }

        // 2. `ANE/` variants (English, Spanish, French): the Kokoro-82M v1.0
        //    pack hosted as `voices/<name>.json` at the repository root,
        //    converted to the flat fp32 layout (#896). The chain takes style
        //    vectors as runtime inputs, so this is the same data `af_heart.bin`
        //    carries, byte-exact after conversion.
        if variant.repo == .kokoroAne,
            let jsonURL = try? ModelRegistry.resolveModel(repo.remotePath, "voices/\(sanitized).json"),
            let json = try? await AssetDownloader.fetchData(
                from: jsonURL, description: "\(sanitized) voice pack (json)", logger: logger),
            let pack = try? KokoroAneVoicePack.load(fromJSON: json)
        {
            try pack.binaryData.write(to: localURL, options: [.atomic])
            logger.info(
                "Converted voice pack '\(sanitized)' from voices/\(sanitized).json (\(json.count / 1024) KB → \(expectedBytes / 1024) KB)"
            )
            return localURL
        }

        throw KokoroAneError.voiceNotFound(
            voice: voice, variant: variant, available: variant.knownVoices)
    }

    // MARK: - Private

    private static func defaultModelsDirectory() throws -> URL {
        // Delegate to the shared TTS cache root (Application Support on iOS,
        // ~/.cache/fluidaudio on macOS) so all backends share one location.
        return try TtsCacheDirectory.ensure().appendingPathComponent(modelsSubdirectory)
    }
}
#endif
