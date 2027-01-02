@preconcurrency import CoreML
import Foundation

/// TinyASR encoder weight format.
public enum TinyAsrEncoderPrecision: String, CaseIterable, Sendable {
    /// Half-precision weights (about 116 MB) on the Neural Engine. The default: iOS generally does not
    /// let apps use the GPU in the background.
    case fp16
    /// The published INT4 weights, stored exactly (about 34 MB), on the GPU. Needs macOS 15 / iOS 18.
    case int4

    /// Whether this OS can load the encoder.
    var isSupported: Bool {
        guard self == .int4 else { return true }
        if #available(macOS 15, iOS 18, tvOS 18, visionOS 2, watchOS 11, *) { return true }
        return false
    }

    /// Throws on an OS that cannot load the encoder, naming the one it can.
    func checkSupported() throws {
        guard !isSupported else { return }
        throw ASRError.unsupportedPlatform(
            "The TinyASR int4 encoder requires macOS 15 / iOS 18 / tvOS 18. Use .fp16 on earlier versions.")
    }

    var fileName: String {
        switch self {
        case .int4: return ModelNames.TinyAsr.encoderInt4File
        case .fp16: return ModelNames.TinyAsr.encoderFp16File
        }
    }

    var computeUnits: MLComputeUnits {
        switch self {
        case .int4: return .cpuAndGPU
        case .fp16: return .cpuAndNeuralEngine
        }
    }
}

/// The loaded CoreML models and vocabulary of one TinyASR pack.
public struct TinyAsrModels: Sendable {
    public let encoder: MLModel
    public let decoder: MLModel
    public let joint: MLModel
    /// Tells whether the speaker has finished. Only in some packs.
    public let endOfTurn: MLModel?
    /// SentencePiece pieces by token id.
    public let vocabulary: [String]
    let settings: TinyAsrPackSettings

    /// Languages this pack writes.
    public var languages: [TinyAsrLanguage] { settings.languages.compactMap { TinyAsrLanguage(rawValue: $0.code) } }

    private static let logger = AppLogger(category: "TinyAsrModels")

    /// Downloads the models if needed, then loads them.
    public static func downloadAndLoad(
        pack: TinyAsrPack,
        precision: TinyAsrEncoderPrecision = .fp16,
        progressHandler: ProgressHandler? = nil
    ) async throws -> TinyAsrModels {
        try precision.checkSupported()
        let root = modelsRootDirectory()
        let directory = root.appendingPathComponent(pack.repo.folderName, isDirectory: true)
        return try await ModelHub.loadWithRecovery(
            pack.repo, directory: root, requiredFiles: requiredFiles(pack: pack, precision: precision),
            variant: precision.rawValue, progressHandler: progressHandler
        ) {
            try load(from: directory, precision: precision)
        }
    }

    /// Whether every file `precision` needs is present and completely downloaded.
    public static func modelsExist(
        at directory: URL, pack: TinyAsrPack, precision: TinyAsrEncoderPrecision = .fp16
    ) -> Bool {
        ModelCache.isCacheComplete(at: directory, requiredFiles: requiredFiles(pack: pack, precision: precision))
    }

    /// Loads models from a directory that already holds them.
    public static func load(
        from directory: URL, precision: TinyAsrEncoderPrecision = .fp16
    ) throws -> TinyAsrModels {
        try precision.checkSupported()
        let encoderConfiguration = MLModelConfiguration()
        encoderConfiguration.computeUnits = precision.computeUnits
        // Hundreds of tiny calls per window: the CPU avoids a round trip for each.
        let searchConfiguration = MLModelConfiguration()
        searchConfiguration.computeUnits = .cpuOnly

        let settings = try JSONDecoder().decode(
            TinyAsrPackSettings.self,
            from: Data(contentsOf: directory.appendingPathComponent(ModelNames.TinyAsr.settingsFile)))
        let vocabularyURL = directory.appendingPathComponent(ModelNames.TinyAsr.vocabularyFile)
        let models = TinyAsrModels(
            encoder: try MLModel(
                contentsOf: directory.appendingPathComponent(precision.fileName),
                configuration: encoderConfiguration),
            decoder: try MLModel(
                contentsOf: directory.appendingPathComponent(ModelNames.TinyAsr.decoderFile),
                configuration: searchConfiguration),
            joint: try MLModel(
                contentsOf: directory.appendingPathComponent(ModelNames.TinyAsr.jointFile),
                configuration: searchConfiguration),
            endOfTurn: settings.hasEndOfTurn
                ? try MLModel(
                    contentsOf: directory.appendingPathComponent(ModelNames.TinyAsr.endOfTurnFile),
                    configuration: searchConfiguration) : nil,
            vocabulary: try JSONDecoder().decode([String].self, from: Data(contentsOf: vocabularyURL)),
            settings: settings)
        logger.info(
            "Loaded TinyASR \(settings.pack) (encoder: \(precision.rawValue), vocabulary: \(models.vocabulary.count))")
        return models
    }

    /// Downloads one of the models that work with every pack if needed, then loads it.
    static func loadRepo<Model: Sendable>(
        _ repo: Repo, progressHandler: ProgressHandler?, load: @Sendable (URL) throws -> Model
    ) async throws -> Model {
        let root = modelsRootDirectory()
        let directory = root.appendingPathComponent(repo.folderName, isDirectory: true)
        return try await ModelHub.loadWithRecovery(
            repo, directory: root, requiredFiles: ModelNames.getRequiredModelNames(for: repo, variant: nil),
            variant: nil, progressHandler: progressHandler
        ) {
            try load(directory)
        }
    }

    private static func requiredFiles(pack: TinyAsrPack, precision: TinyAsrEncoderPrecision) -> Set<String> {
        ModelNames.getRequiredModelNames(for: pack.repo, variant: precision.rawValue)
            .union([ModelNames.TinyAsr.vocabularyFile, ModelNames.TinyAsr.settingsFile])
    }

    private static func modelsRootDirectory() -> URL {
        let fileManager = FileManager.default
        let base =
            fileManager.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? fileManager.temporaryDirectory
        return base.appendingPathComponent("FluidAudio", isDirectory: true)
            .appendingPathComponent("Models", isDirectory: true)
    }
}
