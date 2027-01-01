@preconcurrency import CoreML
import Foundation

/// TinyASR encoder weight format. Both hold the published weights without loss of accuracy.
public enum TinyAsrEncoderPrecision: String, CaseIterable, Sendable {
    /// Half-precision weights (116 MB) on the Neural Engine. The default: it also works while an iOS app is in the
    /// background, where the GPU is unavailable.
    case fp16
    /// The published INT4 weights, stored exactly (34 MB), on the GPU. Needs macOS 15 / iOS 18.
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

/// Loaded TinyASR CoreML models and vocabulary.
public struct TinyAsrModels: Sendable {
    public let encoder: MLModel
    public let decoder: MLModel
    public let joint: MLModel
    /// SentencePiece pieces by token id.
    public let vocabulary: [String]

    private static let logger = AppLogger(category: "TinyAsrModels")

    /// Downloads the models if needed, then loads them.
    public static func downloadAndLoad(
        precision: TinyAsrEncoderPrecision = .fp16,
        progressHandler: ProgressHandler? = nil
    ) async throws -> TinyAsrModels {
        try precision.checkSupported()
        let root = modelsRootDirectory()
        let directory = root.appendingPathComponent(Repo.tinyAsrHiMrUr.folderName, isDirectory: true)
        return try await ModelHub.loadWithRecovery(
            .tinyAsrHiMrUr, directory: root, requiredFiles: requiredFiles(precision: precision),
            variant: precision.rawValue, progressHandler: progressHandler
        ) {
            try load(from: directory, precision: precision)
        }
    }

    /// Whether every file `precision` needs is present and completely downloaded.
    public static func modelsExist(
        at directory: URL, precision: TinyAsrEncoderPrecision = .fp16
    ) -> Bool {
        ModelCache.isCacheComplete(at: directory, requiredFiles: requiredFiles(precision: precision))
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
            vocabulary: try JSONDecoder().decode([String].self, from: Data(contentsOf: vocabularyURL)))
        logger.info("Loaded TinyASR (encoder: \(precision.rawValue), vocabulary: \(models.vocabulary.count))")
        return models
    }

    private static func requiredFiles(precision: TinyAsrEncoderPrecision) -> Set<String> {
        ModelNames.TinyAsr.requiredModels(precision: precision.rawValue).union([ModelNames.TinyAsr.vocabularyFile])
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
