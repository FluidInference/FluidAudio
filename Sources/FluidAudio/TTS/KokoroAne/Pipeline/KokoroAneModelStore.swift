#if TTS
@preconcurrency import CoreML
import Foundation

/// Per-stage compute-unit assignment for the laishere chain.
///
/// Default placement (OS 26 and earlier): all stages on `cpuAndNeuralEngine`
/// EXCEPT noise + tail (iSTFT) on `cpuAndGPU`. This is the only routing that
/// runs on every Apple Silicon generation there: the prosody RNN crashes the
/// GPU MPSGraph JIT (`GPURNNOps`) on M5/macOS 26.5 if placed on `all`, and
/// the tail iSTFT crashes `libBNNS` if placed on CPU/ANE — so the RNN-bearing
/// stages stay on ANE while the iSTFT goes to the GPU. See #667.
///
/// On OS 27+ the GPU stages themselves abort in MPSGraph under CoreML
/// (#843), so the default swaps noise + tail to `.cpuOnly` — see
/// ``aneTailCpu``.
///
/// (The earlier "Prosody/Noise/Tail on `all`" placement matched laishere's
/// iOSDemo and ran fine on M2, but crashes by default on M5. The tail was
/// always meant to run fp32 on CPU/GPU — ANE rejects the exp/sin/iSTFT — so
/// pinning it to GPU is faithful, not a hack.)
public struct KokoroAneComputeUnits: Sendable, Equatable {
    public var albert: MLComputeUnits
    public var postAlbert: MLComputeUnits
    /// Neither runtime runs the `KokoroAlignment` graph: both copy Alignment natively
    /// (#1172, #1201). The legacy chain still loads it with these units.
    public var alignment: MLComputeUnits
    public var prosody: MLComputeUnits
    public var noise: MLComputeUnits
    public var vocoder: MLComputeUnits
    public var tail: MLComputeUnits

    public init(
        albert: MLComputeUnits = .cpuAndNeuralEngine,
        // `.cpuOnly`, like the shipped presets: see the PostAlbert note on `aneTailGpu`.
        postAlbert: MLComputeUnits = .cpuOnly,
        alignment: MLComputeUnits = .cpuAndNeuralEngine,
        prosody: MLComputeUnits = .cpuAndNeuralEngine,
        // Noise defaults to GPU: the stage is all-fp32 (its sin(cumsum)
        // phase collapses in fp16), so the fp16-only ANE takes none of it
        // and `.cpuAndNeuralEngine` degenerates to plain CPU — measured
        // slower than `.cpuOnly`. It has zero RNN ops, so the #667 GPU ban
        // never applied to it. Measurements in the `aneTailGpu` note.
        noise: MLComputeUnits = .cpuAndGPU,
        vocoder: MLComputeUnits = .cpuAndNeuralEngine,
        tail: MLComputeUnits = .cpuAndGPU
    ) {
        self.albert = albert
        self.postAlbert = postAlbert
        self.alignment = alignment
        self.prosody = prosody
        self.noise = noise
        self.vocoder = vocoder
        self.tail = tail
    }

    /// Default — OS-dependent. On OS 26 and earlier: RNN stages on ANE,
    /// noise + tail iSTFT on GPU (both are fp32-only graphs the ANE cannot
    /// take); identical to ``aneTailGpu``. See #667 and the `noise:`
    /// parameter note above.
    ///
    /// On OS 27+: identical to ``aneTailCpu`` — the GPU stages abort
    /// intermittently inside MPSGraph under CoreML on the 27 line (#843,
    /// FB24243070), so noise + tail move to `.cpuOnly`. That route is not
    /// known to be safe either (#889); `KokoroAneManager.initialize()` logs
    /// the advisory on the 27 line.
    public static var `default`: KokoroAneComputeUnits {
        defaultUnits(for: ProcessInfo.processInfo.operatingSystemVersion)
    }

    /// Testable seam for the OS-conditional ``default``.
    static func defaultUnits(for version: OperatingSystemVersion) -> KokoroAneComputeUnits {
        version.majorVersion >= 27 ? .aneTailCpu : .aneTailGpu
    }

    /// CPU+GPU only (skip ANE entirely). Useful for a baseline / debugging.
    public static let cpuAndGpu = KokoroAneComputeUnits(
        albert: .cpuAndGPU, postAlbert: .cpuAndGPU, alignment: .cpuAndGPU,
        prosody: .cpuAndGPU, noise: .cpuAndGPU, vocoder: .cpuAndGPU, tail: .cpuAndGPU
    )

    /// Force every stage onto `.cpuAndNeuralEngine`. Stages that hit
    /// ANE-incompatible ops will fall back to CPU silently — included
    /// for the benchmark sweep (efficiency vs. latency comparison).
    /// PostAlbert included: on some devices its second and later 48-token
    /// calls fail there (#1200), which the shipped routings avoid with `.cpuOnly`.
    public static let allAne = KokoroAneComputeUnits(
        albert: .cpuAndNeuralEngine, postAlbert: .cpuAndNeuralEngine,
        alignment: .cpuAndNeuralEngine, prosody: .cpuAndNeuralEngine,
        noise: .cpuAndNeuralEngine, vocoder: .cpuAndNeuralEngine,
        tail: .cpuAndNeuralEngine
    )

    /// CPU-only (no ANE, no GPU). Slowest but most predictable; useful
    /// as a debugging / fallback baseline.
    public static let cpuOnly = KokoroAneComputeUnits(
        albert: .cpuOnly, postAlbert: .cpuOnly, alignment: .cpuOnly,
        prosody: .cpuOnly, noise: .cpuOnly, vocoder: .cpuOnly, tail: .cpuOnly
    )

    /// M5 / macOS 26.5 stability: all stages `.cpuAndNeuralEngine` except the
    /// tail (iSTFT) and noise on `.cpuAndGPU`. Keeps the prosody RNN off the
    /// GPU (which otherwise hits the `GPURNNOps` JIT assert) while keeping the
    /// iSTFT off the CPU/BNNS path (which otherwise segfaults in `libBNNS`).
    /// See #667.
    ///
    /// Noise is `.cpuAndGPU` deliberately: the stage is all-fp32 (its
    /// `sin(cumsum)` phase math collapses in fp16), so the fp16-only ANE can
    /// take none of it and `.cpuAndNeuralEngine` degenerates to plain CPU —
    /// measured even slower than `.cpuOnly` (131.9 vs 116.8 ms at T2=800).
    /// It contains zero RNN ops, so the #667 GPU ban never applied to it;
    /// MLComputePlan places 239/239 ops on GPU at 1.9-3.3x the CPU speed
    /// (28.9 vs 55.8 ms at T2=400), ~10% of en synth / ~15% of zh. Same
    /// fp32 math, so output is unchanged.
    ///
    /// PostAlbert is `.cpuOnly` in both presets. Under `.cpuAndNeuralEngine`
    /// the compute plan already puts 100% of it on the CPU (#1135), but as a
    /// CPU fallback inside an ANE program, and that path fails on the second
    /// and later calls at 48 tokens (`Tile: Shape deduction failed as
    /// reps[0]=<garbage>`, or a workspace allocation of hundreds of GB):
    /// #1155 and #1200 on iOS 27.2, and reproduced on an M2 Pro / macOS
    /// 26.3 (first call fine, every later one fails). 48 is the graph's
    /// default flexible shape (`input_ids [1, 48]`), the same trigger as the
    /// Alignment trap in #1172. Plain `.cpuOnly` runs the same ops with no
    /// failures and no measurable cost (median 6.3 ms either way over 300
    /// calls on the M2 Pro).
    public static let aneTailGpu = KokoroAneComputeUnits(
        albert: .cpuAndNeuralEngine, postAlbert: .cpuOnly,
        alignment: .cpuAndNeuralEngine, prosody: .cpuAndNeuralEngine,
        noise: .cpuAndGPU, vocoder: .cpuAndNeuralEngine,
        tail: .cpuAndGPU
    )

    /// OS 27 default: like ``aneTailGpu`` but noise + tail on `.cpuOnly`,
    /// so Metal is never invoked. On the 27 line the GPU stages abort
    /// intermittently inside MPSGraph under CoreML (uncatchable in-process
    /// abort, #843, FB24243070). This route is the lesser evil, not a safe
    /// one: on iOS 27.0 it has crashed in libBNNS (`vadd_fp16_sme_internal`
    /// SIGSEGV, ~54 min into a session, #889), so the 26.x libBNNS class is
    /// not confined to 26.x. Short-run field validation on iPadOS 27.0 showed
    /// imperceptible perf cost; long sessions are the open risk.
    public static let aneTailCpu = KokoroAneComputeUnits(
        albert: .cpuAndNeuralEngine, postAlbert: .cpuOnly,
        alignment: .cpuAndNeuralEngine, prosody: .cpuAndNeuralEngine,
        noise: .cpuOnly, vocoder: .cpuAndNeuralEngine,
        tail: .cpuOnly
    )

    /// Build a configuration from a generic preset (used by the
    /// `tts-benchmark` CLI so a single flag maps cleanly across
    /// backends).
    public init(preset: TtsComputeUnitPreset) {
        switch preset {
        case .default:
            self = .default
        case .allAne:
            self = .allAne
        case .cpuAndGpu:
            self = .cpuAndGpu
        case .cpuOnly:
            self = .cpuOnly
        case .aneTailGpu:
            self = .aneTailGpu
        }
    }

    func units(for stage: KokoroAneStage) -> MLComputeUnits {
        switch stage {
        case .albert: return albert
        case .postAlbert: return postAlbert
        case .alignment: return alignment
        case .prosody: return prosody
        case .noise: return noise
        case .vocoder: return vocoder
        case .tail: return tail
        }
    }
}

/// Actor-based store for the laishere Kokoro 7-stage CoreML chain.
///
/// Loads each `.mlmodelc` once with its target compute unit, plus the vocab
/// JSON and the default voice pack `.bin`.
public actor KokoroAneModelStore {

    private let logger = AppLogger(category: "KokoroAneModelStore")

    /// Runtime architecture selected when the store is created.
    public nonisolated let version: KokoroAneVersion
    private var v3Pipeline: KokoroAneV3Pipeline?
    private var loadingTask: Task<Void, Error>?
    /// v3: the flexible base Albert being loaded off the actor (``ensureBaseAlbert()``).
    private var baseAlbertTask: Task<MLModel, Error>?
    /// v3: ``prewarm()`` ran since the store loaded.
    private var prewarmed = false
    private var models: [KokoroAneStage: MLModel] = [:]
    /// Legacy: the fp32 Vocoder loaded on demand next to the fp16 one under `.automatic` on the CPU path
    /// (``vocoderModel(acousticFrames:)``); `models[.vocoder]` holds the preloaded bundle.
    private var vocoderFloat32: MLModel?
    /// Legacy: the fp32 Vocoder being loaded off the actor (``ensureVocoderFloat32()``).
    private var vocoderFloat32Task: Task<MLModel, Error>?
    /// The precision the last pass ran its Vocoder with, on both runtimes; `nil` before the first pass
    /// and after a v3 pass that ran no Vocoder (a decoder bucket served it). Diagnostic, for tests.
    private(set) var lastVocoderPrecision: KokoroAneVocoderPrecision?
    private var vocab: KokoroAneVocab?
    private var voicePacks: [String: KokoroAneVoicePack] = [:]
    private var repoDirectory: URL?
    private var mandarinG2P: MandarinG2P?
    private var japaneseG2P: JapaneseG2P?
    private var frenchG2P: FrenchG2P?
    private var spanishLexiconCache: KokoroAneLexicon?
    private var spanishLexiconRetryAfter: Date?
    static let lexiconRetryInterval: TimeInterval = 300
    private var mandarinCustomLexicon: MandarinCustomLexicon = .empty

    /// Models root every asset of this store resolves under (`nil` = the
    /// default TTS cache root).
    public nonisolated let directory: URL?
    private let computeUnits: KokoroAneComputeUnits
    private let variant: KokoroAneVariant
    private let vocoderPrecision: KokoroAneVocoderPrecision
    private let foldedGenerator: Bool

    /// `vocoderPrecision`: ``KokoroAneVocoderPrecision/automatic`` (the default) decides per pass when
    /// `computeUnits.vocoder` is `.cpuOnly` or `.cpuAndNeuralEngine`, where the flexible fp16 Vocoder runs
    /// on the Core ML CPU path and corrupts the opening of long passes on SME chips (#1135): the fp16
    /// `KokoroVocoder` below ``KokoroAneVocoderPrecision/float32Frames`` acoustic frames, the fp32
    /// `KokoroVocoder_v2` from there on, loaded by the first such pass; the fp16 Vocoder on every pass
    /// of a GPU route. `.float16` and `.float32` force one bundle on every pass. Both runtimes.
    ///
    /// `foldedGenerator` (ANE-v3 only): on a Metal-free routing, run the masked decoder and the
    /// all-ANE `KokoroGeneratorFold_<bucket>` packages instead of the base Noise/Vocoder/Tail
    /// chain for requests up to 200 acoustic frames. The packages are pinned in the English v3
    /// manifest (shared by Spanish and French) and fetched with the decoders on this route;
    /// `FLUIDAUDIO_KOKORO_FOLD_DIR` loads them from another directory for debugging. `false`, or
    /// `FLUIDAUDIO_KOKORO_FOLDED_GENERATOR=0` in the environment, keeps the base chain, as Japanese
    /// (its manifest pins no packages) and Mandarin (a different checkpoint) always do.
    public init(
        directory: URL? = nil,
        computeUnits: KokoroAneComputeUnits = .default,
        variant: KokoroAneVariant = .english,
        version: KokoroAneVersion = .legacy,
        vocoderPrecision: KokoroAneVocoderPrecision = .automatic,
        foldedGenerator: Bool = true
    ) {
        self.version = version
        self.directory = directory
        self.computeUnits = computeUnits
        self.variant = variant
        self.vocoderPrecision = vocoderPrecision
        self.foldedGenerator = foldedGenerator
    }

    /// Bundle a stage loads with the chain: the Vocoder is `vocoderPrecision`'s preloaded bundle
    /// (``KokoroAneVocoderPrecision/preloaded``: `KokoroVocoder_v2` only for `.float32`; `.automatic`
    /// adds it on demand, #1135), every other stage ``KokoroAneStage/bundleName``. The same names serve
    /// the v3 base chain.
    static func bundleName(for stage: KokoroAneStage, vocoderPrecision: KokoroAneVocoderPrecision) -> String {
        stage == .vocoder ? vocoderPrecision.bundleName : stage.bundleName
    }

    /// Download (if missing), load all 7 mlmodelcs, parse vocab + default voice.
    ///
    /// Loads stage models into a local accumulator first and only commits them
    /// to `self.models` once every stage succeeds. This keeps `loadIfNeeded()`
    /// retryable: if any stage throws, `self.models` stays empty and the next
    /// call retries from scratch instead of returning early on a partial state.
    public func loadIfNeeded() async throws {
        guard !isLoaded else { return }
        if let task = loadingTask { return try await task.value }
        let task = Task { try await self.loadModels() }
        loadingTask = task
        defer { loadingTask = nil }
        try await task.value
    }

    private func loadModels() async throws {
        // The policy is logged once here, for both runtimes; `.automatic` decides per pass. The fp32
        // bundle is fetched now whenever a pass can need it, so a later long pass never waits on the network.
        logger.info(vocoderPrecision.loadDescription(vocoderUnits: computeUnits.vocoder))
        let fetchesFloat32 = vocoderPrecision.mayRunFloat32(vocoderUnits: computeUnits.vocoder)
        if version == .v3 {
            guard #available(macOS 15, iOS 18, tvOS 18, *) else {
                throw KokoroAneError.inputProcessingFailed("ANE-v3 requires macOS 15 / iOS 18 or newer")
            }
            // Any routing but Prosody on the GPU, whose RNN aborts the process in MPSGraph
            // (`GPURNNOps.mm: JIT not supported`, Documentation/TTS/Benchmarks.md). The base
            // stages follow the routing per stage, so an app can move one off a failing
            // compute path (PostAlbert #1155, Alignment #1172). The static Albert and
            // decoder buckets always run on the ANE.
            guard computeUnits.prosody != .cpuAndGPU, computeUnits.prosody != .all else {
                throw KokoroAneError.inputProcessingFailed(
                    "ANE-v3 cannot run Prosody on the GPU: its RNN aborts the process in MPSGraph")
            }
            // The route is decided by the routing and the variant (`KokoroAneV3FoldedGenerator.directory`),
            // so `ensure` fetches the decoders and the pinned fold packages for it.
            let foldDirectory = KokoroAneV3FoldedGenerator.directory(
                v3Root: try KokoroAneV3Assets.cacheDirectory(variant: variant, directory: directory),
                variant: variant, enabled: foldedGenerator)
            let usesFolded = KokoroAneV3Pipeline.usesFoldedGenerator(computeUnits, foldDirectory: foldDirectory)
            let root = try await KokoroAneV3Assets.ensure(
                variant: variant, directory: directory,
                fastVocoder: KokoroAneV3Pipeline.usesFastVocoder(computeUnits), foldedGenerator: usesFolded,
                fp32Vocoder: fetchesFloat32)
            let loadedVocab = try KokoroAneVocab.load(from: root.appendingPathComponent("vocab.json"))
            let voiceURL = try await KokoroAneV3Assets.ensureVoice(variant.defaultVoice, variant: variant, root: root)
            let defaultPack = try KokoroAneVoicePack.load(from: voiceURL)
            let pipeline = try KokoroAneV3Pipeline(
                baseDirectory: root.appendingPathComponent("base"),
                fastDirectory: root.appendingPathComponent("fast"),
                decoderDirectory: root.appendingPathComponent("decoder"),
                foldDirectory: usesFolded ? foldDirectory : nil,
                computeUnits: computeUnits, vocoderPrecision: vocoderPrecision)
            if usesFolded, let foldDirectory {
                // Each bucket's packages are loaded, and gated on the compute plan, by the first pass
                // that lands in it; a refusal is logged then (`KokoroAneV3Pipeline.loadedBucket`).
                let buckets = pipeline.foldedBuckets
                logger.info(
                    buckets.isEmpty
                        ? "ANE-v3 folded generator off: no fold packages, base chain on the Metal-free route"
                        : "ANE-v3 folded generator on: buckets \(buckets) from \(foldDirectory.path), "
                            + "loaded on first use")
            }
            try Task.checkCancellation()
            v3Pipeline = pipeline
            vocab = loadedVocab
            voicePacks[variant.defaultVoice] = defaultPack
            repoDirectory = root
            return
        }

        let repoDir = try await KokoroAneResourceDownloader.ensureModels(
            variant: variant, directory: directory,
            additionalModelNames: fetchesFloat32 ? [ModelNames.KokoroAne.vocoderFloat32] : [])

        logger.info("Loading 7 KokoroAne CoreML models from \(repoDir.path)...")
        let loadStart = Date()

        var pendingModels: [KokoroAneStage: MLModel] = [:]
        for stage in KokoroAneStage.allCases {
            let bundleName = Self.bundleName(for: stage, vocoderPrecision: vocoderPrecision)
            let stageStart = Date()
            let model = try Self.openModel(
                named: bundleName, in: repoDir, units: computeUnits.units(for: stage))
            let stageElapsed = Date().timeIntervalSince(stageStart) * 1000
            pendingModels[stage] = model
            logger.info("  loaded \(bundleName) in \(String(format: "%.0f", stageElapsed)) ms")
        }
        let elapsed = Date().timeIntervalSince(loadStart)
        logger.info("All 7 KokoroAne models loaded in \(String(format: "%.2f", elapsed))s")

        // Load vocab.json before publishing models so retry semantics stay
        // consistent: vocab failure also leaves `self.models` empty.
        let vocabURL = repoDir.appendingPathComponent(ModelNames.KokoroAne.vocab)
        let loadedVocab = try KokoroAneVocab.load(from: vocabURL)
        logger.info("Loaded vocab (\(loadedVocab.map.count) entries)")

        // Commit. Past this point a partial-failure retry would re-download
        // and recompile, which is OK — that's the documented contract.
        try Task.checkCancellation()
        self.models = pendingModels
        self.vocab = loadedVocab
        self.repoDirectory = repoDir

        // Pre-load the default voice. Voice-pack failure does not invalidate
        // the model cache (voices are mutable runtime state).
        _ = try await voicePack(variant.defaultVoice)
    }

    /// Loads `<repoDir>/<bundleName>` on `units`, as every legacy stage and the on-demand fp32 Vocoder are.
    private static func openModel(named bundleName: String, in repoDir: URL, units: MLComputeUnits) throws -> MLModel {
        let url = repoDir.appendingPathComponent(bundleName)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw KokoroAneError.modelNotLoaded(bundleName)
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = units
        cfg.allowLowPrecisionAccumulationOnGPU = true
        return try MLModel(contentsOf: url, configuration: cfg)
    }

    // MARK: - Vocoder precision per pass

    /// Legacy: the Vocoder a pass of `acousticFrames` runs
    /// (``KokoroAneVocoderPrecision/resolved(vocoderUnits:acousticFrames:)``): the preloaded bundle, or,
    /// under `.automatic` on the CPU path from ``KokoroAneVocoderPrecision/float32Frames`` frames, the fp32
    /// `KokoroVocoder_v2`, loaded by the first such pass (``ensureVocoderFloat32()``) and kept. Records
    /// ``lastVocoderPrecision``.
    func vocoderModel(acousticFrames: Int) async throws -> MLModel {
        let precision = vocoderPrecision.resolved(vocoderUnits: computeUnits.vocoder, acousticFrames: acousticFrames)
        lastVocoderPrecision = precision
        guard precision == .float32, vocoderPrecision.loadsFloat32OnDemand(vocoderUnits: computeUnits.vocoder)
        else { return try model(for: .vocoder) }
        return try await ensureVocoderFloat32(acousticFrames: acousticFrames)
    }

    /// The on-demand fp32 Vocoder is loaded: legacy ``vocoderModel(acousticFrames:)`` or the v3 base chain
    /// has run a pass of ``KokoroAneVocoderPrecision/float32Frames`` frames or more under `.automatic` on
    /// the CPU path. Always false for an explicit precision, whose one bundle loads with the chain.
    var isVocoderFloat32Loaded: Bool {
        version == .v3 ? v3Pipeline?.isVocoderFloat32Loaded ?? false : vocoderFloat32 != nil
    }

    /// Legacy: have the fp32 Vocoder loaded, loading it now or awaiting the load in flight, like
    /// ``ensureBaseAlbert()``: the load runs detached so the actor stays free for other passes
    /// meanwhile, a failed load is thrown to every waiter and forgotten so the next pass tries again,
    /// and a load cancelled by ``cleanup()`` surfaces as ``KokoroAneError/modelNotLoaded(_:)``.
    private func ensureVocoderFloat32(acousticFrames: Int) async throws -> MLModel {
        if let vocoderFloat32 { return vocoderFloat32 }
        guard let repoDir = repoDirectory, isLoaded else {
            throw KokoroAneError.modelNotLoaded(ModelNames.KokoroAne.vocoderFloat32)
        }
        let task = vocoderFloat32Task ?? makeVocoderFloat32Task(repoDir: repoDir, acousticFrames: acousticFrames)
        vocoderFloat32Task = task
        defer { if vocoderFloat32Task == task { vocoderFloat32Task = nil } }
        let model: MLModel
        do {
            model = try await task.value
        } catch is CancellationError where !Task.isCancelled {
            throw KokoroAneError.modelNotLoaded(ModelNames.KokoroAne.vocoderFloat32)
        }
        // The store may have been cleaned up during the load; the loaded model then belongs to nobody.
        guard isLoaded else { throw KokoroAneError.modelNotLoaded(ModelNames.KokoroAne.vocoderFloat32) }
        vocoderFloat32 = model
        return model
    }

    /// The bundle was fetched with the chain (``loadModels()``); if it went missing since (an app may
    /// prune the cache), the download is verified again and the load tried once more.
    private func makeVocoderFloat32Task(repoDir: URL, acousticFrames: Int) -> Task<MLModel, Error> {
        let units = computeUnits.vocoder
        let variant = variant
        let directory = directory
        let logger = logger
        let bundleName = ModelNames.KokoroAne.vocoderFloat32
        return Task.detached(priority: .userInitiated) {
            let start = Date()
            let model: MLModel
            do {
                try Task.checkCancellation()
                model = try Self.openModel(named: bundleName, in: repoDir, units: units)
            } catch let error as CancellationError {
                throw error
            } catch {
                logger.warning("\(bundleName) failed to load (\(error.localizedDescription)); re-checking the download")
                let repoDir = try await KokoroAneResourceDownloader.ensureModels(
                    variant: variant, directory: directory, additionalModelNames: [bundleName])
                try Task.checkCancellation()
                model = try Self.openModel(named: bundleName, in: repoDir, units: units)
            }
            try Task.checkCancellation()
            logger.info(
                "Loaded \(bundleName) (fp32) in \(Int(Date().timeIntervalSince(start) * 1000)) ms for a "
                    + "\(acousticFrames)-frame pass: from \(KokoroAneVocoderPrecision.float32Frames) acoustic frames "
                    + "the fp16 Vocoder corrupts the opening on the Core ML CPU path (#1135)")
            return model
        }
    }

    // MARK: - ANE-v3 deferred base Albert and prewarm

    /// v3: whether the flexible base Albert, which inputs above the largest
    /// static bucket (64 tokens) use, is loaded. The store loads it on the first
    /// such request, or in the background after ``startLoadingBaseAlbert()``.
    var isBaseAlbertLoaded: Bool {
        v3Pipeline?.isBaseAlbertLoaded ?? false
    }

    /// v3: the folded ANE generator serves this routing (fold packages beside the decoder buckets on
    /// a Metal-free route) and no package has been refused or failed yet
    /// (``KokoroAneV3Pipeline/isFoldedGeneratorActive``). The packages themselves are loaded by the
    /// first pass in each bucket, so this is true before any has been loaded.
    var isFoldedGeneratorActive: Bool {
        v3Pipeline?.isFoldedGeneratorActive ?? false
    }

    /// v3: the decoder buckets a pass can take, in acoustic frames, ascending
    /// (``KokoroAneV3Pipeline/decoderBuckets``); empty on the base chain and before the store loads.
    var v3DecoderBuckets: [Int] { v3Pipeline?.decoderBuckets ?? [] }

    /// v3: the decoder buckets whose models are loaded (``KokoroAneV3Pipeline/loadedBuckets``).
    var v3LoadedBuckets: [Int] { v3Pipeline?.loadedBuckets ?? [] }

    /// v3: the largest decoder bucket a pass can take, which the text API packs sentences up to;
    /// `nil` when every pass runs the base chain (``KokoroAneV3Pipeline/largestDecoderBucket``).
    var v3LargestDecoderBucket: Int? { v3Pipeline?.largestDecoderBucket }

    /// v3: the largest static Albert bucket in tokens (``KokoroAneV3Pipeline/maxStaticTokens``); 0 before load.
    var v3MaxStaticTokens: Int { v3Pipeline?.maxStaticTokens ?? 0 }

    /// v3: start loading the base Albert off the actor, unless it is loaded or
    /// loading already, and install it when the load completes, so
    /// ``isBaseAlbertLoaded`` turns true without a request asking for it. No-op
    /// before ``loadIfNeeded()`` and on the legacy runtime. A failed load is
    /// logged here; the next request that needs the model tries again.
    func startLoadingBaseAlbert() {
        guard let pipeline = v3Pipeline, !pipeline.isBaseAlbertLoaded, baseAlbertTask == nil else { return }
        baseAlbertTask = makeBaseAlbertTask(for: pipeline)
        // Actor-isolated: awaits the detached load, then installs through the same path a
        // request takes. `cleanup()` cancels the load, which surfaces here as `modelNotLoaded`.
        Task {
            do {
                try await ensureBaseAlbert()
            } catch is CancellationError {
            } catch {
                if v3Pipeline == nil {
                    logger.info("v3 base Albert background load ended: the store was cleaned up")
                } else {
                    logger.warning("v3 base Albert background load failed: \(error.localizedDescription)")
                }
            }
        }
    }

    /// v3: have the base Albert installed, loading it now or awaiting the load in
    /// flight. A failed load is thrown to every waiter and forgotten, so the next
    /// call tries again. ``cleanup()`` cancels a load in flight: a waiter whose
    /// own task is still running then gets ``KokoroAneError/modelNotLoaded(_:)``,
    /// the error a request on a cleaned-up store gets, not a `CancellationError`
    /// that would read as its own cancellation.
    func ensureBaseAlbert() async throws {
        guard let pipeline = v3Pipeline else { throw KokoroAneError.modelNotLoaded("ANE-v3") }
        if pipeline.isBaseAlbertLoaded { return }
        let task = baseAlbertTask ?? makeBaseAlbertTask(for: pipeline)
        baseAlbertTask = task
        defer { if baseAlbertTask == task { baseAlbertTask = nil } }
        let model: MLModel
        do {
            model = try await task.value
        } catch is CancellationError where !Task.isCancelled {
            throw KokoroAneError.modelNotLoaded("ANE-v3")
        }
        pipeline.installBaseAlbert(model)
    }

    /// The load runs detached so the actor stays free for short requests
    /// meanwhile (`MLModel(contentsOf:)` blocks for ~410 ms on an M5 Pro). It
    /// captures only the paths and routing, never the pipeline. If the compiled
    /// bundle, or its source, went missing or unloadable since the store loaded
    /// (an app may delete the sources after the first compile, #1043), the
    /// pinned assets are verified again, fetching what is gone, and the load is
    /// tried once more.
    private func makeBaseAlbertTask(for pipeline: KokoroAneV3Pipeline) -> Task<MLModel, Error> {
        let baseDirectory = pipeline.baseDirectory
        let computeUnits = computeUnits
        let variant = variant
        let directory = directory
        let logger = logger
        return Task.detached(priority: .userInitiated) {
            let start = Date()
            do {
                try Task.checkCancellation()
                let model = try KokoroAneV3Pipeline.openBaseAlbert(
                    baseDirectory: baseDirectory, computeUnits: computeUnits)
                try Task.checkCancellation()
                logger.info("Loaded the v3 base Albert in \(Int(Date().timeIntervalSince(start) * 1000)) ms")
                return model
            } catch let error as CancellationError {
                throw error
            } catch {
                logger.warning(
                    "v3 base Albert failed to load (\(error.localizedDescription)); re-checking the pinned assets")
                _ = try await KokoroAneV3Assets.ensure(
                    variant: variant, directory: directory,
                    fastVocoder: KokoroAneV3Pipeline.usesFastVocoder(computeUnits))
                try Task.checkCancellation()
                return try KokoroAneV3Pipeline.openBaseAlbert(baseDirectory: baseDirectory, computeUnits: computeUnits)
            }
        }
    }

    /// v3: the stages were warmed by ``prewarm()`` since the store loaded; cleared
    /// by ``cleanup()``.
    var isPrewarmed: Bool { prewarmed }

    /// v3: one discarded pass per static Albert bucket and per decoder bucket with the default voice
    /// (``KokoroAneV3Pipeline/prewarm(style:)``), so the first request skips each stage's first-call
    /// cost; every decoder bucket on disk is loaded here, which the requests would otherwise do on
    /// first use. Returns the wall time per stage; empty on the legacy runtime, which loads everything
    /// up front, and on a second call before ``cleanup()``, since the stages stay warm.
    func prewarm() async throws -> [String: Double] {
        guard version == .v3, !prewarmed else { return [:] }
        guard let pipeline = v3Pipeline else { throw KokoroAneError.modelNotLoaded("ANE-v3") }
        let pack = try await voicePack(variant.defaultVoice)
        let (styleS, styleTimbre) = pack.slice(for: KokoroAneSentenceChunker.v3MaxPhonemes / 2)
        let timings = try await pipeline.prewarm(style: styleTimbre + styleS)
        prewarmed = true
        return timings
    }

    /// v3: one pass, both stages in turn (``encodeV3(inputIds:styleS:styleTimbre:speed:pauses:)``
    /// then ``decodeV3(_:)``). The text API's multi-chunk requests schedule the two stages
    /// themselves so one chunk's decode overlaps the next chunk's encode.
    func synthesizeV3(
        inputIds: [Int32], styleS: [Float], styleTimbre: [Float], speed: Float,
        pauses: [KokoroAnePauses.Span] = []
    ) async throws -> KokoroAneSynthesisResult {
        try await decodeV3(
            try await encodeV3(
                inputIds: inputIds, styleS: styleS, styleTimbre: styleTimbre, speed: speed, pauses: pauses))
    }

    /// v3 stage 1 (``KokoroAneV3Pipeline/encode(inputIds:style:speed:pauses:)``). The pipeline runs
    /// the stage on its own executor, so the actor is free while it runs: a caller can hold one
    /// chunk's encode and another chunk's decode in flight at once.
    func encodeV3(
        inputIds: [Int32], styleS: [Float], styleTimbre: [Float], speed: Float,
        pauses: [KokoroAnePauses.Span] = []
    ) async throws -> KokoroAneV3Pipeline.Encoded {
        guard var pipeline = v3Pipeline else { throw KokoroAneError.modelNotLoaded("ANE-v3") }
        // Inputs above the largest static bucket wait for the base Albert. The
        // store may have been cleaned up and reloaded during the wait, so re-read
        // the pipeline and check again.
        while pipeline.needsBaseAlbert(tokenCount: inputIds.count) {
            try await ensureBaseAlbert()
            guard let current = v3Pipeline else { throw KokoroAneError.modelNotLoaded("ANE-v3") }
            pipeline = current
        }
        return try await pipeline.encode(inputIds: inputIds, style: styleTimbre + styleS, speed: speed, pauses: pauses)
    }

    /// v3 stage 2 (``KokoroAneV3Pipeline/decode(_:)``) on an encode from this store, as the result a
    /// pass reports. Records ``lastVocoderPrecision``.
    func decodeV3(_ encoded: KokoroAneV3Pipeline.Encoded) async throws -> KokoroAneSynthesisResult {
        guard let pipeline = v3Pipeline else { throw KokoroAneError.modelNotLoaded("ANE-v3") }
        let result = try await pipeline.decode(encoded)
        lastVocoderPrecision = result.vocoderPrecision
        return KokoroAneSynthesisResult(
            samples: result.samples, sampleRate: KokoroAneConstants.sampleRate,
            encoderTokens: encoded.inputIds.count, acousticFrames: result.acousticFrames,
            timings: Self.stageTimings(result.stageMilliseconds), inputIds: encoded.inputIds,
            predictedDurations: result.durationFrames, usedFastVocoder: result.usedFastVocoder)
    }

    /// The per-stage timings a v3 pass reports, from the pipeline's stage keys.
    static func stageTimings(_ stages: [String: Double]) -> KokoroAneStageTimings {
        var timings = KokoroAneStageTimings()
        timings.albert = stages.filter { $0.key == "Albert" || $0.key.hasPrefix("Albert_") }.values.reduce(0, +)
        timings.postAlbert = stages["PostAlbert", default: 0]
        timings.alignment = stages["Alignment", default: 0]
        timings.prosody = stages["Prosody", default: 0]
        timings.noise = stages["Noise", default: 0]
        // The first pass that needs the fp32 Vocoder loads it; that wait is charged to the stage.
        timings.vocoder = stages["Vocoder", default: 0] + stages["VocoderLoad", default: 0]
        timings.tail = stages["Tail", default: 0]
        timings.nativeSource = stages["NativeSource", default: 0]
        // The first pass in a decoder bucket loads its decoder (and fold package); charged to the decoder.
        timings.decoder =
            stages.filter { $0.key.hasPrefix("Decoder_") }.values.reduce(0, +) + stages["BucketLoad", default: 0]
        // Folded route: input folding, the ANE package and the host iSTFT tail together.
        timings.generator =
            stages["SourceGenerator", default: 0] + stages["FoldedInputs", default: 0]
            + stages["FoldedGenerator", default: 0] + stages["FoldedTail", default: 0]
        return timings
    }

    /// Legacy: the model loaded for `stage`. For `.vocoder` this is the preloaded bundle; a pass takes its
    /// Vocoder from ``vocoderModel(acousticFrames:)``, which adds the fp32 one on demand.
    public func model(for stage: KokoroAneStage) throws -> MLModel {
        guard let m = models[stage] else {
            throw KokoroAneError.modelNotLoaded(stage.bundleName)
        }
        return m
    }

    public func vocabulary() throws -> KokoroAneVocab {
        guard let v = vocab else {
            throw KokoroAneError.modelNotLoaded("vocab.json")
        }
        return v
    }

    public func voicePack(_ voice: String) async throws -> KokoroAneVoicePack {
        if let cached = voicePacks[voice] { return cached }
        guard let repoDir = repoDirectory else {
            throw KokoroAneError.modelNotLoaded("voice pack (repo not initialized)")
        }
        let url: URL
        if version == .v3 {
            url = try await KokoroAneV3Assets.ensureVoice(voice, variant: variant, root: repoDir)
        } else {
            url = try await KokoroAneResourceDownloader.ensureVoicePack(
                voice, repoDirectory: repoDir, variant: variant)
        }
        let pack = try KokoroAneVoicePack.load(from: url)
        voicePacks[voice] = pack
        logger.info("Loaded voice pack '\(voice)'")
        return pack
    }

    public var isLoaded: Bool {
        (version == .v3 ? v3Pipeline != nil : models.count == KokoroAneStage.allCases.count) && vocab != nil
    }

    /// Lazy-load and cache the Mandarin G2P pipeline (binary dicts +
    /// bopomofo mapper, optional jieba HMM). Only used by
    /// ``KokoroAneVariant/mandarin``. Idempotent within a single store
    /// lifetime; cached values are held by value so cleanup() drops
    /// them cleanly.
    ///
    /// The jieba HMM tables are best-effort: if their HuggingFace
    /// artefacts are unavailable (404 / network error) the pipeline
    /// silently falls back to the FMM + per-char-singles path. The
    /// Mandarin variant stays fully functional in that mode — HMM is
    /// a quality booster for OOV proper-noun boundaries, not a hard
    /// dependency.
    public func mandarinG2PPipeline() async throws -> MandarinG2P {
        if let g2p = mandarinG2P { return g2p }
        guard variant == .mandarin else {
            throw KokoroAneError.inputProcessingFailed(
                "Mandarin G2P requested on a non-mandarin store")
        }
        guard let repoDir = repoDirectory else {
            throw KokoroAneError.modelNotLoaded("Mandarin G2P (repo not initialized)")
        }
        let g2pDir = try await KokoroAneResourceDownloader.ensureMandarinG2P(
            repoDirectory: repoDir)
        let phrasesURL = g2pDir.appendingPathComponent(
            KokoroAneConstants.g2pPinyinPhrasesFile)
        let singlesURL = g2pDir.appendingPathComponent(
            KokoroAneConstants.g2pPinyinSingleFile)
        let dict = try MandarinPinyinDict.load(
            singlesURL: singlesURL, phrasesURL: phrasesURL)

        // Best-effort jieba HMM. ensureMandarinJiebaHmm returns nil
        // when any artefact is missing (no throw); table-loader
        // failures are also caught here so a corrupt cache doesn't
        // break the pipeline outright.
        var jiebaHmm: MandarinJiebaHmm? = nil
        if let hmmDir = await KokoroAneResourceDownloader.ensureMandarinJiebaHmm(
            repoDirectory: repoDir)
        {
            do {
                let tables = try MandarinJiebaHmmTables.load(directory: hmmDir)
                jiebaHmm = MandarinJiebaHmm(tables: tables)
                logger.info(
                    "Loaded jieba HMM tables (emit chars=\(tables.emit.count))")
            } catch {
                logger.warning(
                    "Jieba HMM tables failed to parse "
                        + "(\(error.localizedDescription)); HMM segmentation disabled.")
            }
        }

        let g2pw = await loadG2pwIfAvailable(repoDirectory: repoDir)
        var pipeline = MandarinG2P(dict: dict, jiebaHmm: jiebaHmm, g2pw: g2pw)
        pipeline.customLexicon = mandarinCustomLexicon
        mandarinG2P = pipeline
        logger.info(
            "Loaded Mandarin G2P (phrases=\(dict.phrases.count), "
                + "singles=\(dict.singles.count), "
                + "jieba=\(jiebaHmm != nil), g2pw=\(g2pw == nil ? "off" : "on"))"
        )
        return pipeline
    }

    /// Lazy-load and cache the Japanese frontend (MeCab over the trimmed
    /// unidic-lite dictionary + Cutlet rules). The asset download is
    /// independent of the CoreML model download and occurs only when a caller
    /// supplies plain Japanese text.
    func japaneseG2PPipeline() async throws -> JapaneseG2P {
        if let japaneseG2P { return japaneseG2P }
        guard variant == .japanese else {
            throw KokoroAneError.inputProcessingFailed(
                "Japanese G2P requested on a non-japanese store")
        }
        let repoDirectory =
            try repoDirectory
            ?? KokoroAneResourceDownloader.repositoryDirectory(
                variant: .japanese, directory: directory)
        let g2pDirectory = try await KokoroAneResourceDownloader.ensureJapaneseG2P(repoDirectory: repoDirectory)
        let pipeline = try JapaneseG2P(directory: g2pDirectory)
        japaneseG2P = pipeline
        logger.info("Loaded Japanese G2P (MeCab + Cutlet)")
        return pipeline
    }

    /// Lazy-load and cache the French frontend: `fr_lexicon_cache.json` plus
    /// the CharsiuG2P CoreML fallback for words it does not list. Both live
    /// in the shared kokoro cache directory, like the English lexicon.
    func frenchG2PPipeline() async throws -> FrenchG2P {
        if let frenchG2P { return frenchG2P }
        guard variant == .french else {
            throw KokoroAneError.inputProcessingFailed("French G2P requested on a non-french store")
        }
        let lexiconURL = try await KokoroAneResourceDownloader.ensureLexiconCache(
            KokoroAneConstants.frenchLexiconCacheFile, directory: directory)
        let lexicon = try KokoroAneLexicon(contentsOf: lexiconURL)
        let directory = self.directory
        let multilingualG2P = MultilingualG2PModel.shared(directory: directory)
        let pipeline = FrenchG2P(lexicon: lexicon) { word in
            try await KokoroAneResourceDownloader.ensureMultilingualG2PAssets(directory: directory)
            return try await multilingualG2P.phonemize(word: word, language: .french)?.joined()
        }
        frenchG2P = pipeline
        logger.info("Loaded French G2P (\(lexicon.count) lexicon entries)")
        return pipeline
    }

    /// Spanish exceptions lexicon (`es_lexicon_cache.json`). Best effort: when
    /// it cannot be fetched the spelling rules run alone, as English falls
    /// back to BART G2P without its lexicon. A failure is retried after
    /// ``lexiconRetryInterval`` (or after `cleanup()`), not on every call.
    func spanishLexicon() async -> KokoroAneLexicon {
        if let spanishLexiconCache { return spanishLexiconCache }
        // After a failed fetch, run on the rules alone for a while instead of
        // stalling every utterance on another network attempt.
        if let retryAfter = spanishLexiconRetryAfter, Date() < retryAfter { return .empty }
        do {
            let url = try await KokoroAneResourceDownloader.ensureLexiconCache(
                KokoroAneConstants.spanishLexiconCacheFile, directory: directory)
            let lexicon = try KokoroAneLexicon(contentsOf: url)
            spanishLexiconCache = lexicon
            logger.info("Loaded Spanish lexicon (\(lexicon.count) exceptions)")
            return lexicon
        } catch {
            logger.warning("Spanish lexicon unavailable (\(error.localizedDescription)); using spelling rules only")
            spanishLexiconRetryAfter = Date().addingTimeInterval(Self.lexiconRetryInterval)
            return .empty
        }
    }

    /// Best-effort load of the g2pW polyphone disambiguator. Returns
    /// `nil` (and logs) when the assets are missing or fail to load,
    /// so the Mandarin G2P pipeline can keep running on the dict
    /// alone.
    private func loadG2pwIfAvailable(repoDirectory: URL) async -> MandarinG2pwModel? {
        guard
            let g2pwDir = await KokoroAneResourceDownloader.ensureMandarinG2pw(
                repoDirectory: repoDirectory)
        else { return nil }

        let vocabURL = g2pwDir.appendingPathComponent(KokoroAneConstants.g2pwVocabFile)
        let polyURL = g2pwDir.appendingPathComponent(
            KokoroAneConstants.g2pwPolyphonicCharsFile)
        let modelURL = g2pwDir.appendingPathComponent(KokoroAneConstants.g2pwModelBundle)

        do {
            let tokenizer = try MandarinBertTokenizer.load(vocabURL: vocabURL)
            let catalog = try MandarinPolyphoneCatalog.load(fileURL: polyURL)
            let config = MLModelConfiguration()
            // CPU only: the masked-softmax tail of this bundle comes back
            // unnormalised on the ANE (candidate mass ≈ 0.01 instead of
            // 1) and the GPU path pays a ~2.5 s per-process compile.
            // fp32 CPU is exact at ~47 ms per polyphone query.
            config.computeUnits = .cpuOnly
            let model = try MLModel(contentsOf: modelURL, configuration: config)
            return try MandarinG2pwModel(
                model: model, tokenizer: tokenizer, catalog: catalog)
        } catch {
            // Assets are on disk but unusable — louder than the
            // missing-asset case so a stale bundle doesn't hide behind
            // the dict fallback.
            logger.warning(
                "g2pW load failed (\(error.localizedDescription)) — "
                    + "Mandarin G2P will run dict-only")
            return nil
        }
    }

    /// Install (or clear) the user-supplied Mandarin pronunciation
    /// override. The lexicon is cached on the store so it survives a
    /// pipeline rebuild, and is pushed into the live ``MandarinG2P``
    /// instance immediately if one is already loaded. Calling on a
    /// non-mandarin store stores the value but has no synthesis effect
    /// (the pipeline is never instantiated for English).
    public func setMandarinCustomLexicon(_ lexicon: MandarinCustomLexicon) {
        mandarinCustomLexicon = lexicon
        if mandarinG2P != nil {
            mandarinG2P?.customLexicon = lexicon
        }
    }

    public func cleanup() {
        loadingTask?.cancel()
        baseAlbertTask?.cancel()
        baseAlbertTask = nil
        vocoderFloat32Task?.cancel()
        vocoderFloat32Task = nil
        vocoderFloat32 = nil
        lastVocoderPrecision = nil
        prewarmed = false
        v3Pipeline = nil
        models.removeAll()
        voicePacks.removeAll()
        vocab = nil
        repoDirectory = nil
        mandarinG2P = nil
        japaneseG2P = nil
        frenchG2P = nil
        spanishLexiconCache = nil
        spanishLexiconRetryAfter = nil
    }
}
#endif
