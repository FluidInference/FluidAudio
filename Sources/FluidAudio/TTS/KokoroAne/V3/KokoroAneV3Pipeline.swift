#if TTS
@preconcurrency import CoreML
import Foundation
import os

/// ANE-v3 runtime. Owned by KokoroAneModelStore.
/// Supply the selected language's pinned base assets,
/// export-fast-pipeline assets, and the masked split-decoder assets separately.
/// Uses original models for requests outside available static buckets, and for
/// every request on a Metal-free routing without the folded generator (no fold
/// directory, or packages that do not load; see ``usesFastVocoder(_:)`` and
/// ``usesFoldedGenerator(_:foldDirectory:)``).
///
/// A pass has two stages that use disjoint model sets: ``encode(inputIds:style:speed:pauses:)``
/// (Albert, PostAlbert, the native alignment, Prosody) and ``decode(_:)`` (the masked decoder with
/// the native source and the folded or fused generator, or the base Noise/Vocoder/Tail chain).
/// Each stage runs one pass at a time; a second caller suspends until the stage is free. The
/// manager overlaps one chunk's decode with the next chunk's encode (`KokoroAneChunkPipeline`), so
/// the next chunk's front stages run while the Neural Engine holds the generator.
/// ``synthesize(inputIds:style:speed:pauses:)`` runs both stages in turn for callers that take one
/// pass at a time. All model state is immutable after `init`, except the on-demand models, which
/// are read and written under a lock, so the two stages never share mutable state.
///
/// The flexible base Albert, which only inputs above the largest static bucket
/// use, is not loaded by `init`: the store opens it on demand
/// (``openBaseAlbert(baseDirectory:computeUnits:)``) and installs it with
/// ``installBaseAlbert(_:)``. The decoder buckets are not loaded by `init` either: `init` only lists
/// the buckets with a masked decoder (and, on the Metal-free route, a fold package) on disk, and the
/// first pass whose frames land in a bucket loads its decoder and fold package, gated on the compute
/// plan, before it takes the decode stage (``loadedBucket(forFrames:)``, ``KokoroAneLazyTable``).
/// ``prewarm(style:)`` loads and warms every bucket.
final class KokoroAneV3Pipeline: Sendable {
    struct Result: Sendable {
        let samples: [Float]
        let acousticFrames: Int
        let durationFrames: [Int32]
        /// Wall time per stage. Stages that overlap each count their own time: the native source
        /// runs beside the decoder, and one chunk's encode beside the previous chunk's decode, so
        /// the sum can exceed the wall time of a pass.
        let stageMilliseconds: [String: Double]
        /// The request fit a decoder bucket and ran the masked decoder with the
        /// SourceGenerator (GPU route) or the folded ANE generator (Metal-free route).
        let usedFastVocoder: Bool
        /// The precision the base Vocoder ran with; `nil` when a decoder bucket served the request.
        let vocoderPrecision: KokoroAneVocoderPrecision?
    }

    /// Output of ``encode(inputIds:style:speed:pauses:)``: everything ``decode(_:)`` needs, as
    /// values, so a chunk can be encoded by one task and decoded by another. The fp16 `asr` keeps
    /// its bits and the Prosody curves are read as floats, so the decoder and the base chain see the
    /// same arrays a single-threaded pass builds.
    struct Encoded: Sendable {
        let inputIds: [Int32]
        /// Timbre (128) then style (128).
        let voice: [Float]
        let durations: [Int32]
        let silentFrames: [Range<Int>]
        let acousticFrames: Int
        /// Native alignment's `asr`, fp16 bits of `[1, asrChannels, acousticFrames]`.
        let asr: [UInt16]
        let asrChannels: Int
        let f0: [Float]
        let f0Shape: [Int]
        let noise: [Float]
        let noiseShape: [Int]
        /// The encode stage's wall time per stage, carried into ``Result/stageMilliseconds``.
        let stageMilliseconds: [String: Double]
    }

    /// Runs one stage's passes one at a time. The body runs isolated to the actor, so a second
    /// caller suspends instead of blocking a thread while the first pass holds the stage's models.
    private actor Stage {
        func run<T: Sendable>(_ body: @Sendable () throws -> T) throws -> T {
            try body()
        }
    }

    private let models: [String: MLModel]
    private let vocoderPrecision: KokoroAneVocoderPrecision
    private let vocoderUnits: MLComputeUnits
    /// Models the store or a pass loads after `init`.
    private struct OnDemand {
        /// Flexible base Albert for inputs above ``maxStaticTokens``; nil until ``installBaseAlbert(_:)``.
        var baseAlbert: MLModel?
        /// The fp32 Vocoder loaded on demand by the first pass of ``KokoroAneVocoderPrecision/float32Frames``
        /// frames or more under `.automatic` on the CPU path (``vocoderModel(_:acousticFrames:timings:)``);
        /// `models["Vocoder"]` is the preloaded bundle.
        var vocoderFloat32: MLModel?
    }
    private let onDemand = OSAllocatedUnfairLock(initialState: OnDemand())
    private let albertBuckets: [Int]
    /// Buckets with a masked decoder on disk (and a fold package on the Metal-free route), ascending;
    /// each is loaded by the first pass that lands in it (``loadedBucket(forFrames:)``). Empty when
    /// neither the fast vocoder nor the folded generator is on.
    private let bucketCandidates: [Int]
    private let decoderDirectory: URL
    private let source: KokoroAneV3NativeSource?
    private let postAlbertUnits: MLComputeUnits
    /// Folder of the pinned base stages, for ``openBaseAlbert(baseDirectory:computeUnits:)``.
    let baseDirectory: URL
    /// Set on the Metal-free route when fold packages are present: the masked decoder then feeds
    /// `KokoroGeneratorFold_<bucket>`, loaded and gated on its compute plan with the decoder
    /// (``KokoroAneV3FoldedGenerator/gate(_:directory:)``).
    private let foldDirectory: URL?
    /// One decoder bucket's models, loaded together on first use.
    struct LoadedBucket: Sendable {
        /// Acoustic frames the bucket holds.
        let frames: Int
        let decoder: MLModel
        /// The bucket's fold package on the Metal-free route; `nil` on the GPU route.
        let folded: KokoroAneV3FoldedGenerator?
    }
    private let buckets = KokoroAneLazyTable<Int, LoadedBucket>()
    private struct FoldedState {
        /// Set for the rest of the pipeline's life once a folded predict fails or the placement gate
        /// refuses a package; see ``disableFoldedGenerator(after:bucket:)``.
        var disabled = false
        /// Test hook: the next folded predict throws (``failNextFoldedPredict()``).
        var failNextPredict = false
    }
    private let foldedState = OSAllocatedUnfairLock(initialState: FoldedState())
    private let encodeStage = Stage()
    private let decodeStage = Stage()
    private let logger = AppLogger(category: "KokoroAneV3Pipeline")
    private typealias Arrays = KokoroAneV3Arrays

    /// `foldDirectory`: where the `KokoroGeneratorFold_<bucket>` packages are looked up on a
    /// Metal-free routing; `nil` keeps the base chain there (see ``usesFoldedGenerator(_:foldDirectory:)``).
    /// `vocoderPrecision` picks the base Vocoder bundle loaded here (``baseModelName(_:vocoderPrecision:)``)
    /// and, under `.automatic` on `computeUnits.vocoder`'s CPU path, the one each pass runs; the store logs
    /// the policy. The decoder buckets and fold packages are listed, not loaded: the first pass in each
    /// bucket loads them (and the fold packages' compute-plan gate runs then; a refusal is not fatal, the
    /// base chain covers the request).
    init(
        baseDirectory: URL, fastDirectory: URL, decoderDirectory: URL, foldDirectory: URL? = nil,
        computeUnits: KokoroAneComputeUnits, vocoderPrecision: KokoroAneVocoderPrecision = .automatic
    ) throws {
        self.baseDirectory = baseDirectory
        self.decoderDirectory = decoderDirectory
        self.vocoderPrecision = vocoderPrecision
        vocoderUnits = computeUnits.vocoder
        postAlbertUnits = computeUnits.postAlbert
        albertBuckets = try Self.buckets(in: fastDirectory, prefix: "KokoroAlbert_")
        guard !albertBuckets.isEmpty else { throw KokoroAneV3Error.missingModel("Static buckets") }
        var loaded: [String: MLModel] = [:]
        // Base stages follow the caller's routing, so the OS 27 default
        // (`aneTailCpu`) keeps Noise and Tail off Metal like the legacy chain (#1103).
        // Alignment runs natively (`KokoroAneV3Alignment`, #1172), so its graph is not loaded.
        // The base Albert serves only inputs above the largest static bucket, which the text
        // API rarely produces, so it is loaded on demand (~410 ms of the load on an M5 Pro).
        for stage in KokoroAneStage.allCases where stage != .alignment && stage != .albert {
            loaded[Self.baseStageName(stage)] = try Self.openModel(
                in: baseDirectory, name: Self.baseModelName(stage, vocoderPrecision: vocoderPrecision),
                units: computeUnits.units(for: stage), lowPrecision: true)
        }
        for bucket in albertBuckets {
            loaded["Albert_\(bucket)"] = try Self.openModel(
                in: fastDirectory, name: "KokoroAlbert_\(bucket)", units: .cpuAndNeuralEngine)
        }
        let fast = Self.usesFastVocoder(computeUnits)
        var candidates: [Int] = []
        var folds: URL?
        if fast {
            candidates = try Self.buckets(in: decoderDirectory, prefix: "KokoroDecoderPre_")
            guard !candidates.isEmpty else { throw KokoroAneV3Error.missingModel("Static buckets") }
            loaded["SourceGenerator"] = try Self.openModel(
                in: fastDirectory, name: "KokoroSourceGenerator", units: computeUnits.tail)
        } else if let foldDirectory, Self.usesFoldedGenerator(computeUnits, foldDirectory: foldDirectory) {
            // Only buckets with both a masked decoder and a fold package; the base chain covers the rest,
            // and all of it when no package is there, or once a package fails to load or the compute plan
            // keeps it off the ANE (checked when the bucket is first used).
            let foldBuckets = KokoroAneV3FoldedGenerator.buckets(in: foldDirectory)
            candidates =
                foldBuckets.isEmpty
                ? [] : try Self.buckets(in: decoderDirectory, prefix: "KokoroDecoderPre_").filter(foldBuckets.contains)
            if !candidates.isEmpty { folds = foldDirectory }
        }
        source =
            candidates.isEmpty
            ? nil
            : try KokoroAneV3NativeSource(parametersURL: fastDirectory.appendingPathComponent("native-source.json"))
        bucketCandidates = candidates
        self.foldDirectory = folds
        models = loaded
    }

    /// Stage key used in `models` and `Result.stageMilliseconds` (`PostAlbert`, `Noise`, ...).
    private static func baseStageName(_ stage: KokoroAneStage) -> String {
        stage.rawValue.prefix(1).uppercased() + stage.rawValue.dropFirst()
    }

    /// Bundle under `base/` a stage loads with the chain (`KokoroNoise_v2`, `KokoroVocoder`, ...): the
    /// legacy chain's names without the extension, so the Vocoder follows the same precision (#1135).
    static func baseModelName(_ stage: KokoroAneStage, vocoderPrecision: KokoroAneVocoderPrecision) -> String {
        Self.baseName(KokoroAneModelStore.bundleName(for: stage, vocoderPrecision: vocoderPrecision))
    }

    /// `KokoroVocoder_v2.mlmodelc` -> `KokoroVocoder_v2`.
    private static func baseName(_ bundle: String) -> String {
        URL(fileURLWithPath: bundle).deletingPathExtension().lastPathComponent
    }

    /// Loads `<directory>/<name>.mlmodelc`, compiling it from the sibling `.mlpackage` first when
    /// the compiled bundle is missing or no longer loads.
    static func openModel(
        in directory: URL, name: String, units: MLComputeUnits, lowPrecision: Bool = false
    ) throws -> MLModel {
        try loadModel(in: directory, name: name, units: units, lowPrecision: lowPrecision).model
    }

    /// ``openModel(in:name:units:lowPrecision:)`` with the compiled bundle the model was loaded from.
    static func loadModel(
        in directory: URL, name: String, units: MLComputeUnits, lowPrecision: Bool = false
    ) throws -> (model: MLModel, compiledURL: URL) {
        let compiled = directory.appendingPathComponent(name + ".mlmodelc")
        let package = directory.appendingPathComponent(name + ".mlpackage")
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units
        configuration.allowLowPrecisionAccumulationOnGPU = lowPrecision
        // Same "compiled" test KokoroAneV3Assets.ensure uses to skip the
        // source package (#1043), so the two never disagree about a bundle.
        if KokoroAneV3Assets.isCompiledBundle(at: compiled) {
            do {
                return (try MLModel(contentsOf: compiled, configuration: configuration), compiled)
            } catch {
                // Corrupt or no-longer-loadable compiled bundle. Drop it so
                // the verified source is recompiled now, or, when the app
                // deleted the source, re-fetched by the next ensure().
                try? FileManager.default.removeItem(at: compiled)
                guard FileManager.default.fileExists(atPath: package.path) else { throw error }
            }
        } else if FileManager.default.fileExists(atPath: compiled.path) {
            // Directory without coremldata.bin: never loadable, recompile.
            try? FileManager.default.removeItem(at: compiled)
        }
        guard FileManager.default.fileExists(atPath: package.path) else {
            throw KokoroAneV3Error.missingModel(name)
        }
        let temporary = try MLModel.compileModel(at: package)
        defer { try? FileManager.default.removeItem(at: temporary) }
        let staging = compiled.appendingPathExtension(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: staging) }
        try FileManager.default.copyItem(at: temporary, to: staging)
        do {
            try FileManager.default.moveItem(at: staging, to: compiled)
        } catch {
            guard FileManager.default.fileExists(atPath: compiled.path) else { throw error }
        }
        return (try MLModel(contentsOf: compiled, configuration: configuration), compiled)
    }

    /// Bucket sizes of the `<prefix><bucket>.mlpackage` / `.mlmodelc` bundles in `directory`, ascending.
    private static func buckets(in directory: URL, prefix: String) throws -> [Int] {
        let names = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        return Array(
            Set(
                names.compactMap { url -> Int? in
                    guard ["mlpackage", "mlmodelc"].contains(url.pathExtension),
                        url.lastPathComponent.hasPrefix(prefix)
                    else { return nil }
                    return Int(url.deletingPathExtension().lastPathComponent.dropFirst(prefix.count))
                })
        ).sorted()
    }

    /// The fast vocoder (masked decoder + SourceGenerator) only pays off when
    /// SourceGenerator, a dynamic-shape fp32 graph, runs on the GPU. On CPU it
    /// is ~4x slower than the base Vocoder/Noise/Tail chain (M5 Pro, #1103),
    /// so a Metal-free routing uses the base chain, or the folded ANE generator.
    static func usesFastVocoder(_ computeUnits: KokoroAneComputeUnits) -> Bool {
        computeUnits.tail == .cpuAndGPU
    }

    /// On a Metal-free routing the masked decoder feeds `KokoroGeneratorFold_<bucket>`, an all-ANE
    /// generator, instead of the base chain, when a fold directory is given: `<v3 root>/fold`, which
    /// `KokoroAneV3Assets.ensure` fills from the pinned manifest for this route, or the
    /// `FLUIDAUDIO_KOKORO_FOLD_DIR` override. The GPU route keeps the SourceGenerator. Whether the
    /// packages are there and load is `init`'s business: the base chain covers what they do not.
    static func usesFoldedGenerator(_ computeUnits: KokoroAneComputeUnits, foldDirectory: URL?) -> Bool {
        foldDirectory != nil && !usesFastVocoder(computeUnits)
    }

    /// The Metal-free route has fold packages for its decoder buckets, no package has been refused by
    /// the placement gate and no predict has failed yet.
    var isFoldedGeneratorActive: Bool {
        foldDirectory != nil && !foldedState.withLock { $0.disabled }
    }

    /// Buckets the folded generator serves right now, loaded or not; empty on the GPU route, when the
    /// packages were absent, and once a package was refused or a predict has failed.
    var foldedBuckets: [Int] {
        isFoldedGeneratorActive ? decoderBuckets : []
    }

    /// Test hook: the next folded predict throws, as a Neural Engine that refuses the package would,
    /// so the fallback to the base chain can be exercised on real models.
    func failNextFoldedPredict() {
        foldedState.withLock { $0.failNextPredict = true }
    }

    /// Turns the folded generator off for the rest of this pipeline's life, logging once. The request
    /// that saw the failure, and every later one, runs the base Noise/Vocoder/Tail chain.
    private func disableFoldedGenerator(after error: Error, bucket: Int) {
        let first = foldedState.withLock { state in
            defer { state.disabled = true }
            return !state.disabled
        }
        guard first else { return }
        logger.warning(
            "ANE-v3 folded generator disabled: \(KokoroAneV3FoldedGenerator.bundlePrefix)\(bucket) failed "
                + "(\(error)); this and later requests run the base Noise/Vocoder/Tail chain")
    }

    // MARK: - Decoder buckets, loaded on first use

    /// Buckets a pass can take right now, ascending: the candidates on disk less those whose load
    /// failed; empty when the route has none, and on the Metal-free route once the folded generator
    /// is off.
    var decoderBuckets: [Int] {
        guard foldDirectory == nil || isFoldedGeneratorActive else { return [] }
        return bucketCandidates.filter { !buckets.hasFailed($0) }
    }

    /// Buckets whose decoder (and fold package) are loaded, ascending.
    var loadedBuckets: [Int] { buckets.loadedKeys.sorted() }

    /// The largest bucket a pass can take (``decoderBuckets``), in acoustic frames; `nil` when every
    /// pass runs the base chain. The text API packs sentences up to it.
    var largestDecoderBucket: Int? { decoderBuckets.last }

    /// The smallest of `buckets` (ascending) that holds `frames`, skipping `excluded`; `nil` sends the
    /// pass through the base chain.
    static func bucket(fitting frames: Int, in buckets: [Int], excluding excluded: Set<Int> = []) -> Int? {
        buckets.first { $0 >= frames && !excluded.contains($0) }
    }

    /// The models of the smallest bucket that holds `frames`, loading them on first use: the masked
    /// decoder and, on the Metal-free route, the fold package through its placement gate. A bucket
    /// whose load throws is skipped for good and the next fitting one tried (logged once); a package
    /// the gate refuses turns the folded generator off (``disableFoldedGenerator(after:bucket:)``).
    /// `nil` when no bucket holds the frames or none is usable: the pass runs the base chain. Runs
    /// outside the decode stage, so a loading bucket holds up no other pass; concurrent passes for the
    /// same bucket share one load (``KokoroAneLazyTable``).
    func loadedBucket(forFrames frames: Int) async throws -> LoadedBucket? {
        var excluded: Set<Int> = []
        while let bucket = Self.bucket(fitting: frames, in: decoderBuckets, excluding: excluded) {
            do {
                return try await buckets.value(for: bucket) { try await self.loadBucket(bucket) }
            } catch let error as CancellationError {
                throw error
            } catch let refusal as KokoroAneV3FoldedGenerator.PlacementRefusal {
                disableFoldedGenerator(after: refusal, bucket: bucket)
                return nil
            } catch {
                if excluded.insert(bucket).inserted, !Task.isCancelled {
                    logger.warning(
                        "ANE-v3 bucket \(bucket) is unavailable (\(error)); passes up to \(bucket) frames take the next "
                            + "bucket or the base chain")
                }
            }
        }
        return nil
    }

    /// Loads one bucket's decoder and, on the Metal-free route, its fold package, which must pass the
    /// placement gate (``KokoroAneV3FoldedGenerator/gate(_:directory:)``). ~35 ms from the compiled
    /// cache, seconds on a machine's first launch (the Neural Engine compiles each bundle once).
    private func loadBucket(_ bucket: Int) async throws -> LoadedBucket {
        let start = Self.milliseconds()
        let decoder = try Self.openModel(
            in: decoderDirectory, name: "KokoroDecoderPre_\(bucket)", units: .cpuAndNeuralEngine)
        var folded: KokoroAneV3FoldedGenerator?
        if let foldDirectory {
            let generator = try KokoroAneV3FoldedGenerator(directory: foldDirectory, buckets: [bucket])
            try await KokoroAneV3FoldedGenerator.gate(generator, directory: foldDirectory)
            folded = generator
        }
        logger.info(
            "Loaded the ANE-v3 \(bucket)-frame bucket (decoder\(folded == nil ? "" : " and fold package")) in "
                + "\(Int(Self.milliseconds() - start)) ms")
        return LoadedBucket(frames: bucket, decoder: decoder, folded: folded)
    }

    // MARK: - Deferred base Albert

    /// Largest static Albert bucket, in tokens including BOS/EOS (64 with the pinned assets, 128
    /// when a `KokoroAlbert_128` bundle sits beside them in `fast/`).
    var maxStaticTokens: Int { albertBuckets.last ?? 0 }

    /// The smallest of `buckets` (ascending) that holds `tokenCount` tokens including BOS/EOS;
    /// `nil` sends the request through the flexible base Albert.
    static func albertBucket(fitting tokenCount: Int, in buckets: [Int]) -> Int? {
        buckets.first { $0 >= tokenCount }
    }

    /// True once ``installBaseAlbert(_:)`` has run.
    var isBaseAlbertLoaded: Bool { onDemand.withLock { $0.baseAlbert != nil } }

    /// True when an input of `tokenCount` tokens (BOS/EOS included) needs the
    /// flexible base Albert and it is not installed yet.
    func needsBaseAlbert(tokenCount: Int) -> Bool {
        tokenCount > maxStaticTokens && !isBaseAlbertLoaded
    }

    /// Open the flexible base Albert (`<baseDirectory>/KokoroAlbert`) on the
    /// routing's Albert units. Blocks for the load (~410 ms on an M5 Pro, seconds
    /// when the source package has to be compiled), so the store runs it off the actor.
    static func openBaseAlbert(baseDirectory: URL, computeUnits: KokoroAneComputeUnits) throws -> MLModel {
        try openModel(in: baseDirectory, name: "KokoroAlbert", units: computeUnits.albert, lowPrecision: true)
    }

    /// Make `model` serve inputs above ``maxStaticTokens`` from the next Albert call on.
    func installBaseAlbert(_ model: MLModel) {
        onDemand.withLock { $0.baseAlbert = model }
    }

    // MARK: - Synthesis

    /// Both stages in turn, for callers that run passes one at a time (tests, diagnostics). The store
    /// schedules ``encode(inputIds:style:speed:pauses:)`` and ``decode(_:)`` separately, so one chunk's
    /// decode overlaps the next chunk's encode.
    func synthesize(
        inputIds: [Int32], style: [Float], speed: Float = 1, pauses: [KokoroAnePauses.Span] = []
    ) async throws -> Result {
        try await decode(try await encode(inputIds: inputIds, style: style, speed: speed, pauses: pauses))
    }

    /// Stage 1: Albert on a static bucket (the base Albert above them), PostAlbert, the predicted
    /// durations with `pauses` applied, the native alignment and Prosody. `style` is the voice row,
    /// timbre (128) then style (128). One encode runs at a time; a second caller suspends until it is
    /// done. Throws ``KokoroAneError/acousticFramesExceedCap(have:cap:)`` when the durations overrun
    /// the frame cap, before anything is decoded.
    func encode(
        inputIds: [Int32], style: [Float], speed: Float = 1, pauses: [KokoroAnePauses.Span] = []
    ) async throws -> Encoded {
        try await encodeStage.run { try self.encodeNow(inputIds: inputIds, style: style, speed: speed, pauses: pauses) }
    }

    /// Stage 2: when the frames fit a decoder bucket, the masked decoder with the native source and
    /// the SourceGenerator (GPU route) or the folded ANE generator (Metal-free route), else the base
    /// Noise/Vocoder/Tail chain. One decode runs at a time, independently of the encode stage. The
    /// bucket's models are loaded first when this is the first pass in it (``loadedBucket(forFrames:)``),
    /// before the stage is taken; that wait is charged to the pass as `BucketLoad`.
    func decode(_ encoded: Encoded) async throws -> Result {
        let (bucket, loadMilliseconds) = try await bucketForDecode(frames: encoded.acousticFrames)
        return try await decodeStage.run {
            try self.decodeNow(encoded, bucket: bucket, bucketLoadMilliseconds: loadMilliseconds)
        }
    }

    /// ``loadedBucket(forFrames:)`` with the wall time of the load, 0 when the bucket was loaded already.
    private func bucketForDecode(frames: Int) async throws -> (bucket: LoadedBucket?, loadMilliseconds: Double) {
        let wasLoaded = Self.bucket(fitting: frames, in: decoderBuckets).map(buckets.isLoaded) ?? true
        let start = Self.milliseconds()
        let bucket = try await loadedBucket(forFrames: frames)
        return (bucket, wasLoaded ? 0 : Self.milliseconds() - start)
    }

    private static func milliseconds() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }

    /// One Core ML prediction, its inputs converted to the model's declared
    /// element types and its temporaries released before the next stage.
    /// Adds the stage's wall time to `timings`. `model` overrides the stage's
    /// loaded model (the per-pass Vocoder).
    private func predict(
        _ stage: String, _ input: [String: MLMultiArray], model override: MLModel? = nil,
        timings: inout [String: Double]
    ) throws -> MLFeatureProvider {
        let model: MLModel
        if let override {
            model = override
        } else if stage == "Albert" {
            guard let baseAlbert = onDemand.withLock({ $0.baseAlbert }) else {
                throw KokoroAneV3Error.missingModel(stage)
            }
            model = baseAlbert
        } else {
            guard let loaded = models[stage] else { throw KokoroAneV3Error.missingModel(stage) }
            model = loaded
        }
        let start = Self.milliseconds()
        var prepared = input
        for (name, value) in input {
            let expected = model.modelDescription.inputDescriptionsByName[name]?.multiArrayConstraint?.dataType
            if expected == .float32 && value.dataType != .float32 { prepared[name] = try Self.single(value) }
            if expected == .float16 && value.dataType != .float16 { prepared[name] = try Self.half(value) }
        }
        KokoroAneArrays.assertOverreadSafe(prepared, stage: stage)
        try Task.checkCancellation()
        let output = try autoreleasepool {
            try model.prediction(
                from: MLDictionaryFeatureProvider(dictionary: prepared.mapValues { MLFeatureValue(multiArray: $0) }))
        }
        timings[stage, default: 0] += Self.milliseconds() - start
        return output
    }

    /// The encode stage on the calling thread. `durations` replaces PostAlbert's predicted durations
    /// (the prewarm passes, which read nothing back); with `nil` they are rounded, floored at one
    /// frame and given `pauses`.
    private func encodeNow(
        inputIds: [Int32], style voice: [Float], speed: Float, pauses: [KokoroAnePauses.Span],
        durations override: [Int32]? = nil
    ) throws -> Encoded {
        guard (2...512).contains(inputIds.count), inputIds.allSatisfy({ (0..<178).contains($0) }),
            voice.count == 256, voice.allSatisfy(\.isFinite), speed.isFinite, speed > 0,
            (Float(0x1p-24)...65504).contains(speed)
        else {
            throw KokoroAneV3Error.invalidInput(
                "Expected 2...512 valid tokens, finite 256-value style and positive speed")
        }
        return try autoreleasepool {
            var timings: [String: Double] = [:]
            let style = try Arrays.float16Array(shape: [1, 128], from: Array(voice.suffix(128)))
            let rate = try Arrays.float16Array(shape: [1], from: [speed])
            let post = try albert(inputIds: inputIds, style: style, speed: rate, timings: &timings)
            var durations: [Int32]
            var silentFrames: [Range<Int>] = []
            if let override {
                durations = override
            } else {
                let values = try Arrays.readFloats(Self.array(post, "duration"))
                guard values.allSatisfy({ $0.isFinite && $0 >= 0 && $0 <= 2000 }) else {
                    throw KokoroAneV3Error.invalidInput("Invalid predicted durations")
                }
                durations = values.map { max(1, Int32($0.rounded())) }
                silentFrames = KokoroAnePauses.apply(pauses, to: &durations)
            }
            let frames = durations.reduce(0) { $0 + Int($1) }
            guard frames <= KokoroAneConstants.maxAcousticFrames else {
                throw KokoroAneError.acousticFramesExceedCap(have: frames, cap: KokoroAneConstants.maxAcousticFrames)
            }
            guard frames >= 2 else { throw KokoroAneV3Error.invalidInput("Expected at least 2 acoustic frames") }
            let alignmentStart = Self.milliseconds()
            let (en, asr) = try KokoroAneV3Alignment.expand(
                d: Self.half(Self.array(post, "d")), tEn: Self.half(Self.array(post, "t_en")), durations: durations)
            timings["Alignment", default: 0] += Self.milliseconds() - alignmentStart
            let prosody = try predict("Prosody", ["en": en, "style_s": style], timings: &timings)
            let f0 = try Self.array(prosody, "F0")
            let noise = try Self.array(prosody, "N")
            var f0Values = Arrays.readFloats(f0)
            var noiseValues = Arrays.readFloats(noise)
            if !silentFrames.isEmpty {
                try KokoroAnePauses.silence(f0: &f0Values, n: &noiseValues, frames: silentFrames, durations: durations)
            }
            return Encoded(
                inputIds: inputIds, voice: voice, durations: durations, silentFrames: silentFrames,
                acousticFrames: frames, asr: Arrays.float16Bits(asr), asrChannels: asr.shape[1].intValue,
                f0: f0Values, f0Shape: f0.shape.map(\.intValue), noise: noiseValues,
                noiseShape: noise.shape.map(\.intValue), stageMilliseconds: timings)
        }
    }

    /// The decode stage on the calling thread, with the output checks a request gets. `bucket` is the
    /// loaded bucket for the pass's frames, `nil` for the base chain.
    private func decodeNow(
        _ encoded: Encoded, bucket: LoadedBucket?, bucketLoadMilliseconds: Double = 0
    ) throws -> Result {
        try autoreleasepool {
            var timings = encoded.stageMilliseconds
            if bucketLoadMilliseconds > 0 { timings["BucketLoad", default: 0] += bucketLoadMilliseconds }
            let decoded = try decodeAudio(encoded, bucket: bucket, timings: &timings)
            let frames = encoded.acousticFrames
            guard decoded.audio.count == frames * 600, decoded.audio.allSatisfy(\.isFinite) else {
                throw KokoroAneV3Error.invalidInput("Invalid audio output")
            }
            return Result(
                samples: decoded.audio, acousticFrames: frames, durationFrames: encoded.durations,
                stageMilliseconds: timings, usedFastVocoder: decoded.usedFastVocoder,
                vocoderPrecision: decoded.vocoderPrecision)
        }
    }

    /// Albert on the first static bucket that fits (the base Albert above them)
    /// and PostAlbert on the unpadded tokens. Returns PostAlbert's output.
    private func albert(
        inputIds: [Int32], style: MLMultiArray, speed: MLMultiArray, timings: inout [String: Double]
    ) throws -> MLFeatureProvider {
        let count = inputIds.count
        let ids = try Arrays.int32Array(shape: [1, count], from: inputIds)
        let mask = try Arrays.attentionMask(length: count)
        let bert: MLMultiArray
        if let bucket = Self.albertBucket(fitting: count, in: albertBuckets) {
            let paddedIds = try Arrays.int32Array(
                shape: [1, bucket], from: inputIds + [Int32](repeating: 0, count: bucket - count))
            let paddedMask = try Arrays.int32Array(shape: [1, bucket], from: (0..<bucket).map { $0 < count ? 1 : 0 })
            let output = try predict(
                "Albert_\(bucket)", ["input_ids": paddedIds, "attention_mask": paddedMask], timings: &timings)
            // Crop padding before any bidirectional LSTM: padding must never change its recurrence.
            let array = try Self.array(output, "bert_dur")
            bert = try Arrays.float16Array(
                shape: [1, count, 768], from: Array(Arrays.readFloats(array).prefix(count * 768)))
        } else {
            let output = try predict("Albert", ["input_ids": ids, "attention_mask": mask], timings: &timings)
            bert = try Self.half(Self.array(output, "bert_dur"))
        }
        return try predict(
            "PostAlbert",
            ["bert_dur": bert, "input_ids": ids, "attention_mask": mask, "style_s": style, "speed": speed],
            timings: &timings)
    }

    /// With `loaded`, the bucket that holds the frames, the masked decoder with the
    /// SourceGenerator (GPU route) or the folded ANE generator (Metal-free route),
    /// else the base Noise/Vocoder/Tail chain. Returns the samples, unchecked,
    /// whether a decoder bucket served them, and the precision the base Vocoder
    /// ran with (`nil` when it did not run). The native source, which needs only
    /// the F0 curve, is built on a second thread while the Neural Engine runs the
    /// decoder.
    private func decodeAudio(
        _ encoded: Encoded, bucket loaded: LoadedBucket?, timings: inout [String: Double]
    ) throws -> (audio: [Float], usedFastVocoder: Bool, vocoderPrecision: KokoroAneVocoderPrecision?) {
        let frames = encoded.acousticFrames
        let voice = encoded.voice
        let timbre = try Arrays.float16Array(shape: [1, 128], from: Array(voice.prefix(128)))
        let asr = try Arrays.float16Array(shape: [1, encoded.asrChannels, frames], bits: encoded.asr)
        let f0 = try Arrays.float32Array(shape: encoded.f0Shape, from: encoded.f0)
        let noise = try Arrays.float32Array(shape: encoded.noiseShape, from: encoded.noise)
        let f16 = try Self.half(f0)
        let n16 = try Self.half(noise)
        var xPre: MLMultiArray?
        var generatedAudio: MLMultiArray?
        var foldedAudio: [Float]?
        // On the Metal-free route the masked decoder only feeds the folded generator, so once that is
        // disabled the request goes straight to the base chain. The GPU route has no folded generator.
        let bucket = loaded?.frames
        var usedBucket = false
        if let bucket, let loaded, bucket >= frames, loaded.folded == nil || isFoldedGeneratorActive, let source {
            // The source spectrum depends on F0 alone, so it is built while the decoder predicts;
            // `NativeSource` counts its own time, which the decoder's wall time overlaps.
            let sourceBox = OSAllocatedUnfairLock<Swift.Result<(har: [Float], milliseconds: Double), Error>?>(
                initialState: nil)
            let sourceGroup = DispatchGroup()
            let f0Values = encoded.f0
            DispatchQueue.global(qos: .userInitiated).async(group: sourceGroup) {
                let start = Self.milliseconds()
                let built = Swift.Result {
                    (har: try source.build(f0: f0Values), milliseconds: Self.milliseconds() - start)
                }
                sourceBox.withLock { $0 = built }
            }
            // A throw below must not return while the source is still being built.
            defer { sourceGroup.wait() }
            let valid = (0..<bucket).map { Float($0 < frames ? 1 : 0) }
            let decoded = try predict(
                "Decoder_\(bucket)",
                [
                    "asr": Self.resizeTime(asr, to: bucket), "F0_curve": Self.resizeTime(f16, to: bucket * 2),
                    "N_pred": Self.resizeTime(n16, to: bucket * 2), "style_timbre": timbre,
                    "mask": Arrays.float16Array(shape: [1, 1, bucket], from: valid),
                ], model: loaded.decoder, timings: &timings)
            sourceGroup.wait()
            guard let built = sourceBox.withLock({ $0 }) else {
                throw KokoroAneV3Error.missingOutput("NativeSource")
            }
            let (har, sourceMilliseconds) = try built.get()
            timings["NativeSource", default: 0] += sourceMilliseconds
            let features = try Self.resizeTime(Self.array(decoded, "features"), to: frames * 2)
            if let foldedGenerator = loaded.folded, let geometry = foldedGenerator.geometry(for: bucket) {
                // Metal-free route: the folded all-ANE generator, then the host tail. A package the
                // Neural Engine rejects (a thrown predict, or logits that are not finite) disables the
                // folded generator and hands this request to the base chain below.
                do {
                    let inputsStart = Self.milliseconds()
                    let inputs = try KokoroAneV3FoldedGenerator.inputs(
                        features: features, har: har, styleTimbre: Array(voice.prefix(128)), acousticFrames: frames,
                        geometry: geometry)
                    timings["FoldedInputs", default: 0] += Self.milliseconds() - inputsStart
                    let predictStart = Self.milliseconds()
                    if foldedState.withLock({ state in
                        defer { state.failNextPredict = false }
                        return state.failNextPredict
                    }) {
                        throw KokoroAneV3Error.missingOutput("failNextFoldedPredict")
                    }
                    let logits = try foldedGenerator.predict(bucket: bucket, inputs: inputs)
                    timings["FoldedGenerator", default: 0] += Self.milliseconds() - predictStart
                    let tailStart = Self.milliseconds()
                    let audio = KokoroAneV3FoldedGenerator.audio(
                        logits: logits, acousticFrames: frames, geometry: geometry)
                    timings["FoldedTail", default: 0] += Self.milliseconds() - tailStart
                    guard audio.count == frames * 600, audio.allSatisfy(\.isFinite) else {
                        throw KokoroAneV3Error.invalidInput("Folded generator audio is not finite")
                    }
                    foldedAudio = audio
                    usedBucket = true
                } catch let error as CancellationError {
                    throw error
                } catch {
                    disableFoldedGenerator(after: error, bucket: bucket)
                }
            } else {
                try runSourceGenerator(
                    features: features, har: har, voice: voice, timbre: timbre, frames: frames, timings: &timings,
                    xPre: &xPre, generatedAudio: &generatedAudio)
                usedBucket = true
            }
        }
        var vocoderPrecision: KokoroAneVocoderPrecision?
        if !usedBucket {
            let timbre32 = try Arrays.float32Array(shape: [1, 128], from: Array(voice.prefix(128)))
            let source = try predict(
                "Noise", ["F0_curve": Self.single(f0), "style_timbre": timbre32], timings: &timings)
            // The bundle follows the pass's frame count under `.automatic` on the CPU path (#1135).
            let precision = self.vocoderPrecision.resolved(vocoderUnits: vocoderUnits, acousticFrames: frames)
            let vocoder = try vocoderModel(precision, acousticFrames: frames, timings: &timings)
            let generated = try predict(
                "Vocoder",
                [
                    "asr": asr, "F0_curve": f16, "N_pred": n16, "style_timbre": timbre,
                    "x_source_0": Self.half(Self.array(source, "x_source_0")),
                    "x_source_1": Self.half(Self.array(source, "x_source_1")),
                ], model: vocoder, timings: &timings)
            xPre = try Self.array(generated, "x_pre")
            vocoderPrecision = precision
        }
        let audio: [Float]
        if let foldedAudio {
            // Normalised inverse STFT (`KokoroAneV3FoldedGenerator.tail`): already at the base chain's level.
            audio = foldedAudio
        } else if let generatedAudio {
            // The generator's own iSTFT lacks the COLA correction `KokoroTail_v2` applies, so its
            // output was 1.5x the base chain and the PyTorch reference, +3.5 dB (#1182).
            audio = Arrays.readFloats(generatedAudio).map { $0 * Self.generatorColaGain }
        } else if let xPre {
            let tail = try predict("Tail", ["x_pre": Self.single(xPre)], timings: &timings)
            audio = try Arrays.readFloats(Self.array(tail, "audio"))
        } else {
            throw KokoroAneV3Error.missingOutput("audio/x_pre")
        }
        return (audio, usedBucket, vocoderPrecision)
    }

    // MARK: - Vocoder precision per pass

    /// The on-demand fp32 Vocoder is loaded (a pass of ``KokoroAneVocoderPrecision/float32Frames`` frames
    /// or more ran the base chain under `.automatic` on the CPU path).
    var isVocoderFloat32Loaded: Bool { onDemand.withLock { $0.vocoderFloat32 != nil } }

    /// The base Vocoder a pass runs with `precision`: the preloaded bundle, or, for `.float32` under
    /// `.automatic`, the fp32 `KokoroVocoder_v2` next to it, loaded from `baseDirectory` by the first such
    /// pass (the published compiled bundle, fetched with the chain by `KokoroAneV3Assets.ensure`) and
    /// kept. Decodes run one at a time, so the load, charged to the pass as `VocoderLoad`, is never repeated.
    private func vocoderModel(
        _ precision: KokoroAneVocoderPrecision, acousticFrames: Int, timings: inout [String: Double]
    ) throws -> MLModel {
        guard precision == .float32, vocoderPrecision.loadsFloat32OnDemand(vocoderUnits: vocoderUnits) else {
            guard let model = models["Vocoder"] else { throw KokoroAneV3Error.missingModel("Vocoder") }
            return model
        }
        if let loaded = onDemand.withLock({ $0.vocoderFloat32 }) { return loaded }
        let start = Self.milliseconds()
        let name = Self.baseModelName(.vocoder, vocoderPrecision: .float32)
        let model = try Self.openModel(in: baseDirectory, name: name, units: vocoderUnits, lowPrecision: true)
        let elapsed = Self.milliseconds() - start
        timings["VocoderLoad", default: 0] += elapsed
        logger.info(
            "Loaded \(name) (fp32) in \(Int(elapsed)) ms for a \(acousticFrames)-frame pass: from "
                + "\(KokoroAneVocoderPrecision.float32Frames) acoustic frames the fp16 Vocoder corrupts the opening "
                + "on the Core ML CPU path (#1135)")
        onDemand.withLock { $0.vocoderFloat32 = model }
        return model
    }

    /// GPU route: the fused SourceGenerator (generator + iSTFT) on the decoder features and the
    /// native source spectrum. Older exports return `x_pre` for the Tail stage instead of audio.
    private func runSourceGenerator(
        features: MLMultiArray, har: [Float], voice: [Float], timbre: MLMultiArray, frames: Int,
        timings: inout [String: Double], xPre: inout MLMultiArray?, generatedAudio: inout MLMultiArray?
    ) throws {
        let spectrum = try Arrays.float32Array(shape: [1, 22, frames * 120 + 1], from: har)
        var feed = ["features": features, "har": spectrum, "style_timbre": timbre]
        if models["SourceGenerator"]?.modelDescription.inputDescriptionsByName["ref_s"] != nil {
            feed = [
                "x_pre": features, "har": spectrum,
                "ref_s": try Arrays.float32Array(shape: [1, 256], from: voice),
                "mask": try Arrays.float32Array(
                    shape: [1, 1, frames * 2], from: [Float](repeating: 1, count: frames * 2)),
                "mask_x10": try Arrays.float32Array(
                    shape: [1, 1, frames * 20], from: [Float](repeating: 1, count: frames * 20)),
                "mask_x60": try Arrays.float32Array(
                    shape: [1, 1, frames * 120 + 1], from: [Float](repeating: 1, count: frames * 120 + 1)),
            ]
        }
        if models["SourceGenerator"]?.modelDescription.inputDescriptionsByName["weights_x10"] != nil {
            let rowWeights =
                models["SourceGenerator"]?.modelDescription.inputDescriptionsByName["weights_x10"]?
                .multiArrayConstraint?.shape[1].intValue == 1
            feed["weights_x10"] = try Arrays.float16Array(
                shape: rowWeights ? [1, 1, frames * 20] : [1, frames * 20, 1],
                from: [Float](repeating: 1 / 1024, count: frames * 20))
            feed["weights_x60"] = try Arrays.float16Array(
                shape: rowWeights ? [1, 1, frames * 120 + 1] : [1, frames * 120 + 1, 1],
                from: [Float](repeating: 1 / 1024, count: frames * 120 + 1))
        }
        let generated = try predict("SourceGenerator", feed, timings: &timings)
        if let waveform = generated.featureValue(for: "audio")?.multiArrayValue
            ?? generated.featureValue(for: "waveform")?.multiArrayValue
        {
            generatedAudio = waveform
        } else {
            xPre = try Self.array(generated, "x_pre")
        }
    }

    /// `KokoroTail_v2`'s COLA correction: a Hann window's squared overlap sums to 1.5 at
    /// n_fft 20 and hop 5.
    static let generatorColaGain: Float = 2 / 3

    // MARK: - Prewarm

    /// Frame counts the base chain is warmed at when no decoder bucket sets them:
    /// the published decoder bucket sizes, 3 and 5 seconds of audio.
    static let baseChainPrewarmFrames = [120, 200]

    /// The passes ``prewarm(style:)`` runs: every static Albert bucket at its full
    /// token count and every decoder bucket on disk (the GPU route's SourceGenerator,
    /// or the folded generator on a Metal-free route; ``baseChainPrewarmFrames`` on
    /// the base chain), paired by rank, the shorter list repeating its last entry,
    /// so each Core ML stage runs once at every shape the text API produces: with
    /// Albert 32/64 and decoders 120/160/200 the passes are (32, 120), (64, 160)
    /// and (64, 200). PostAlbert fails on its second and later calls at exactly 48
    /// tokens unless it runs `.cpuOnly` (#1155, #1200), so a 48-token bucket is
    /// warmed through PostAlbert at 47 on any other routing. The base Albert and
    /// the legacy `KokoroAlignment` graph are never part of a pass.
    static func prewarmShapes(
        albertBuckets: [Int], decoderBuckets: [Int], postAlbert: MLComputeUnits
    ) -> [(tokens: Int, frames: Int)] {
        let frames = decoderBuckets.isEmpty ? baseChainPrewarmFrames : decoderBuckets
        guard !frames.isEmpty, !albertBuckets.isEmpty else { return [] }
        return (0..<max(albertBuckets.count, frames.count)).map { index in
            let bucket = albertBuckets[min(index, albertBuckets.count - 1)]
            let tokens = bucket == 48 && postAlbert != .cpuOnly ? 47 : bucket
            return (tokens, frames[min(index, frames.count - 1)])
        }
    }

    /// `tokens` durations summing to `frames`, as even as possible, the first
    /// tokens taking the remainder.
    static func evenDurations(tokens: Int, frames: Int) -> [Int32] {
        guard tokens > 0 else { return [] }
        let base = frames / tokens
        let extra = frames % tokens
        return (0..<tokens).map { Int32(base + ($0 < extra ? 1 : 0)) }
    }

    /// One discarded pass per static Albert bucket (``prewarmShapes``) with
    /// `style` (timbre then style, 256 values), so the first request does not
    /// pay each stage's first-call cost: ANE program load and shape
    /// specialization, Metal shader compilation for the fast generator. Uses
    /// BOS tokens and even durations, so no prediction is read; every input is
    /// built by `KokoroAneArrays.makeArray`, as a request's are. On the folded
    /// route the passes run the masked decoder and the folded generator, and a
    /// failing package disables it exactly as a request would. Each pass takes
    /// the two stages in turn, like a request, so every decoder bucket on disk is
    /// loaded (`BucketLoad`, about 5 s per bucket on a machine's first launch,
    /// ~35 ms after) and warmed. Returns the wall time per stage, summed over the
    /// passes.
    func prewarm(style voice: [Float]) async throws -> [String: Double] {
        guard voice.count == 256, voice.allSatisfy(\.isFinite) else {
            throw KokoroAneV3Error.invalidInput("Expected a finite 256-value style")
        }
        var timings: [String: Double] = [:]
        for shape in Self.prewarmShapes(
            albertBuckets: albertBuckets, decoderBuckets: decoderBuckets, postAlbert: postAlbertUnits)
        {
            let ids = [Int32](repeating: KokoroAneConstants.bosTokenId, count: shape.tokens)
            let durations = Self.evenDurations(tokens: shape.tokens, frames: shape.frames)
            let encoded = try await encodeStage.run {
                try self.encodeNow(inputIds: ids, style: voice, speed: 1, pauses: [], durations: durations)
            }
            let (bucket, loadMilliseconds) = try await bucketForDecode(frames: shape.frames)
            let passTimings = try await decodeStage.run {
                try autoreleasepool {
                    var timings = encoded.stageMilliseconds
                    if loadMilliseconds > 0 { timings["BucketLoad", default: 0] += loadMilliseconds }
                    _ = try self.decodeAudio(encoded, bucket: bucket, timings: &timings)
                    return timings
                }
            }
            for (stage, milliseconds) in passTimings { timings[stage, default: 0] += milliseconds }
        }
        return timings
    }

    // MARK: - Arrays

    private static func array(_ output: MLFeatureProvider, _ name: String) throws -> MLMultiArray {
        guard let value = output.featureValue(for: name)?.multiArrayValue else {
            throw KokoroAneV3Error.missingOutput(name)
        }
        return value
    }
    private static func half(_ a: MLMultiArray) throws -> MLMultiArray {
        try Arrays.float16Array(shape: a.shape.map(\.intValue), from: a)
    }
    private static func single(_ a: MLMultiArray) throws -> MLMultiArray {
        try Arrays.float32Array(shape: a.shape.map(\.intValue), from: a)
    }
    static func resizeTime(_ a: MLMultiArray, to target: Int) throws -> MLMultiArray {
        let shape = a.shape.map(\.intValue)
        let strides = a.strides.map(\.intValue)
        guard (2...3).contains(shape.count), shape[0] == 1, a.dataType == .float16, target > 0 else {
            throw KokoroAneV3Error.invalidInput("Invalid resize shape")
        }
        var newShape = shape
        newShape[newShape.count - 1] = target
        let result = try KokoroAneArrays.makeArray(shape: newShape, dataType: .float16)
        let rows = shape.count == 3 ? shape[1] : 1
        let source = a.dataPointer.assumingMemoryBound(to: UInt16.self)
        let dest = result.dataPointer.assumingMemoryBound(to: UInt16.self)
        let rowStride = shape.count == 3 ? strides[1] : 0
        for row in 0..<rows {
            for t in 0..<min(shape[shape.count - 1], target) {
                dest[row * target + t] = source[row * rowStride + t * strides[strides.count - 1]]
            }
        }
        return result
    }
}
#endif
