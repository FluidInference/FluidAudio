#if TTS
import Accelerate
@preconcurrency import CoreML
import Foundation

/// Kokoro's iSTFTNet generator folded into rows so that every op runs on the Neural Engine.
///
/// The fast vocoder's `KokoroSourceGenerator` is a dynamic-shape fp32 graph that only pays off on
/// the GPU, so a Metal-free routing (the OS 27 default, #1103) ran the base Noise/Vocoder/Tail chain
/// at every length. `KokoroGeneratorFold_<bucket>` is the same generator (the stage after
/// `KokoroDecoderPre_<bucket>`) with its time axis cut into rows of at most 240 x_pre frames, so no
/// tensor axis exceeds the ANE's 16,384 limit. Rows ride the batch axis; each carries a halo of
/// real neighbour frames on both sides so its core frames are exact, and two masks give the AdaIN
/// layers the exact whole-utterance statistics (stats mask) and the unfolded run's zero padding
/// (zero mask). The graph stops at the `conv_post` logits: this host folds the inputs, unfolds the
/// logits and runs the exp / sin / inverse-STFT tail. The stride-6 noise conv reads a host-made
/// space-to-depth copy of the harmonic spectrum (`har_s2d`), because Core ML split the in-graph
/// shuffle between the CPU and the ANE and the hand-off garbled it (3-8 dB; 45 dB with this layout).
///
/// Export and parity checks: model-lab `models/kokoro-ane-fold`.
///
/// Beta: tested only on an M5 Pro running macOS 27.0. Other Neural Engine generations go
/// through the placement gate and fall back to the base chain.
struct KokoroAneV3FoldedGenerator: Sendable {
    /// `ups[0]` rate: one x_pre frame becomes 10 stage-1 samples.
    static let stage1Rate = 10
    /// `ups[0] * ups[1]`: one x_pre frame becomes 60 stage-2 frames.
    static let stage2Rate = 60
    /// Stage-2 width is `60 * W0 + 5`: one reflect-padded frame plus four zeros so the width is a
    /// multiple of 5 for the dilation-5 reshape.
    static let stage2Extra = 5
    static let harChannels = 22
    static let xPreChannels = 512
    static let styleDimension = 128
    /// `noise_convs[0]` is a stride-6, padding-3 conv; the host feeds it space-to-depth.
    static let noiseStride = 6
    static let noisePadding = 3
    static let fftSize = 20
    static let hopSize = 5
    /// Samples per x_pre frame: 60 stage-2 frames at hop 5.
    static let samplesPerXPreFrame = stage2Rate * hopSize
    /// Longest tensor axis the Neural Engine accepts.
    static let aneAxisLimit = 16_384

    static let bundlePrefix = "KokoroGeneratorFold_"
    /// `FLUIDAUDIO_KOKORO_FOLDED_GENERATOR=0` (or `false` / `off`) keeps the folded generator off
    /// process-wide, in addition to the `foldedGenerator:` flag on `KokoroAneModelStore`.
    static let enabledEnvironmentKey = "FLUIDAUDIO_KOKORO_FOLDED_GENERATOR"
    /// Debugging escape hatch: the directory the packages are loaded from instead of `<v3 root>/fold`,
    /// where `KokoroAneV3Assets.ensure` puts the pinned ones (which it still fetches and verifies). The
    /// packages there are loaded without a hash check, source or compiled.
    static let directoryEnvironmentKey = "FLUIDAUDIO_KOKORO_FOLD_DIR"
    /// `FLUIDAUDIO_KOKORO_FOLD_PLACEMENT_LOG=1` logs each package's per-device op counts at load.
    static let placementLogEnvironmentKey = "FLUIDAUDIO_KOKORO_FOLD_PLACEMENT_LOG"
    /// Least fraction of a package's placed ops that `MLComputePlan` must put on the Neural Engine
    /// for the package to be used (``isNeuralEngineResident(_:)``). The packages use the engine's
    /// native `sin`; where it is missing (M1/M2/A14) Core ML moves ops to the CPU, whose fp16
    /// generator is 11-29 dB, or the package fails outright.
    static let minimumNeuralEngineFraction = 0.95

    private static let logger = AppLogger(category: "KokoroAneV3FoldedGenerator")

    /// Fold geometry of one package, in x_pre frames (two per acoustic frame).
    struct Geometry: Equatable, Sendable {
        /// Rows (the batch axis of every folded tensor).
        let rows: Int
        /// Core frames per row; row `r` owns global frames `[r * core, (r + 1) * core)`.
        let core: Int
        /// Real neighbour frames on each side of a row's core.
        let halo: Int

        /// x_pre width: core plus both halos.
        var width0: Int { core + 2 * halo }
        /// Stage-1 width (masks `sm1` / `zm1`).
        var width1: Int { width0 * stage1Rate }
        /// Stage-2 width (`har`, `sm2`, `zm2`, `logits`).
        var width2: Int { width0 * stage2Rate + stage2Extra }
        /// Columns of the space-to-depth `har_s2d` input.
        var depthColumns: Int { spaceToDepthTotal(width2) / noiseStride }
        /// x_pre frames the package holds.
        var capacity: Int { rows * core }

        /// First x_pre frame of row `r` (negative on row 0: the leading halo is zero).
        func rowStart(_ row: Int) -> Int { row * core - halo }

        /// Row that owns global x_pre frame `frame` (the last row also owns the frames past the end).
        func owner(ofFrame frame: Int) -> Int { min(max(frame, 0) / core, rows - 1) }

        /// Geometry of the package for a masked-decoder bucket (acoustic frames): the fewest rows of at
        /// most 240 x_pre frames, with a halo of 10. 120 → one row of 240; 160 → two rows of 160;
        /// 200 → two rows of 200. The model-lab export (`fold_generator.BUCKETS`) uses the same table.
        static func forBucket(_ bucket: Int) -> Geometry? {
            let capacity = bucket * 2
            guard capacity > 0 else { return nil }
            let rows = (capacity + 239) / 240
            guard capacity % rows == 0 else { return nil }
            let geometry = Geometry(rows: rows, core: capacity / rows, halo: 10)
            guard geometry.width2 <= aneAxisLimit else { return nil }
            return geometry
        }
    }

    /// Zero-padded width the space-to-depth of a `width`-wide signal spans: the padding in front,
    /// rounded up to a multiple of the stride, plus one stride so the conv's last tap has room.
    static func spaceToDepthTotal(_ width: Int) -> Int {
        (width + noisePadding + noiseStride - 1) / noiseStride * noiseStride + noiseStride
    }

    // MARK: - Folding (pure)

    /// Channel-major `(channels, length)` at `rate` samples per x_pre frame → `(rows, channels, 1, W)`
    /// with `W = width0 * rate + extra`; row `r` holds global indices from `rowStart(r) * rate`,
    /// zero outside `[0, length)`.
    static func fold(
        _ values: [Float], channels: Int, rate: Int, extra: Int, geometry: Geometry
    ) -> [Float] {
        let length = values.count / channels
        let width = geometry.width0 * rate + extra
        var folded = [Float](repeating: 0, count: geometry.rows * channels * width)
        folded.withUnsafeMutableBufferPointer { out in
            values.withUnsafeBufferPointer { source in
                guard let out = out.baseAddress, let source = source.baseAddress else { return }
                for row in 0..<geometry.rows {
                    let start = geometry.rowStart(row) * rate
                    let low = max(start, 0)
                    let high = min(start + width, length)
                    guard high > low else { continue }
                    for channel in 0..<channels {
                        (out + (row * channels + channel) * width + (low - start))
                            .update(from: source + channel * length + low, count: high - low)
                    }
                }
            }
        }
        return folded
    }

    /// Masks `(rows, 1, 1, W)` for one stage. Zero mask: the global index is in `[0, valid)`. Stats
    /// mask: zero mask and this row owns the index (the rule ``unfold`` uses), so each valid index
    /// is counted exactly once in the AdaIN statistics.
    static func masks(
        rate: Int, extra: Int, valid: Int, geometry: Geometry
    ) -> (stats: [Float], zero: [Float]) {
        let width = geometry.width0 * rate + extra
        var stats = [Float](repeating: 0, count: geometry.rows * width)
        var zero = stats
        for row in 0..<geometry.rows {
            let start = geometry.rowStart(row) * rate
            for j in 0..<width {
                let global = start + j
                guard global >= 0, global < valid else { continue }
                zero[row * width + j] = 1
                if min(global / (geometry.core * rate), geometry.rows - 1) == row { stats[row * width + j] = 1 }
            }
        }
        return (stats, zero)
    }

    /// Folded `(rows, channels, 1, width)` → `(rows, channels * 6, 1, Q)` for the stride-6 noise conv:
    /// channel `c * 6 + e` at column `q` holds the input zero-padded by 3 at index `q * 6 + e - 3`,
    /// so the six phases of each channel become six consecutive channels.
    static func spaceToDepth(_ folded: [Float], channels: Int, width: Int, rows: Int) -> [Float] {
        let columns = spaceToDepthTotal(width) / noiseStride
        var depth = [Float](repeating: 0, count: rows * channels * noiseStride * columns)
        depth.withUnsafeMutableBufferPointer { out in
            folded.withUnsafeBufferPointer { source in
                guard let out = out.baseAddress, let source = source.baseAddress else { return }
                for row in 0..<rows {
                    for channel in 0..<channels {
                        let input = source + (row * channels + channel) * width
                        for phase in 0..<noiseStride {
                            let output = out + ((row * channels + channel) * noiseStride + phase) * columns
                            for column in 0..<columns {
                                let index = column * noiseStride + phase - noisePadding
                                guard index >= 0, index < width else { continue }
                                output[column] = input[index]
                            }
                        }
                    }
                }
            }
        }
        return depth
    }

    /// Folded `(rows, channels, 1, W)` → channel-major `(channels, total)`, taking global index `g`
    /// from its owning row `min(g / (core * rate), rows - 1)` at local index
    /// `g - rowStart(row) * rate`.
    static func unfold(
        _ folded: [Float], channels: Int, rate: Int, extra: Int, geometry: Geometry, total: Int
    ) -> [Float] {
        let width = geometry.width0 * rate + extra
        var values = [Float](repeating: 0, count: channels * total)
        values.withUnsafeMutableBufferPointer { out in
            folded.withUnsafeBufferPointer { source in
                guard let out = out.baseAddress, let source = source.baseAddress else { return }
                for row in 0..<geometry.rows {
                    let first = row * geometry.core * rate
                    let last = row == geometry.rows - 1 ? total : min(total, (row + 1) * geometry.core * rate)
                    guard last > first else { continue }
                    let local = first - geometry.rowStart(row) * rate
                    let count = min(last - first, width - local)
                    for channel in 0..<channels {
                        (out + channel * total + first)
                            .update(from: source + (row * channels + channel) * width + local, count: count)
                    }
                }
            }
        }
        return values
    }

    // MARK: - Tail (pure)

    /// Inverse-STFT synthesis basis `(20, 22)`: for output sample `n` of a frame, the weights of the
    /// 11 real and 11 imaginary bins. One-sided scaling (2/N on the interior bins, 1/N at DC and
    /// Nyquist), the periodic Hann synthesis window, and 1/1.5 for the window-power sum of four
    /// overlapping Hann windows at hop N/4, as the reference `CustomSTFT.inverse` and
    /// `KokoroTail_v2` apply. A normalised tail: no `generatorColaGain`.
    static let synthesisBasis: [Float] = {
        let bins = fftSize / 2 + 1
        var window = [Double](repeating: 0, count: fftSize)
        for n in 0..<fftSize { window[n] = 0.5 - 0.5 * cos(2 * Double.pi * Double(n) / Double(fftSize)) }
        var powerSum = 0.0
        for offset in stride(from: 0, to: fftSize, by: hopSize) { powerSum += window[offset] * window[offset] }
        var basis = [Float](repeating: 0, count: fftSize * harChannels)
        for n in 0..<fftSize {
            for k in 0..<bins {
                let scale = (k == 0 || k == bins - 1 ? 1.0 : 2.0) / Double(fftSize) * window[n] / powerSum
                let angle = 2 * Double.pi * Double(k) * Double(n) / Double(fftSize)
                basis[n * harChannels + k] = Float(cos(angle) * scale)
                basis[n * harChannels + bins + k] = Float(-sin(angle) * scale)
            }
        }
        return basis
    }()

    /// `conv_post` logits, channel-major `(22, frames)`, → audio of `(frames - 1) * 5` samples:
    /// magnitude `exp` of channels 0-10, phase `sin` of channels 11-21, inverse STFT with n_fft 20,
    /// hop 5, periodic Hann (``synthesisBasis``), centre-trimmed by 10 samples on each side.
    static func tail(logits: [Float], frames: Int) -> [Float] {
        let bins = fftSize / 2 + 1
        precondition(logits.count == harChannels * frames && frames >= 1, "tail: expected (22, \(frames)) logits")
        var count = Int32(bins * frames)
        var magnitude = [Float](repeating: 0, count: bins * frames)
        var phase = magnitude
        logits.withUnsafeBufferPointer { source in
            guard let source = source.baseAddress else { return }
            vvexpf(&magnitude, source, &count)
            vvsinf(&phase, source + bins * frames, &count)
        }
        var cosine = magnitude
        var sine = magnitude
        vvcosf(&cosine, phase, &count)
        vvsinf(&sine, phase, &count)
        // (22, frames): real parts, then imaginary parts.
        var spectrum = [Float](repeating: 0, count: harChannels * frames)
        spectrum.withUnsafeMutableBufferPointer { out in
            guard let out = out.baseAddress else { return }
            vDSP_vmul(magnitude, 1, cosine, 1, out, 1, vDSP_Length(bins * frames))
            vDSP_vmul(magnitude, 1, sine, 1, out + bins * frames, 1, vDSP_Length(bins * frames))
        }
        // (20, frames) windowed inverse-DFT frames.
        var synthesized = [Float](repeating: 0, count: fftSize * frames)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans, Int32(fftSize), Int32(frames), Int32(harChannels), 1,
            synthesisBasis, Int32(harChannels), spectrum, Int32(frames), 0, &synthesized, Int32(frames))
        // Overlap-add at hop 5, then drop the n_fft / 2 centre padding on each side.
        let padded = (frames - 1) * hopSize + fftSize
        var audio = [Float](repeating: 0, count: padded)
        audio.withUnsafeMutableBufferPointer { out in
            synthesized.withUnsafeBufferPointer { source in
                guard let out = out.baseAddress, let source = source.baseAddress else { return }
                for n in 0..<fftSize {
                    vDSP_vadd(source + n * frames, 1, out + n, hopSize, out + n, hopSize, vDSP_Length(frames))
                }
            }
        }
        let trim = fftSize / 2
        return Array(audio[trim..<(padded - trim)])
    }

    /// Package output `(rows, 22, 1, W2)` for `acousticFrames` → audio of `acousticFrames * 600` samples.
    static func audio(logits folded: [Float], acousticFrames: Int, geometry: Geometry) -> [Float] {
        let frames = acousticFrames * 2 * stage2Rate + 1
        let logits = unfold(
            folded, channels: harChannels, rate: stage2Rate, extra: stage2Extra, geometry: geometry, total: frames)
        return tail(logits: logits, frames: frames)
    }

    // MARK: - Package inputs

    /// The package's fp16 inputs for `acousticFrames` frames: the decoder `features` (fp16
    /// `[1, 512, 2T]`), the native source's `har` spectrum (channel-major `(22, 120T + 1)`) and
    /// `style_timbre` (`voice[:128]`). Every array comes from `KokoroAneArrays.makeArray`.
    static func inputs(
        features: MLMultiArray, har: [Float], styleTimbre: [Float], acousticFrames: Int, geometry: Geometry
    ) throws -> [String: MLMultiArray] {
        let frames = acousticFrames * 2
        guard frames > 0, frames <= geometry.capacity, features.shape.map(\.intValue) == [1, xPreChannels, frames],
            har.count == harChannels * (stage2Rate * frames + 1), styleTimbre.count == styleDimension
        else {
            throw KokoroAneV3Error.invalidInput(
                "Folded generator holds \(geometry.capacity) x_pre frames; got \(frames) with "
                    + "features \(features.shape), har \(har.count), style \(styleTimbre.count)")
        }
        let xPre = fold(
            KokoroAneV3Arrays.readFloats(features), channels: xPreChannels, rate: 1, extra: 0, geometry: geometry)
        let harFolded = fold(har, channels: harChannels, rate: stage2Rate, extra: stage2Extra, geometry: geometry)
        let (stats1, zero1) = masks(rate: stage1Rate, extra: 0, valid: frames * stage1Rate, geometry: geometry)
        let (stats2, zero2) = masks(
            rate: stage2Rate, extra: stage2Extra, valid: frames * stage2Rate + 1, geometry: geometry)
        let rows = geometry.rows
        return [
            "x_pre": try KokoroAneV3Arrays.float16Array(shape: [rows, xPreChannels, 1, geometry.width0], from: xPre),
            "har": try KokoroAneV3Arrays.float16Array(shape: [rows, harChannels, 1, geometry.width2], from: harFolded),
            "har_s2d": try KokoroAneV3Arrays.float16Array(
                shape: [rows, harChannels * noiseStride, 1, geometry.depthColumns],
                from: spaceToDepth(harFolded, channels: harChannels, width: geometry.width2, rows: rows)),
            "style_timbre": try KokoroAneV3Arrays.float16Array(shape: [1, styleDimension], from: styleTimbre),
            "sm1": try KokoroAneV3Arrays.float16Array(shape: [rows, 1, 1, geometry.width1], from: stats1),
            "zm1": try KokoroAneV3Arrays.float16Array(shape: [rows, 1, 1, geometry.width1], from: zero1),
            "sm2": try KokoroAneV3Arrays.float16Array(shape: [rows, 1, 1, geometry.width2], from: stats2),
            "zm2": try KokoroAneV3Arrays.float16Array(shape: [rows, 1, 1, geometry.width2], from: zero2),
        ]
    }

    // MARK: - Packages

    /// `true` unless ``enabledEnvironmentKey`` is set to `0`, `false` or `off`.
    static var isEnabledByEnvironment: Bool {
        guard let raw = ProcessInfo.processInfo.environment[enabledEnvironmentKey] else { return true }
        return !["0", "false", "off", "no"].contains(raw.trimmingCharacters(in: .whitespaces).lowercased())
    }

    /// Directory the packages are loaded from: ``directoryEnvironmentKey`` when set, otherwise
    /// `<v3 root>/fold`, which `KokoroAneV3Assets.ensure` fills from the pinned English manifest
    /// (`KokoroAneV3Assets.foldPackages`; Spanish and French share those assets). `nil` when the folded
    /// generator is off (`enabled` false or the environment opt-out) and for the variants whose manifest
    /// pins no packages: Mandarin runs v1.1-zh, not the Kokoro-82M v1.0 generator the packages hold, and
    /// the Japanese manifest predates them, so Japanese runs the base chain unless the override names
    /// a directory.
    static func directory(v3Root: URL, variant: KokoroAneVariant = .english, enabled: Bool = true) -> URL? {
        let assets = KokoroAneV3Assets.assetVariant(variant)
        guard enabled, isEnabledByEnvironment, assets != .mandarin else { return nil }
        if let override = ProcessInfo.processInfo.environment[directoryEnvironmentKey], !override.isEmpty {
            return URL(fileURLWithPath: override, isDirectory: true)
        }
        guard assets == .english else { return nil }
        return v3Root.appendingPathComponent("fold", isDirectory: true)
    }

    /// Buckets whose package (`KokoroGeneratorFold_<bucket>.mlmodelc` or `.mlpackage`) is in `directory`:
    /// the pinned seven (`KokoroAneV3Assets.bucketPairs`) and any other pair an app or a later release puts
    /// beside them. A source package is compiled on first load like the
    /// `fast/` and `decoder/` stages (`KokoroAneV3Pipeline.loadModel`), and the compiled bundle is loaded
    /// from then on; the pipeline loads each bucket's package on the first request that lands in it.
    static func buckets(in directory: URL) -> [Int] {
        guard
            let names = try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        else { return [] }
        let buckets = names.compactMap { url -> Int? in
            guard url.lastPathComponent.hasPrefix(bundlePrefix) else { return nil }
            switch url.pathExtension {
            case "mlmodelc": guard KokoroAneV3Assets.isCompiledBundle(at: url) else { return nil }
            case "mlpackage": break
            default: return nil
            }
            return Int(url.deletingPathExtension().lastPathComponent.dropFirst(bundlePrefix.count))
        }
        return Array(Set(buckets)).sorted()
    }

    // MARK: - Placement gate

    /// Where `MLComputePlan` puts a package's ops, by preferred device.
    struct Placement: Equatable, Sendable, Codable {
        var neuralEngine = 0
        var gpu = 0
        var cpu = 0
        /// Ops on a device this SDK has no case for: not the Neural Engine, which is all the gate asks.
        var other = 0
        /// Ops the plan gives no device: constants and anything the compiler folded away.
        var unplaced = 0

        /// Ops that run somewhere.
        var placed: Int { neuralEngine + gpu + cpu + other }
        /// Share of the placed ops on the Neural Engine; 0 when nothing is placed.
        var neuralEngineFraction: Double { placed == 0 ? 0 : Double(neuralEngine) / Double(placed) }
    }

    /// Whether a package with `placement` runs on the Neural Engine closely enough to be trusted: at
    /// least ``minimumNeuralEngineFraction`` of its placed ops. A plan that places nothing is refused.
    static func isNeuralEngineResident(_ placement: Placement) -> Bool {
        placement.placed > 0 && placement.neuralEngineFraction >= minimumNeuralEngineFraction
    }

    /// Per-device op counts of the compiled model at `url` under `units`, from its `MLComputePlan`
    /// (every function, nested blocks included). One plan load per package, when the package is first
    /// loaded, unless its verdict is remembered (``PlacementRecord``).
    @available(macOS 14.4, iOS 17.4, tvOS 17.4, *)
    static func placement(ofCompiledModelAt url: URL, units: MLComputeUnits) async throws -> Placement {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units
        let plan = try await MLComputePlan.load(contentsOf: url, configuration: configuration)
        guard case .program(let program) = plan.modelStructure else {
            throw KokoroAneV3Error.invalidInput("\(url.lastPathComponent) is not an ML program")
        }
        var placement = Placement()
        func visit(_ block: MLModelStructure.Program.Block) {
            for operation in block.operations {
                switch plan.deviceUsage(for: operation)?.preferred {
                case .neuralEngine: placement.neuralEngine += 1
                case .gpu: placement.gpu += 1
                case .cpu: placement.cpu += 1
                case nil: placement.unplaced += 1
                @unknown default: placement.other += 1
                }
                operation.blocks.forEach(visit)
            }
        }
        for function in program.functions.values { visit(function.block) }
        return placement
    }

    // MARK: - Placement verdict cache

    /// `<fold directory>/placement-cache.json`: one ``PlacementRecord`` per package name.
    static let placementCacheFile = "placement-cache.json"

    /// What a remembered placement is good for: the same compiled bundle (its name is the record's
    /// key, its size catches a replaced package), the same OS build and the same hardware. Any
    /// change re-runs the compute plan, so an OS update or a new device re-checks the gate.
    struct PlacementKey: Equatable, Codable, Sendable {
        /// Bytes of the compiled bundle's files.
        var bytes: Int
        /// `ProcessInfo.operatingSystemVersionString`, which includes the build.
        var operatingSystem: String
        /// `SystemInfo.hardwareModel` (`Mac16,5`, `iPhone17,1`).
        var hardware: String

        /// The key of the compiled bundle at `url` on this OS build and device.
        static func current(forCompiledBundleAt url: URL) -> PlacementKey {
            PlacementKey(
                bytes: bundleBytes(at: url), operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString,
                hardware: SystemInfo.hardwareModel)
        }
    }

    /// A package's compute-plan placement and the key it was measured under. Persisting it means
    /// later launches skip `MLComputePlan`, which compiles the package apart from the model (about
    /// 5 s per package the first time in an executable, M5 Pro / macOS 27).
    struct PlacementRecord: Equatable, Codable, Sendable {
        var key: PlacementKey
        var placement: Placement
    }

    /// Total size of the regular files under `url` (a compiled bundle is a directory).
    static func bundleBytes(at url: URL) -> Int {
        let keys: Set<URLResourceKey> = [.isRegularFileKey, .fileSizeKey]
        guard let files = FileManager.default.enumerator(at: url, includingPropertiesForKeys: Array(keys)) else {
            return 0
        }
        var bytes = 0
        for case let file as URL in files {
            guard let values = try? file.resourceValues(forKeys: keys), values.isRegularFile == true else { continue }
            bytes += values.fileSize ?? 0
        }
        return bytes
    }

    /// The records in `directory`'s cache file; empty when there is none or it does not parse.
    static func readPlacementCache(in directory: URL) -> [String: PlacementRecord] {
        let url = directory.appendingPathComponent(placementCacheFile)
        guard let data = try? Data(contentsOf: url) else { return [:] }
        return (try? JSONDecoder().decode([String: PlacementRecord].self, from: data)) ?? [:]
    }

    /// Writes `records` to `directory`'s cache file. Best effort: a read-only directory keeps the
    /// gate working, it just re-plans next launch.
    static func writePlacementCache(_ records: [String: PlacementRecord], in directory: URL) {
        let url = directory.appendingPathComponent(placementCacheFile)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        do {
            try encoder.encode(records).write(to: url, options: .atomic)
        } catch {
            logger.info("Could not remember the folded generator placement at \(url.path): \(error)")
        }
    }

    /// The remembered placement of the package `name`, if its record's key is the compiled bundle
    /// at `compiledURL` on this OS build and hardware.
    static func cachedPlacement(
        for name: String, compiledURL: URL, in records: [String: PlacementRecord]
    ) -> Placement? {
        guard let record = records[name], record.key == PlacementKey.current(forCompiledBundleAt: compiledURL) else {
            return nil
        }
        return record.placement
    }

    /// The placement gate refused a package: it has no compute plan, or too few of its ops prefer the
    /// Neural Engine. A verdict about this Neural Engine, not about one package, so the pipeline turns
    /// the folded generator off for every bucket (``KokoroAneV3Pipeline/isFoldedGeneratorActive``).
    struct PlacementRefusal: Error, CustomStringConvertible {
        let package: String
        let reason: String
        var description: String { "\(package) \(reason)" }
    }

    /// Loads the packages for `buckets` and gates each on its compute plan (``gate(_:directory:)``).
    /// `nil`, with the reason logged, when a package fails to load, has no plan, or is not
    /// ``isNeuralEngineResident(_:)``: the pipeline then keeps the base Noise/Vocoder/Tail chain.
    static func load(directory: URL, buckets: [Int]) async throws -> KokoroAneV3FoldedGenerator? {
        let generator: KokoroAneV3FoldedGenerator
        do {
            generator = try KokoroAneV3FoldedGenerator(directory: directory, buckets: buckets)
        } catch let error as CancellationError {
            throw error
        } catch {
            logger.warning("Folded generator off: \(error) loading from \(directory.path); using the base chain")
            return nil
        }
        do {
            try await gate(generator, directory: directory)
        } catch let refusal as PlacementRefusal {
            logger.warning("Folded generator off: \(refusal); using the base chain")
            return nil
        }
        return generator
    }

    /// Gates every package `generator` loaded on its compute plan: throws ``PlacementRefusal`` when a
    /// package has no plan or is not ``isNeuralEngineResident(_:)``. Before macOS 14.4 / iOS 17.4
    /// there is no `MLComputePlan`, so only the load is checked. Each package's placement is remembered
    /// in ``placementCacheFile`` next to it (``PlacementRecord``), so a later load of the same bundle on
    /// the same OS build and hardware skips the plan; a changed key re-plans.
    static func gate(_ generator: KokoroAneV3FoldedGenerator, directory: URL) async throws {
        guard #available(macOS 14.4, iOS 17.4, tvOS 17.4, *) else { return }
        let logsPlacement = ProcessInfo.processInfo.environment[placementLogEnvironmentKey] == "1"
        var records = readPlacementCache(in: directory)
        var remembered = false
        defer { if remembered { writePlacementCache(records, in: directory) } }
        for (bucket, compiled) in generator.compiledURLs.sorted(by: { $0.key < $1.key }) {
            let name = bundlePrefix + String(bucket)
            let placement: Placement
            let start = DispatchTime.now().uptimeNanoseconds
            let cached = cachedPlacement(for: name, compiledURL: compiled, in: records)
            if let cached {
                placement = cached
            } else {
                do {
                    placement = try await Self.placement(ofCompiledModelAt: compiled, units: .cpuAndNeuralEngine)
                } catch let error as CancellationError {
                    throw error
                } catch {
                    throw PlacementRefusal(package: name, reason: "has no compute plan (\(error))")
                }
                records[name] = PlacementRecord(key: .current(forCompiledBundleAt: compiled), placement: placement)
                remembered = true
            }
            if logsPlacement {
                // The plan is compiled apart from the model and cached per executable: ~5 s per
                // package the first time, ~0.1 s after (M5 Pro, macOS 27); a remembered record skips it.
                let seconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
                logger.info(
                    "\(name) placement: \(placement.neuralEngine) Neural Engine, \(placement.gpu) GPU, "
                        + "\(placement.cpu) CPU, \(placement.other) other, \(placement.unplaced) unplaced ops "
                        + "(\(cached == nil ? "plan" : "remembered") in \(String(format: "%.2f", seconds)) s)")
            }
            guard isNeuralEngineResident(placement) else {
                throw PlacementRefusal(
                    package: name,
                    reason: "places \(String(format: "%.1f", placement.neuralEngineFraction * 100))% of its ops on the "
                        + "Neural Engine (\(placement.cpu) CPU, \(placement.gpu) GPU of \(placement.placed)), below "
                        + "\(String(format: "%.0f", minimumNeuralEngineFraction * 100))%")
            }
        }
    }

    private let models: [Int: MLModel]
    private let geometries: [Int: Geometry]
    /// The compiled bundle each package was loaded from, for its compute plan.
    private let compiledURLs: [Int: URL]

    /// Buckets this generator serves, ascending.
    var buckets: [Int] { geometries.keys.sorted() }

    /// Loads `KokoroGeneratorFold_<bucket>` for each bucket on `.cpuAndNeuralEngine` and checks its
    /// input shapes against ``Geometry/forBucket(_:)``. No placement gate: see ``load(directory:buckets:)``.
    init(directory: URL, buckets: [Int]) throws {
        var models: [Int: MLModel] = [:]
        var geometries: [Int: Geometry] = [:]
        var compiledURLs: [Int: URL] = [:]
        for bucket in buckets {
            let name = Self.bundlePrefix + String(bucket)
            guard let geometry = Geometry.forBucket(bucket) else { throw KokoroAneV3Error.missingModel(name) }
            let (model, compiled) = try KokoroAneV3Pipeline.loadModel(
                in: directory, name: name, units: .cpuAndNeuralEngine)
            let inputs = model.modelDescription.inputDescriptionsByName
            let expected: [String: [Int]] = [
                "x_pre": [geometry.rows, Self.xPreChannels, 1, geometry.width0],
                "har": [geometry.rows, Self.harChannels, 1, geometry.width2],
                "har_s2d": [geometry.rows, Self.harChannels * Self.noiseStride, 1, geometry.depthColumns],
                "style_timbre": [1, Self.styleDimension],
                "sm1": [geometry.rows, 1, 1, geometry.width1], "zm1": [geometry.rows, 1, 1, geometry.width1],
                "sm2": [geometry.rows, 1, 1, geometry.width2], "zm2": [geometry.rows, 1, 1, geometry.width2],
            ]
            for (input, shape) in expected {
                guard let constraint = inputs[input]?.multiArrayConstraint, constraint.dataType == .float16,
                    constraint.shape.map(\.intValue) == shape
                else {
                    throw KokoroAneV3Error.invalidInput("\(name) input '\(input)' does not match geometry \(shape)")
                }
            }
            guard model.modelDescription.outputDescriptionsByName["logits"] != nil else {
                throw KokoroAneV3Error.missingOutput("\(name) logits")
            }
            models[bucket] = model
            geometries[bucket] = geometry
            compiledURLs[bucket] = compiled
        }
        self.models = models
        self.geometries = geometries
        self.compiledURLs = compiledURLs
    }

    func geometry(for bucket: Int) -> Geometry? { geometries[bucket] }

    /// Runs the bucket's package on the inputs from ``inputs(features:har:styleTimbre:acousticFrames:geometry:)``
    /// and returns the `(rows, 22, 1, W2)` logits as contiguous floats.
    func predict(bucket: Int, inputs: [String: MLMultiArray]) throws -> [Float] {
        guard let model = models[bucket], let geometry = geometries[bucket] else {
            throw KokoroAneV3Error.missingModel(Self.bundlePrefix + String(bucket))
        }
        let stage = Self.bundlePrefix + String(bucket)
        KokoroAneArrays.assertOverreadSafe(inputs, stage: stage)
        try Task.checkCancellation()
        return try autoreleasepool {
            let output = try model.prediction(
                from: MLDictionaryFeatureProvider(dictionary: inputs.mapValues { MLFeatureValue(multiArray: $0) }))
            guard let logits = output.featureValue(for: "logits")?.multiArrayValue,
                logits.shape.map(\.intValue) == [geometry.rows, Self.harChannels, 1, geometry.width2]
            else { throw KokoroAneV3Error.missingOutput("\(stage) logits") }
            return Self.readRows(logits)
        }
    }

    /// Contiguous floats of a `(rows, channels, 1, width)` output whose outer strides may be padded.
    static func readRows(_ array: MLMultiArray) -> [Float] {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        guard shape.count == 4, shape[2] == 1, strides[3] == 1, array.dataType == .float16 || array.dataType == .float32
        else { return KokoroAneV3Arrays.readFloats(array) }
        let width = shape[3]
        var values = [Float](repeating: 0, count: shape[0] * shape[1] * width)
        values.withUnsafeMutableBufferPointer { out in
            guard let out = out.baseAddress else { return }
            for row in 0..<shape[0] {
                for channel in 0..<shape[1] {
                    let offset = row * strides[0] + channel * strides[1]
                    let destination = out + (row * shape[1] + channel) * width
                    if array.dataType == .float32 {
                        destination.update(
                            from: array.dataPointer.assumingMemoryBound(to: Float.self) + offset, count: width)
                    } else {
                        var source = vImage_Buffer(
                            data: array.dataPointer.assumingMemoryBound(to: UInt16.self) + offset, height: 1,
                            width: vImagePixelCount(width), rowBytes: width * MemoryLayout<UInt16>.stride)
                        var target = vImage_Buffer(
                            data: destination, height: 1, width: vImagePixelCount(width),
                            rowBytes: width * MemoryLayout<Float>.stride)
                        vImageConvert_Planar16FtoPlanarF(&source, &target, 0)
                    }
                }
            }
        }
        return values
    }
}
#endif
