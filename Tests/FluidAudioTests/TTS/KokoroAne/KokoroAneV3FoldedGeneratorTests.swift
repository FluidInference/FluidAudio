import CoreML
import XCTest

@testable import FluidAudio

/// Host side of the folded all-ANE Kokoro generator (`KokoroGeneratorFold_<bucket>`).
///
/// The pure parts (geometry, masks, space-to-depth, fold/unfold, tail) run everywhere. Set
/// `KOKORO_FOLD_FEEDS_DIR` to model-lab `models/kokoro-ane-fold/build/feeds` to compare them with
/// the Python export's feeds and reference audio, and `FLUIDAUDIO_RUN_KOKORO_V3=1` for the
/// real-model comparison of the folded route against the base chain.
final class KokoroAneV3FoldedGeneratorTests: XCTestCase {
    private typealias Fold = KokoroAneV3FoldedGenerator

    // MARK: - Pure

    /// The geometry table of the model-lab README.
    func testGeometryMatchesThePackages() throws {
        let narrow = try XCTUnwrap(Fold.Geometry.forBucket(120))
        XCTAssertEqual(narrow, Fold.Geometry(rows: 1, core: 240, halo: 10))
        XCTAssertEqual(
            [narrow.width0, narrow.width1, narrow.width2, narrow.depthColumns, narrow.capacity],
            [260, 2600, 15605, 2603, 240])
        let wide = try XCTUnwrap(Fold.Geometry.forBucket(200))
        XCTAssertEqual(wide, Fold.Geometry(rows: 2, core: 200, halo: 10))
        XCTAssertEqual(
            [wide.width0, wide.width1, wide.width2, wide.depthColumns, wide.capacity], [220, 2200, 13205, 2203, 400])
        // 160: 320 x_pre frames need two rows; the halves are 160 wide, so a 134-frame reply (the
        // typical short answer, 268 x_pre frames) no longer runs the 200 package.
        let middle = try XCTUnwrap(Fold.Geometry.forBucket(160))
        XCTAssertEqual(middle, Fold.Geometry(rows: 2, core: 160, halo: 10))
        XCTAssertEqual(
            [middle.width0, middle.width1, middle.width2, middle.depthColumns, middle.capacity],
            [180, 1800, 10805, 1803, 320])
        XCTAssertEqual(middle.rowStart(1), 150)
        XCTAssertEqual([0, 159, 160, 319, 400].map(middle.owner(ofFrame:)), [0, 0, 1, 1, 1])
        XCTAssertEqual(Fold.spaceToDepthTotal(15605), 15618)
        XCTAssertEqual(Fold.spaceToDepthTotal(10805), 10818)
        XCTAssertEqual(Fold.spaceToDepthTotal(13205), 13218)
        XCTAssertNil(Fold.Geometry.forBucket(0))
        XCTAssertEqual(wide.rowStart(0), -10)
        XCTAssertEqual(wide.rowStart(1), 190)
        XCTAssertEqual([-3, 0, 199, 200, 1000].map(wide.owner(ofFrame:)), [0, 0, 0, 1, 1])
        for geometry in [narrow, middle, wide] {
            XCTAssertLessThanOrEqual(geometry.width2, Fold.aneAxisLimit)
        }
    }

    /// The fold packages are discovered by name in their directory, ascending and once per bucket,
    /// compiled bundles only when they hold `coremldata.bin`; the pipeline then serves a request from
    /// the first bucket that holds its frames, so 121-160 frames go to the 160 package, not the 200.
    func testBucketDiscoveryPicksTheSmallestFittingBucket() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "kokoro-fold-buckets-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        for compiled in ["KokoroGeneratorFold_200", "KokoroGeneratorFold_160", "KokoroGeneratorFold_120"] {
            let bundle = directory.appendingPathComponent(compiled + ".mlmodelc", isDirectory: true)
            try FileManager.default.createDirectory(at: bundle, withIntermediateDirectories: true)
            try Data().write(to: bundle.appendingPathComponent("coremldata.bin"))
        }
        // A source package counts once with its compiled sibling; a bundle still being compiled (no
        // marker), another prefix and a stray file do not.
        for ignored in [
            "KokoroGeneratorFold_120.mlpackage", "KokoroGeneratorFold_240.mlmodelc", "KokoroDecoderPre_160.mlmodelc",
        ] {
            try FileManager.default.createDirectory(
                at: directory.appendingPathComponent(ignored, isDirectory: true), withIntermediateDirectories: true)
        }
        try Data().write(to: directory.appendingPathComponent("placement-cache.json"))
        let buckets = Fold.buckets(in: directory)
        XCTAssertEqual(buckets, [120, 160, 200])
        for bucket in buckets {
            let geometry = try XCTUnwrap(Fold.Geometry.forBucket(bucket), "\(bucket)")
            XCTAssertEqual(geometry.capacity, 2 * bucket)
            XCTAssertEqual(geometry.halo, 10)
            XCTAssertLessThanOrEqual(geometry.core, 240)
        }
        // `KokoroAneV3Pipeline.decode` takes `decoderBuckets.first(where: { $0 >= frames })` over the
        // ascending buckets that have both a masked decoder and a fold package.
        func bucket(for frames: Int) -> Int? { buckets.first(where: { $0 >= frames }) }
        XCTAssertEqual([2, 95, 120].map(bucket(for:)), [120, 120, 120])
        XCTAssertEqual([121, 134, 151, 160].map(bucket(for:)), [160, 160, 160, 160])
        XCTAssertEqual([161, 184, 200].map(bucket(for:)), [200, 200, 200])
        XCTAssertNil(bucket(for: 201), "above every bucket the base chain runs")
    }

    /// Zero mask: the index is valid. Stats mask: valid and owned by the row, so the AdaIN
    /// statistics count every valid index exactly once.
    func testMasksCountEveryValidIndexOnce() throws {
        let geometry = try XCTUnwrap(Fold.Geometry.forBucket(200))
        for (rate, extra, valid) in [(10, 0, 316 * 10), (60, 5, 316 * 60 + 1), (60, 5, 400 * 60 + 1), (1, 0, 5)] {
            let (stats, zero) = Fold.masks(rate: rate, extra: extra, valid: valid, geometry: geometry)
            let width = geometry.width0 * rate + extra
            XCTAssertEqual(stats.count, geometry.rows * width)
            XCTAssertEqual(zero.count, stats.count)
            XCTAssertTrue(stats.allSatisfy { $0 == 0 || $0 == 1 })
            XCTAssertTrue(zero.allSatisfy { $0 == 0 || $0 == 1 })
            XCTAssertTrue(zip(stats, zero).allSatisfy { $0 <= $1 }, "stats mask outside the zero mask")
            XCTAssertEqual(Int(stats.reduce(0, +)), valid, "rate \(rate) valid \(valid)")
            for row in 0..<geometry.rows {
                let start = geometry.rowStart(row) * rate
                let expected = max(0, min(width, valid - start) - max(0, -start))
                let ones = Int(zero[(row * width)..<((row + 1) * width)].reduce(0, +))
                XCTAssertEqual(ones, expected, "rate \(rate) valid \(valid) row \(row)")
            }
        }
    }

    /// Channel `c * 6 + e` at column `q` holds the 3-zero-padded input at `6q + e - 3`.
    func testSpaceToDepthLaysOutSixPhases() {
        let single = Fold.spaceToDepth([1, 2, 3, 4, 5, 6, 7], channels: 1, width: 7, rows: 1)
        XCTAssertEqual(single, [0, 4, 0, 0, 5, 0, 0, 6, 0, 1, 7, 0, 2, 0, 0, 3, 0, 0])
        // Two rows of two channels: every (row, channel) block is shuffled on its own.
        let width = 7
        let folded = (0..<(2 * 2 * width)).map { Float(100 + $0) }
        let depth = Fold.spaceToDepth(folded, channels: 2, width: width, rows: 2)
        let columns = Fold.spaceToDepthTotal(width) / Fold.noiseStride
        XCTAssertEqual(depth.count, 2 * 2 * Fold.noiseStride * columns)
        for row in 0..<2 {
            for channel in 0..<2 {
                for phase in 0..<Fold.noiseStride {
                    for column in 0..<columns {
                        let index = column * Fold.noiseStride + phase - Fold.noisePadding
                        let expected = (0..<width).contains(index) ? folded[(row * 2 + channel) * width + index] : 0
                        XCTAssertEqual(
                            depth[((row * 2 + channel) * Fold.noiseStride + phase) * columns + column], expected)
                    }
                }
            }
        }
    }

    /// `unfold` takes every global index from its owning row, so it inverts `fold`; the halos hold
    /// the neighbouring row's frames and zeros outside the valid range.
    func testUnfoldInvertsFold() throws {
        let geometry = try XCTUnwrap(Fold.Geometry.forBucket(200))
        let frames = 316
        let xPre = (0..<(3 * frames)).map(Float.init)
        let folded = Fold.fold(xPre, channels: 3, rate: 1, extra: 0, geometry: geometry)
        XCTAssertEqual(folded.count, 2 * 3 * geometry.width0)
        XCTAssertEqual(Fold.unfold(folded, channels: 3, rate: 1, extra: 0, geometry: geometry, total: frames), xPre)
        XCTAssertEqual(Array(folded[0..<10]), [Float](repeating: 0, count: 10), "leading halo of row 0")
        XCTAssertEqual(folded[(3 + 1) * geometry.width0], xPre[frames + 190], "row 1's halo starts at frame 190")
        XCTAssertEqual(folded[3 * geometry.width0 + (frames - 190)], 0, "row 1 is zero past the last frame")
        let har = (0..<(2 * (60 * frames + 1))).map(Float.init)
        let harFolded = Fold.fold(har, channels: 2, rate: 60, extra: 5, geometry: geometry)
        XCTAssertEqual(harFolded.count, 2 * 2 * geometry.width2)
        XCTAssertEqual(
            Fold.unfold(harFolded, channels: 2, rate: 60, extra: 5, geometry: geometry, total: 60 * frames + 1), har)
    }

    /// A DC-only spectrum (magnitude 1, zero phase) comes out flat at 2 / (20 · 1.5) = 1/15 wherever
    /// four windows overlap: one-sided scaling, Hann synthesis window and the window-power sum.
    func testTailOfADcSpectrumIsFlat() {
        let frames = 41
        var logits = [Float](repeating: -100, count: Fold.harChannels * frames)
        for frame in 0..<frames {
            logits[frame] = 0
            for channel in 11..<22 { logits[channel * frames + frame] = 0 }
        }
        let audio = Fold.tail(logits: logits, frames: frames)
        XCTAssertEqual(audio.count, (frames - 1) * Fold.hopSize)
        for sample in audio[5..<(audio.count - 5)] {
            XCTAssertEqual(sample, 1 / 15, accuracy: 1e-6)
        }
        XCTAssertEqual(Fold.synthesisBasis.count, 20 * 22)
    }

    /// A Core ML output can pad its outer strides; `readRows` must follow them.
    func testReadRowsHonoursPaddedStrides() throws {
        // (1, 2, 1, 3) with a channel stride of 4: values [1 2 3 _ 4 5 6 _].
        let storage = try KokoroAneV3Arrays.float16Array(shape: [8], from: [1, 2, 3, 99, 4, 5, 6, 99])
        let view = try MLMultiArray(
            dataPointer: storage.dataPointer, shape: [1, 2, 1, 3], dataType: .float16, strides: [8, 4, 3, 1])
        withExtendedLifetime(storage) {
            XCTAssertEqual(Fold.readRows(view), [1, 2, 3, 4, 5, 6])
        }
    }

    /// The folded route needs the decoder buckets and the native source but not the SourceGenerator.
    /// Manifest selection per route. The folded route takes the decoders and the seven pinned fold
    /// packages, not the SourceGenerator; the GPU route takes the SourceGenerator and the decoders, never
    /// the fold packages; the base chain takes neither. A manifest with the English language tag must pin
    /// the 128-token Albert and the decoder and fold package of every pinned bucket; the Japanese one need not.
    func testFoldedRouteSelectsTheDecoderAndFoldAssets() throws {
        for path in ["decoder/KokoroDecoderPre_120.mlpackage/Manifest.json", "fast/native-source.json"] {
            XCTAssertTrue(KokoroAneV3Assets.isDecoderFile(path), path)
            XCTAssertFalse(KokoroAneV3Assets.isSourceGeneratorFile(path), path)
            XCTAssertFalse(KokoroAneV3Assets.isFoldedGeneratorFile(path), path)
        }
        XCTAssertTrue(KokoroAneV3Assets.isSourceGeneratorFile("fast/KokoroSourceGenerator.mlpackage/Manifest.json"))
        XCTAssertFalse(KokoroAneV3Assets.isDecoderFile("fast/KokoroSourceGenerator.mlpackage/Manifest.json"))
        XCTAssertTrue(KokoroAneV3Assets.isFoldedGeneratorFile("fold/KokoroGeneratorFold_160.mlpackage/Manifest.json"))
        XCTAssertFalse(KokoroAneV3Assets.isFastVocoderFile("fold/KokoroGeneratorFold_160.mlpackage/Manifest.json"))
        let shared = [
            "fast/KokoroAlbert_32", "fast/KokoroAlbert_64", "fast/KokoroSourceGenerator",
            "decoder/KokoroDecoderPre_120", "decoder/KokoroDecoderPre_200",
        ]
        XCTAssertEqual(KokoroAneV3Assets.requiredPackages(language: "ja"), shared)
        let english = KokoroAneV3Assets.requiredPackages(language: "en")
        let decoders = Set(
            KokoroAneV3Assets.bucketPairs.map { "decoder/KokoroDecoderPre_\($0).mlpackage/Manifest.json" })
        XCTAssertEqual(decoders.count, 7)
        func makeManifest(language: String, packages: [String]) throws -> (KokoroAneV3Assets.Manifest, Int) {
            let files =
                (packages.map { $0 + ".mlpackage/Manifest.json" }
                + ["fast/native-source.json", "vocab.json", "fold/README.md", "README.md"])
                .map { ["path": $0, "bytes": 1, "sha256": String(repeating: "0", count: 64)] as [String: Any] }
            let json = try JSONSerialization.data(withJSONObject: [
                "schema_version": 1, "language": language,
                "base": [
                    "repo_id": KokoroAneV3Assets.repository, "revision": KokoroAneV3Assets.baseRevision,
                    "directory": "ANE", "models": Array(KokoroAneV3Assets.originalBaseModels),
                ] as [String: Any],
                "files": files,
            ])
            // The two READMEs are never selected.
            return (try JSONDecoder().decode(KokoroAneV3Assets.Manifest.self, from: json), files.count - 2)
        }
        let (manifest, selectable) = try makeManifest(language: "en", packages: english)
        func paths(fastVocoder: Bool, foldedGenerator: Bool) throws -> Set<String> {
            let files = try KokoroAneV3Assets.selectedFiles(
                manifest, fastVocoder: fastVocoder, foldedGenerator: foldedGenerator)
            return Set(files.map(\.path))
        }
        let fold = Set(KokoroAneV3Assets.foldPackages.map { $0 + ".mlpackage/Manifest.json" })
        XCTAssertEqual(fold.count, 7)
        let gpu = try paths(fastVocoder: true, foldedGenerator: false)
        XCTAssertEqual(gpu.count, selectable - fold.count)
        XCTAssertTrue(gpu.isDisjoint(with: fold), "the GPU route never fetches the fold packages")
        XCTAssertTrue(gpu.isSuperset(of: decoders), "the GPU route fetches every decoder bucket")
        XCTAssertEqual(try paths(fastVocoder: true, foldedGenerator: true), gpu)
        let folded = try paths(fastVocoder: false, foldedGenerator: true)
        XCTAssertTrue(folded.isSuperset(of: fold), "the folded route fetches every fold package")
        XCTAssertTrue(folded.isSuperset(of: decoders), "the folded route fetches every decoder bucket")
        XCTAssertEqual(folded.count, selectable - 1)
        XCTAssertEqual(gpu.subtracting(folded), ["fast/KokoroSourceGenerator.mlpackage/Manifest.json"])
        XCTAssertEqual(folded.subtracting(gpu), fold)
        let base = try paths(fastVocoder: false, foldedGenerator: false)
        XCTAssertTrue(base.isDisjoint(with: fold))
        XCTAssertTrue(base.isDisjoint(with: decoders), "the base chain fetches no decoder bucket")
        XCTAssertEqual(
            gpu.subtracting(base),
            decoders.union(["fast/KokoroSourceGenerator.mlpackage/Manifest.json", "fast/native-source.json"]))
        XCTAssertTrue(base.contains("fast/KokoroAlbert_128.mlpackage/Manifest.json"))
        // The English manifest must pin every package, the 100/140/180/240 pairs of `8707eee7` included; the
        // Japanese one is complete with the shared five.
        let (incomplete, _) = try makeManifest(language: "en", packages: shared)
        XCTAssertThrowsError(try KokoroAneV3Assets.selectedFiles(incomplete, fastVocoder: false))
        let (previousPin, _) = try makeManifest(
            language: "en",
            packages: shared + ["fast/KokoroAlbert_128", "decoder/KokoroDecoderPre_160"]
                + [120, 160, 200].map { "fold/KokoroGeneratorFold_\($0)" })
        XCTAssertThrowsError(try KokoroAneV3Assets.selectedFiles(previousPin, fastVocoder: false))
        let (japanese, _) = try makeManifest(language: "ja", packages: shared)
        XCTAssertEqual(
            Set(try KokoroAneV3Assets.selectedFiles(japanese, fastVocoder: false, foldedGenerator: true).map(\.path)),
            [
                "fast/KokoroAlbert_32.mlpackage/Manifest.json", "fast/KokoroAlbert_64.mlpackage/Manifest.json",
                "fast/native-source.json", "vocab.json", "decoder/KokoroDecoderPre_120.mlpackage/Manifest.json",
                "decoder/KokoroDecoderPre_200.mlpackage/Manifest.json",
            ])
    }

    /// The GPU route keeps the SourceGenerator whatever is on disk; the folded route needs a Metal-free
    /// tail and a fold directory, which `KokoroAneV3Assets.ensure` fills for the English assets. Whether
    /// the packages then load is the pipeline's business, so an empty directory still selects the route.
    func testFoldedRouteNeedsAMetalFreeTailAndADirectory() throws {
        let empty = FileManager.default.temporaryDirectory.appendingPathComponent(
            "kokoro-fold-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: empty) }
        XCTAssertEqual(Fold.buckets(in: empty), [])
        XCTAssertEqual(Fold.buckets(in: empty.appendingPathComponent("missing")), [])
        XCTAssertFalse(KokoroAneV3Pipeline.usesFoldedGenerator(.aneTailCpu, foldDirectory: nil))
        XCTAssertTrue(KokoroAneV3Pipeline.usesFoldedGenerator(.aneTailCpu, foldDirectory: empty))
        XCTAssertFalse(KokoroAneV3Pipeline.usesFoldedGenerator(.aneTailGpu, foldDirectory: empty))
        var cpuStages = KokoroAneComputeUnits.aneTailCpu
        cpuStages.postAlbert = .cpuOnly
        XCTAssertTrue(KokoroAneV3Pipeline.usesFoldedGenerator(cpuStages, foldDirectory: empty))
        let root = URL(fileURLWithPath: "/models/en", isDirectory: true)
        XCTAssertNil(Fold.directory(v3Root: root, enabled: false))
        // The packages hold the v1.0 generator; Mandarin runs v1.1-zh.
        XCTAssertNil(Fold.directory(v3Root: root, variant: .mandarin))
        let overridden = ProcessInfo.processInfo.environment[Fold.directoryEnvironmentKey] != nil
        if Fold.isEnabledByEnvironment {
            for variant in [KokoroAneVariant.english, .spanish, .french] {
                XCTAssertNotNil(Fold.directory(v3Root: root, variant: variant), variant.rawValue)
            }
            // Only the English manifest pins the packages; Japanese gets them from the override alone.
            XCTAssertEqual(Fold.directory(v3Root: root, variant: .japanese) != nil, overridden)
        }
        if !overridden, Fold.isEnabledByEnvironment {
            XCTAssertEqual(Fold.directory(v3Root: root)?.path, "/models/en/fold")
        }
    }

    /// The gate takes a package only when at least 95% of its placed ops prefer the Neural Engine.
    /// Constants and other unplaced ops do not count, an unknown device counts against, and a plan
    /// that places nothing is refused.
    func testPlacementGateNeedsNinetyFivePercentOnTheNeuralEngine() {
        XCTAssertEqual(Fold.minimumNeuralEngineFraction, 0.95)
        func placement(ane: Int, gpu: Int = 0, cpu: Int = 0, other: Int = 0, unplaced: Int = 0) -> Fold.Placement {
            Fold.Placement(neuralEngine: ane, gpu: gpu, cpu: cpu, other: other, unplaced: unplaced)
        }
        XCTAssertTrue(Fold.isNeuralEngineResident(placement(ane: 100)))
        XCTAssertTrue(Fold.isNeuralEngineResident(placement(ane: 1)))
        XCTAssertTrue(Fold.isNeuralEngineResident(placement(ane: 95, cpu: 5)), "exactly the threshold")
        XCTAssertTrue(Fold.isNeuralEngineResident(placement(ane: 95, gpu: 5)))
        XCTAssertTrue(
            Fold.isNeuralEngineResident(placement(ane: 19, cpu: 1, unplaced: 1000)), "unplaced ops do not count")
        XCTAssertFalse(Fold.isNeuralEngineResident(placement(ane: 94, cpu: 6)))
        XCTAssertFalse(Fold.isNeuralEngineResident(placement(ane: 949, cpu: 51)), "94.9%")
        XCTAssertFalse(Fold.isNeuralEngineResident(placement(ane: 94, gpu: 3, cpu: 3)))
        XCTAssertFalse(Fold.isNeuralEngineResident(placement(ane: 94, other: 6)))
        XCTAssertFalse(Fold.isNeuralEngineResident(placement(ane: 0, cpu: 100)))
        XCTAssertFalse(Fold.isNeuralEngineResident(placement(ane: 0, unplaced: 50)), "nothing placed")
        XCTAssertFalse(Fold.isNeuralEngineResident(Fold.Placement()))
        XCTAssertEqual(placement(ane: 3, gpu: 1, unplaced: 7).placed, 4)
        XCTAssertEqual(placement(ane: 3, gpu: 1, unplaced: 7).neuralEngineFraction, 0.75)
        XCTAssertEqual(Fold.Placement().neuralEngineFraction, 0)
    }

    /// A remembered placement is reused only for the same bundle size, OS build and hardware;
    /// a different size, build or device, or a missing or unreadable file, re-plans.
    func testPlacementCacheIsKeyedByBundleOsAndHardware() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "kokoro-fold-cache-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        // The key only measures the bundle directory's size: a stand-in of known bytes.
        let bundle = directory.appendingPathComponent("KokoroGeneratorFold_120.mlmodelc", isDirectory: true)
        try FileManager.default.createDirectory(
            at: bundle.appendingPathComponent("weights"), withIntermediateDirectories: true)
        try Data(repeating: 1, count: 1000).write(to: bundle.appendingPathComponent("model.mil"))
        try Data(repeating: 2, count: 24).write(to: bundle.appendingPathComponent("weights/weight.bin"))
        XCTAssertEqual(Fold.bundleBytes(at: bundle), 1024)
        XCTAssertEqual(Fold.bundleBytes(at: directory.appendingPathComponent("missing")), 0)

        let key = Fold.PlacementKey.current(forCompiledBundleAt: bundle)
        XCTAssertEqual(key.bytes, 1024)
        XCTAssertEqual(key.operatingSystem, ProcessInfo.processInfo.operatingSystemVersionString)
        XCTAssertEqual(key.hardware, SystemInfo.hardwareModel)
        XCTAssertFalse(key.hardware.isEmpty)
        XCTAssertFalse(key.operatingSystem.isEmpty)

        let name = "KokoroGeneratorFold_120"
        XCTAssertEqual(Fold.readPlacementCache(in: directory), [:])
        XCTAssertNil(Fold.cachedPlacement(for: name, compiledURL: bundle, in: [:]))
        let placement = Fold.Placement(neuralEngine: 1641, gpu: 0, cpu: 0, other: 0, unplaced: 12)
        Fold.writePlacementCache([name: Fold.PlacementRecord(key: key, placement: placement)], in: directory)
        let file = directory.appendingPathComponent(Fold.placementCacheFile)
        XCTAssertTrue(FileManager.default.fileExists(atPath: file.path))
        let records = Fold.readPlacementCache(in: directory)
        XCTAssertEqual(records, [name: Fold.PlacementRecord(key: key, placement: placement)])
        XCTAssertEqual(Fold.cachedPlacement(for: name, compiledURL: bundle, in: records), placement)
        XCTAssertNil(Fold.cachedPlacement(for: "KokoroGeneratorFold_200", compiledURL: bundle, in: records))

        // A replaced package has another size.
        try Data(repeating: 3, count: 8).write(to: bundle.appendingPathComponent("weights/extra.bin"))
        XCTAssertNil(Fold.cachedPlacement(for: name, compiledURL: bundle, in: records))
        try FileManager.default.removeItem(at: bundle.appendingPathComponent("weights/extra.bin"))
        XCTAssertNotNil(Fold.cachedPlacement(for: name, compiledURL: bundle, in: records))
        // Another OS build or another device re-plans.
        for altered in [
            Fold.PlacementKey(bytes: key.bytes, operatingSystem: key.operatingSystem + ".1", hardware: key.hardware),
            Fold.PlacementKey(bytes: key.bytes, operatingSystem: key.operatingSystem, hardware: "Mac0,0"),
        ] {
            let stale = [name: Fold.PlacementRecord(key: altered, placement: placement)]
            XCTAssertNil(Fold.cachedPlacement(for: name, compiledURL: bundle, in: stale))
        }
        // A file that does not parse is an empty cache, not an error.
        try Data("not json".utf8).write(to: file)
        XCTAssertEqual(Fold.readPlacementCache(in: directory), [:])
        // The JSON is stable and sorted, so it diffs cleanly.
        Fold.writePlacementCache([name: Fold.PlacementRecord(key: key, placement: placement)], in: directory)
        let json = try String(contentsOf: file, encoding: .utf8)
        XCTAssertTrue(json.contains("\"KokoroGeneratorFold_120\""))
        XCTAssertTrue(json.contains("\"bytes\" : 1024"))
        XCTAssertTrue(json.contains("\"neuralEngine\" : 1641"))
    }

    /// With the real packages: the first load plans and writes the cache; the next load reads it
    /// back and does not touch the file.
    func testPlacementVerdictIsRememberedAcrossLoads() async throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_KOKORO_V3"] == "1",
            "Explicitly enable the bounded real-model integration check")
        guard let packages = Self.packagesDirectory else { throw XCTSkip("No fold package directory") }
        let buckets = Fold.buckets(in: packages)
        try XCTSkipIf(buckets.isEmpty, "No fold packages in \(packages.path)")
        let file = packages.appendingPathComponent(Fold.placementCacheFile)
        try? FileManager.default.removeItem(at: file)
        var start = Date()
        let first = try await Fold.load(directory: packages, buckets: buckets)
        let planned = Date().timeIntervalSince(start)
        XCTAssertTrue(FileManager.default.fileExists(atPath: file.path), "the first load must write the cache")
        let records = Fold.readPlacementCache(in: packages)
        XCTAssertEqual(Set(records.keys), Set(buckets.map { Fold.bundlePrefix + String($0) }))
        for bucket in buckets {
            let name = Fold.bundlePrefix + String(bucket)
            let compiled = packages.appendingPathComponent(name + ".mlmodelc")
            XCTAssertEqual(records[name]?.key, Fold.PlacementKey.current(forCompiledBundleAt: compiled), name)
            XCTAssertEqual(records[name].map { Fold.isNeuralEngineResident($0.placement) }, first != nil, name)
        }
        let written = try FileManager.default.attributesOfItem(atPath: file.path)[.modificationDate] as? Date
        start = Date()
        let second = try await Fold.load(directory: packages, buckets: buckets)
        let remembered = Date().timeIntervalSince(start)
        XCTAssertEqual(second?.buckets, first?.buckets)
        let unchanged = try FileManager.default.attributesOfItem(atPath: file.path)[.modificationDate] as? Date
        XCTAssertEqual(unchanged, written, "a cache hit must not rewrite the file")
        print(
            "fold load with the compute plan: \(String(format: "%.2f", planned)) s; "
                + "with the remembered verdict: \(String(format: "%.2f", remembered)) s")
    }

    // MARK: - Python export feeds

    private struct Capture {
        struct Meta: Decodable {
            let xPreFrames: Int
            let rows: Int
            let core: Int
            let halo: Int
            let shapes: [String: [Int]]
            enum CodingKeys: String, CodingKey {
                case xPreFrames = "x_pre_frames"
                case rows, core, halo, shapes
            }
        }
        let bucket: Int
        let name: String
        let directory: URL
        let meta: Meta

        func floats(_ file: String) throws -> [Float] {
            let data = try Data(contentsOf: directory.appendingPathComponent(file))
            return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
    }

    private static var feedsDirectory: URL? {
        ProcessInfo.processInfo.environment["KOKORO_FOLD_FEEDS_DIR"].map { URL(fileURLWithPath: $0, isDirectory: true) }
    }

    /// Where the compiled packages are: `FLUIDAUDIO_KOKORO_FOLD_DIR` or `<default v3 root>/fold`.
    private static var packagesDirectory: URL? {
        guard let root = try? KokoroAneV3Assets.cacheDirectory(variant: .english, directory: nil) else { return nil }
        return Fold.directory(v3Root: root)
    }

    private func captures() throws -> [Capture] {
        guard let feeds = Self.feedsDirectory else {
            throw XCTSkip("Set KOKORO_FOLD_FEEDS_DIR to model-lab models/kokoro-ane-fold/build/feeds")
        }
        var captures: [Capture] = []
        for bucketDirectory in try FileManager.default.contentsOfDirectory(at: feeds, includingPropertiesForKeys: nil) {
            guard let bucket = Int(bucketDirectory.lastPathComponent) else { continue }
            for directory in try FileManager.default.contentsOfDirectory(
                at: bucketDirectory, includingPropertiesForKeys: nil)
            {
                let metaURL = directory.appendingPathComponent("meta.json")
                guard FileManager.default.fileExists(atPath: metaURL.path) else { continue }
                let meta = try JSONDecoder().decode(Capture.Meta.self, from: Data(contentsOf: metaURL))
                captures.append(
                    Capture(bucket: bucket, name: directory.lastPathComponent, directory: directory, meta: meta))
            }
        }
        XCTAssertFalse(captures.isEmpty)
        return captures.sorted { ($0.bucket, $0.name) < ($1.bucket, $1.name) }
    }

    private static func rms(_ values: [Float]) -> Double {
        (values.reduce(0) { $0 + Double($1) * Double($1) } / Double(max(values.count, 1))).squareRoot()
    }

    private static func snr(_ got: [Float], _ want: [Float]) -> Double {
        let error = zip(got, want).map { $0 - $1 }
        return 20 * log10(rms(want) / max(rms(error), 1e-30))
    }

    private static func correlation(_ a: [Float], _ b: [Float]) -> Double {
        let count = Double(min(a.count, b.count))
        let meanA = a.reduce(0) { $0 + Double($1) } / count
        let meanB = b.reduce(0) { $0 + Double($1) } / count
        var cross = 0.0
        var squareA = 0.0
        var squareB = 0.0
        for (x, y) in zip(a, b) {
            cross += (Double(x) - meanA) * (Double(y) - meanB)
            squareA += (Double(x) - meanA) * (Double(x) - meanA)
            squareB += (Double(y) - meanB) * (Double(y) - meanB)
        }
        return cross / (squareA * squareB).squareRoot()
    }

    /// The Swift host builds the package inputs the Python export wrote, value for value.
    func testFeedsMatchThePythonExport() throws {
        for capture in try captures() {
            let geometry = try XCTUnwrap(Fold.Geometry.forBucket(capture.bucket), capture.name)
            XCTAssertEqual([geometry.rows, geometry.core, geometry.halo], [capture.meta.rows, capture.meta.core, 10])
            let frames = capture.meta.xPreFrames
            let xFolded = try capture.floats("x_pre.bin")
            XCTAssertEqual(xFolded.count, geometry.rows * Fold.xPreChannels * geometry.width0)
            let xPre = Fold.unfold(
                xFolded, channels: Fold.xPreChannels, rate: 1, extra: 0, geometry: geometry, total: frames)
            XCTAssertEqual(Fold.fold(xPre, channels: Fold.xPreChannels, rate: 1, extra: 0, geometry: geometry), xFolded)
            let harFolded = try capture.floats("har.bin")
            let har = Fold.unfold(
                harFolded, channels: Fold.harChannels, rate: Fold.stage2Rate, extra: Fold.stage2Extra,
                geometry: geometry, total: Fold.stage2Rate * frames + 1)
            XCTAssertEqual(
                Fold.fold(
                    har, channels: Fold.harChannels, rate: Fold.stage2Rate, extra: Fold.stage2Extra, geometry: geometry),
                harFolded)
            XCTAssertEqual(
                Fold.spaceToDepth(harFolded, channels: Fold.harChannels, width: geometry.width2, rows: geometry.rows),
                try capture.floats("har_s2d.bin"), "\(capture.name) har_s2d")
            let (stats1, zero1) = Fold.masks(rate: Fold.stage1Rate, extra: 0, valid: frames * 10, geometry: geometry)
            XCTAssertEqual(stats1, try capture.floats("sm1.bin"), "\(capture.name) sm1")
            XCTAssertEqual(zero1, try capture.floats("zm1.bin"), "\(capture.name) zm1")
            let (stats2, zero2) = Fold.masks(
                rate: Fold.stage2Rate, extra: Fold.stage2Extra, valid: frames * 60 + 1, geometry: geometry)
            XCTAssertEqual(stats2, try capture.floats("sm2.bin"), "\(capture.name) sm2")
            XCTAssertEqual(zero2, try capture.floats("zm2.bin"), "\(capture.name) zm2")
            // The fp16 arrays the package receives: its shapes, slack-padded, the same values in fp16.
            let features = try KokoroAneV3Arrays.float16Array(shape: [1, Fold.xPreChannels, frames], from: xPre)
            let inputs = try Fold.inputs(
                features: features, har: har, styleTimbre: try capture.floats("style_timbre.bin"),
                acousticFrames: frames / 2, geometry: geometry)
            XCTAssertEqual(Set(inputs.keys), Set(capture.meta.shapes.keys))
            for (name, shape) in capture.meta.shapes {
                let array = try XCTUnwrap(inputs[name], name)
                XCTAssertEqual(array.shape.map(\.intValue), shape, name)
                XCTAssertEqual(array.dataType, .float16, name)
                XCTAssertTrue(KokoroAneArrays.isOverreadSafe(array), name)
                let expected = try KokoroAneV3Arrays.float16Array(shape: shape, from: try capture.floats(name + ".bin"))
                XCTAssertEqual(KokoroAneV3Arrays.readFloats(array), KokoroAneV3Arrays.readFloats(expected), name)
            }
        }
    }

    /// exp / sin / inverse STFT on the fp32 PyTorch logits reproduces the reference audio.
    func testTailReproducesTheReferenceAudio() throws {
        for capture in try captures() {
            let frames = Fold.stage2Rate * capture.meta.xPreFrames + 1
            let logits = try capture.floats("ref_logits.bin")
            XCTAssertEqual(logits.count, Fold.harChannels * frames)
            let audio = Fold.tail(logits: logits, frames: frames)
            let reference = try capture.floats("ref_audio.bin")
            XCTAssertEqual(audio.count, reference.count, capture.name)
            XCTAssertEqual(audio.count, capture.meta.xPreFrames * Fold.samplesPerXPreFrame)
            let error = Self.rms(zip(audio, reference).map { $0 - $1 })
            XCTAssertLessThan(error, 1e-3, capture.name)
            XCTAssertGreaterThan(Self.snr(audio, reference), 80, capture.name)
        }
    }

    /// The compiled packages on the Neural Engine, fed by the Swift host, against the fp32 reference.
    func testPackagesReproduceTheReferenceAudio() throws {
        let captures = try captures()
        guard let packages = Self.packagesDirectory else { throw XCTSkip("No fold package directory") }
        let buckets = Fold.buckets(in: packages)
        try XCTSkipIf(buckets.isEmpty, "No fold packages in \(packages.path)")
        let generator = try Fold(directory: packages, buckets: buckets)
        for capture in captures where buckets.contains(capture.bucket) {
            let geometry = try XCTUnwrap(generator.geometry(for: capture.bucket))
            let frames = capture.meta.xPreFrames
            let xPre = Fold.unfold(
                try capture.floats("x_pre.bin"), channels: Fold.xPreChannels, rate: 1, extra: 0, geometry: geometry,
                total: frames)
            let har = Fold.unfold(
                try capture.floats("har.bin"), channels: Fold.harChannels, rate: Fold.stage2Rate,
                extra: Fold.stage2Extra, geometry: geometry, total: Fold.stage2Rate * frames + 1)
            let inputs = try Fold.inputs(
                features: try KokoroAneV3Arrays.float16Array(shape: [1, Fold.xPreChannels, frames], from: xPre),
                har: har, styleTimbre: try capture.floats("style_timbre.bin"), acousticFrames: frames / 2,
                geometry: geometry)
            let logits = try generator.predict(bucket: capture.bucket, inputs: inputs)
            XCTAssertEqual(logits.count, geometry.rows * Fold.harChannels * geometry.width2)
            let audio = Fold.audio(logits: logits, acousticFrames: frames / 2, geometry: geometry)
            let reference = try capture.floats("ref_audio.bin")
            XCTAssertEqual(audio.count, reference.count)
            let snr = Self.snr(audio, reference)
            XCTAssertGreaterThan(snr, 40, "\(capture.bucket)/\(capture.name) \(snr) dB")
            XCTAssertGreaterThan(Self.correlation(audio, reference), 0.9999, capture.name)
            XCTAssertEqual(20 * log10(Self.rms(audio) / Self.rms(reference)), 0, accuracy: 0.05, capture.name)
        }
    }

    // MARK: - Real model

    /// On the Metal-free routing the folded generator must speak like the base chain it replaces.
    func testFoldedRouteMatchesTheBaseChain() async throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_KOKORO_V3"] == "1",
            "Explicitly enable the bounded real-model integration check")
        let directory = ProcessInfo.processInfo.environment["KOKORO_V3_TEST_CACHE"].map { URL(fileURLWithPath: $0) }
        // The pinned packages come with the folded route's download.
        let root = try await KokoroAneV3Assets.ensure(
            variant: .english, directory: directory, fastVocoder: false, foldedGenerator: true)
        let packages = try XCTUnwrap(Fold.directory(v3Root: root), "folded generator disabled by the environment")
        XCTAssertTrue(
            Set(Fold.buckets(in: packages)).isSuperset(of: [120, 160, 200]),
            "the pinned fold packages in \(packages.path)")
        let folded = KokoroAneManager(directory: directory, computeUnits: .aneTailCpu, version: .v3)
        let base = KokoroAneManager(
            directory: directory, computeUnits: .aneTailCpu, version: .v3, foldedGenerator: false)
        for text in [
            "Your next meeting is the design review at four.",
            "The river was quiet that morning, and nobody spoke until the boats came in.",
            "The quick brown fox jumps over the lazy dog.",
        ] {
            let foldedResult = try await folded.synthesizeDetailed(text: text)
            let baseResult = try await base.synthesizeDetailed(text: text)
            XCTAssertTrue(foldedResult.usedFastVocoder, text)
            XCTAssertFalse(baseResult.usedFastVocoder, text)
            XCTAssertLessThanOrEqual(foldedResult.acousticFrames, 200, text)
            XCTAssertEqual(foldedResult.acousticFrames, baseResult.acousticFrames, text)
            XCTAssertEqual(foldedResult.samples.count, baseResult.samples.count, text)
            XCTAssertGreaterThan(foldedResult.timings.generator, 0, text)
            XCTAssertGreaterThan(foldedResult.timings.decoder, 0, text)
            XCTAssertGreaterThan(foldedResult.timings.nativeSource, 0, text)
            XCTAssertEqual(foldedResult.timings.vocoder, 0, text)
            XCTAssertEqual(foldedResult.timings.noise, 0, text)
            XCTAssertEqual(foldedResult.timings.tail, 0, text)
            XCTAssertGreaterThan(baseResult.timings.vocoder, 0, text)
            XCTAssertGreaterThan(Self.correlation(foldedResult.samples, baseResult.samples), 0.99, text)
            XCTAssertEqual(
                20 * log10(Self.rms(foldedResult.samples) / Self.rms(baseResult.samples)), 0, accuracy: 0.25, text)
        }
        await folded.cleanup()
        await base.cleanup()
    }

    /// With the 160 packages present, a 121-160-frame reply runs `KokoroDecoderPre_160` and
    /// `KokoroGeneratorFold_160` (both discovered on disk, the fold package through the placement gate)
    /// and speaks like the same request rendered through the 200 bucket.
    func testMiddleBucketMatchesTheWideBucket() async throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_KOKORO_V3"] == "1",
            "Explicitly enable the bounded real-model integration check")
        let directory = ProcessInfo.processInfo.environment["KOKORO_V3_TEST_CACHE"].map { URL(fileURLWithPath: $0) }
        let root = try await KokoroAneV3Assets.ensure(
            variant: .english, directory: directory, fastVocoder: false, foldedGenerator: true)
        let packages = try XCTUnwrap(Fold.directory(v3Root: root), "folded generator disabled by the environment")
        let decoders = root.appendingPathComponent("decoder", isDirectory: true)
        try XCTSkipUnless(
            Fold.buckets(in: packages).contains(160)
                && (KokoroAneV3Assets.isCompiledBundle(
                    at: decoders.appendingPathComponent("KokoroDecoderPre_160.mlmodelc"))
                    || FileManager.default.fileExists(
                        atPath: decoders.appendingPathComponent("KokoroDecoderPre_160.mlpackage").path)),
            "No 160 fold package and decoder in \(root.path)")
        // Real token ids from the English frontend, and the voice row that goes with them.
        let manager = KokoroAneManager(directory: directory, computeUnits: .aneTailCpu, version: .v3)
        let reference = try await manager.synthesizeDetailed(text: "Your next meeting is the design review at four.")
        await manager.cleanup()
        try XCTSkipUnless((121...160).contains(reference.acousticFrames), "\(reference.acousticFrames) frames")
        let voice = KokoroAneVariant.english.defaultVoice
        let pack = try KokoroAneVoicePack.load(
            from: try await KokoroAneV3Assets.ensureVoice(voice, variant: .english, root: root))
        let (styleS, styleTimbre) = pack.slice(for: KokoroAneVocab.phonemeLength(reference.phonemes))
        let style = styleTimbre + styleS
        // A decoder directory without the 160 bucket: the request then runs the 200 bucket, as before.
        let wideOnly = FileManager.default.temporaryDirectory.appendingPathComponent(
            "kokoro-decoder-wide-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: wideOnly, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: wideOnly) }
        for name in ["KokoroDecoderPre_120.mlmodelc", "KokoroDecoderPre_200.mlmodelc"] {
            try FileManager.default.createSymbolicLink(
                at: wideOnly.appendingPathComponent(name), withDestinationURL: decoders.appendingPathComponent(name))
        }
        func pipeline(decoderDirectory: URL) throws -> KokoroAneV3Pipeline {
            try KokoroAneV3Pipeline(
                baseDirectory: root.appendingPathComponent("base"), fastDirectory: root.appendingPathComponent("fast"),
                decoderDirectory: decoderDirectory, foldDirectory: packages, computeUnits: .aneTailCpu)
        }
        let middle = try pipeline(decoderDirectory: decoders)
        XCTAssertTrue(
            Set(middle.foldedBuckets).isSuperset(of: [120, 160, 200]), "every bucket with a decoder and a fold package")
        XCTAssertEqual(middle.loadedBuckets, [], "buckets load on first use")
        let wide = try pipeline(decoderDirectory: wideOnly)
        XCTAssertEqual(wide.foldedBuckets, [120, 200])
        // The smallest bucket on disk that holds the frames (140 with the seven pinned pairs, 160 with
        // the 120/160/200 of `7b391e2d`), against the 200 bucket.
        let narrowBucket = try XCTUnwrap(
            KokoroAneV3Pipeline.bucket(fitting: reference.acousticFrames, in: middle.foldedBuckets))
        XCTAssertLessThan(narrowBucket, 200)

        let narrowResult = try await middle.synthesize(inputIds: reference.inputIds, style: style)
        try XCTSkipIf(middle.foldedBuckets.isEmpty, "The compute plan refused the packages on this Neural Engine")
        let wideResult = try await wide.synthesize(inputIds: reference.inputIds, style: style)
        XCTAssertEqual(narrowResult.acousticFrames, reference.acousticFrames)
        XCTAssertEqual(wideResult.acousticFrames, reference.acousticFrames)
        XCTAssertTrue(narrowResult.usedFastVocoder)
        XCTAssertTrue(wideResult.usedFastVocoder)
        XCTAssertEqual(middle.loadedBuckets, [narrowBucket], "only the bucket the pass took is loaded")
        XCTAssertEqual(wide.loadedBuckets, [200])
        XCTAssertNotNil(
            narrowResult.stageMilliseconds["Decoder_\(narrowBucket)"], "the \(narrowBucket) bucket serves the frames")
        XCTAssertNil(narrowResult.stageMilliseconds["Decoder_200"])
        XCTAssertNotNil(wideResult.stageMilliseconds["Decoder_200"], "without a narrower decoder the 200 bucket does")
        XCTAssertNil(wideResult.stageMilliseconds["Decoder_\(narrowBucket)"])
        XCTAssertGreaterThan(narrowResult.stageMilliseconds["BucketLoad", default: 0], 0, "the first pass loaded it")
        let again = try await middle.synthesize(inputIds: reference.inputIds, style: style)
        XCTAssertNil(again.stageMilliseconds["BucketLoad"], "the second pass found it loaded")
        XCTAssertEqual(narrowResult.samples.count, wideResult.samples.count)
        XCTAssertGreaterThan(Self.correlation(narrowResult.samples, wideResult.samples), 0.99)
        XCTAssertEqual(
            20 * log10(Self.rms(narrowResult.samples) / Self.rms(wideResult.samples)), 0, accuracy: 0.25)
        print(
            "\(narrowBucket) bucket: \(reference.acousticFrames) frames, correlation "
                + "\(String(format: "%.5f", Self.correlation(narrowResult.samples, wideResult.samples))) with the 200 "
                + "bucket; generator \(String(format: "%.1f", narrowResult.stageMilliseconds["FoldedGenerator", default: 0])) "
                + "vs \(String(format: "%.1f", wideResult.stageMilliseconds["FoldedGenerator", default: 0])) ms")
    }

    /// A folded predict that throws disables the folded generator for the pipeline's life. That request
    /// and every later one come out of the base Noise/Vocoder/Tail chain, sample for sample what a
    /// pipeline without the packages produces, and report `usedFastVocoder` false.
    func testThrownFoldedPredictFallsBackToTheBaseChain() async throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_KOKORO_V3"] == "1",
            "Explicitly enable the bounded real-model integration check")
        let directory = ProcessInfo.processInfo.environment["KOKORO_V3_TEST_CACHE"].map { URL(fileURLWithPath: $0) }
        let root = try await KokoroAneV3Assets.ensure(
            variant: .english, directory: directory, fastVocoder: false, foldedGenerator: true)
        let packages = try XCTUnwrap(Fold.directory(v3Root: root), "folded generator disabled by the environment")
        try XCTSkipIf(Fold.buckets(in: packages).isEmpty, "No fold packages in \(packages.path)")
        // Real token ids from the English frontend, and the voice row that goes with them.
        let manager = KokoroAneManager(
            directory: directory, computeUnits: .aneTailCpu, version: .v3, foldedGenerator: false)
        let reference = try await manager.synthesizeDetailed(text: "Your next meeting is the design review at four.")
        await manager.cleanup()
        let voice = KokoroAneVariant.english.defaultVoice
        let pack = try KokoroAneVoicePack.load(
            from: try await KokoroAneV3Assets.ensureVoice(voice, variant: .english, root: root))
        let (styleS, styleTimbre) = pack.slice(for: KokoroAneVocab.phonemeLength(reference.phonemes))
        let style = styleTimbre + styleS
        func pipeline(folded: Bool) throws -> KokoroAneV3Pipeline {
            try KokoroAneV3Pipeline(
                baseDirectory: root.appendingPathComponent("base"), fastDirectory: root.appendingPathComponent("fast"),
                decoderDirectory: root.appendingPathComponent("decoder"), foldDirectory: folded ? packages : nil,
                computeUnits: .aneTailCpu)
        }
        let base = try pipeline(folded: false)
        XCTAssertEqual(base.foldedBuckets, [])
        XCTAssertFalse(base.isFoldedGeneratorActive)
        let expected = try await base.synthesize(inputIds: reference.inputIds, style: style)
        XCTAssertFalse(expected.usedFastVocoder)
        XCTAssertEqual(expected.acousticFrames, reference.acousticFrames)

        let folded = try pipeline(folded: true)
        XCTAssertTrue(folded.isFoldedGeneratorActive)
        let healthy = try await folded.synthesize(inputIds: reference.inputIds, style: style)
        try XCTSkipIf(folded.foldedBuckets.isEmpty, "The compute plan refused the packages on this Neural Engine")
        XCTAssertTrue(healthy.usedFastVocoder)
        XCTAssertGreaterThan(healthy.stageMilliseconds["FoldedGenerator", default: 0], 0)
        XCTAssertEqual(healthy.samples.count, expected.samples.count)
        XCTAssertGreaterThan(Self.correlation(healthy.samples, expected.samples), 0.99)

        folded.failNextFoldedPredict()
        let fallback = try await folded.synthesize(inputIds: reference.inputIds, style: style)
        XCTAssertFalse(fallback.usedFastVocoder)
        XCTAssertEqual(fallback.samples, expected.samples, "the failed request is the base chain's output")
        XCTAssertFalse(folded.isFoldedGeneratorActive)
        XCTAssertEqual(folded.foldedBuckets, [])
        XCTAssertNil(fallback.stageMilliseconds["FoldedGenerator"])
        XCTAssertNil(fallback.stageMilliseconds["FoldedTail"])
        for stage in ["Noise", "Vocoder", "Tail"] {
            XCTAssertGreaterThan(fallback.stageMilliseconds[stage, default: 0], 0, stage)
        }
        XCTAssertTrue(
            fallback.stageMilliseconds.keys.contains { $0.hasPrefix("Decoder_") },
            "the decoder ran before the predict failed")

        // Disabled for good: later requests skip the decoder and native source too.
        let later = try await folded.synthesize(inputIds: reference.inputIds, style: style)
        XCTAssertFalse(later.usedFastVocoder)
        XCTAssertEqual(later.samples, expected.samples)
        XCTAssertFalse(folded.isFoldedGeneratorActive)
        let skipped = later.stageMilliseconds.keys.filter {
            $0.hasPrefix("Decoder_") || $0.hasPrefix("Folded") || $0 == "NativeSource"
        }
        XCTAssertEqual(skipped, [])
        for stage in ["Noise", "Vocoder", "Tail"] {
            XCTAssertGreaterThan(later.stageMilliseconds[stage, default: 0], 0, stage)
        }
    }
}
