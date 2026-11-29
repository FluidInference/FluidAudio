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
        XCTAssertEqual(Fold.spaceToDepthTotal(15605), 15618)
        XCTAssertEqual(Fold.spaceToDepthTotal(13205), 13218)
        XCTAssertNil(Fold.Geometry.forBucket(0))
        XCTAssertEqual(wide.rowStart(0), -10)
        XCTAssertEqual(wide.rowStart(1), 190)
        XCTAssertEqual([-3, 0, 199, 200, 1000].map(wide.owner(ofFrame:)), [0, 0, 0, 1, 1])
        XCTAssertLessThanOrEqual(narrow.width2, Fold.aneAxisLimit)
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
    func testFoldedRouteSelectsTheDecoderAssets() throws {
        for path in ["decoder/KokoroDecoderPre_120.mlpackage/Manifest.json", "fast/native-source.json"] {
            XCTAssertTrue(KokoroAneV3Assets.isDecoderFile(path), path)
            XCTAssertFalse(KokoroAneV3Assets.isSourceGeneratorFile(path), path)
        }
        XCTAssertTrue(KokoroAneV3Assets.isSourceGeneratorFile("fast/KokoroSourceGenerator.mlpackage/Manifest.json"))
        XCTAssertFalse(KokoroAneV3Assets.isDecoderFile("fast/KokoroSourceGenerator.mlpackage/Manifest.json"))
        let packages = [
            "fast/KokoroAlbert_32", "fast/KokoroAlbert_64", "fast/KokoroSourceGenerator",
            "decoder/KokoroDecoderPre_120", "decoder/KokoroDecoderPre_200",
        ]
        let files = (packages.map { $0 + ".mlpackage/Manifest.json" } + ["fast/native-source.json", "vocab.json"])
            .map { ["path": $0, "bytes": 1, "sha256": String(repeating: "0", count: 64)] as [String: Any] }
        let json = try JSONSerialization.data(withJSONObject: [
            "schema_version": 1, "language": "en",
            "base": [
                "repo_id": KokoroAneV3Assets.repository, "revision": KokoroAneV3Assets.baseRevision, "directory": "ANE",
                "models": Array(KokoroAneV3Assets.originalBaseModels),
            ] as [String: Any],
            "files": files,
        ])
        let manifest = try JSONDecoder().decode(KokoroAneV3Assets.Manifest.self, from: json)
        func paths(fastVocoder: Bool, foldedGenerator: Bool) throws -> Set<String> {
            let files = try KokoroAneV3Assets.selectedFiles(
                manifest, fastVocoder: fastVocoder, foldedGenerator: foldedGenerator)
            return Set(files.map(\.path))
        }
        let all = try paths(fastVocoder: true, foldedGenerator: false)
        XCTAssertEqual(all.count, files.count)
        XCTAssertEqual(try paths(fastVocoder: true, foldedGenerator: true), all)
        let folded = try paths(fastVocoder: false, foldedGenerator: true)
        XCTAssertEqual(all.subtracting(folded), ["fast/KokoroSourceGenerator.mlpackage/Manifest.json"])
        let base = try paths(fastVocoder: false, foldedGenerator: false)
        XCTAssertEqual(
            all.subtracting(base),
            [
                "fast/KokoroSourceGenerator.mlpackage/Manifest.json", "fast/native-source.json",
                "decoder/KokoroDecoderPre_120.mlpackage/Manifest.json",
                "decoder/KokoroDecoderPre_200.mlpackage/Manifest.json",
            ])
    }

    /// The GPU route keeps the SourceGenerator whatever is on disk; the folded route needs a
    /// Metal-free tail and at least one package.
    func testFoldedRouteNeedsAMetalFreeTailAndPackages() throws {
        let empty = FileManager.default.temporaryDirectory.appendingPathComponent(
            "kokoro-fold-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: empty) }
        XCTAssertEqual(Fold.buckets(in: empty), [])
        XCTAssertEqual(Fold.buckets(in: empty.appendingPathComponent("missing")), [])
        XCTAssertFalse(KokoroAneV3Pipeline.usesFoldedGenerator(.aneTailCpu, foldDirectory: nil))
        XCTAssertFalse(KokoroAneV3Pipeline.usesFoldedGenerator(.aneTailCpu, foldDirectory: empty))
        let root = URL(fileURLWithPath: "/models/en", isDirectory: true)
        XCTAssertNil(Fold.directory(v3Root: root, enabled: false))
        // The packages hold the v1.0 generator; Mandarin runs v1.1-zh.
        XCTAssertNil(Fold.directory(v3Root: root, variant: .mandarin))
        if Fold.isEnabledByEnvironment {
            for variant in [KokoroAneVariant.english, .japanese, .spanish, .french] {
                XCTAssertNotNil(Fold.directory(v3Root: root, variant: variant), variant.rawValue)
            }
        }
        if ProcessInfo.processInfo.environment[Fold.directoryEnvironmentKey] == nil, Fold.isEnabledByEnvironment {
            XCTAssertEqual(Fold.directory(v3Root: root)?.path, "/models/en/fold")
        }
        guard let packages = Self.packagesDirectory, !Fold.buckets(in: packages).isEmpty else { return }
        XCTAssertTrue(KokoroAneV3Pipeline.usesFoldedGenerator(.aneTailCpu, foldDirectory: packages))
        XCTAssertFalse(KokoroAneV3Pipeline.usesFoldedGenerator(.aneTailGpu, foldDirectory: packages))
        var cpuStages = KokoroAneComputeUnits.aneTailCpu
        cpuStages.postAlbert = .cpuOnly
        XCTAssertTrue(KokoroAneV3Pipeline.usesFoldedGenerator(cpuStages, foldDirectory: packages))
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
        let root = try KokoroAneV3Assets.cacheDirectory(variant: .english, directory: directory)
        let packages = try XCTUnwrap(Fold.directory(v3Root: root), "folded generator disabled by the environment")
        try XCTSkipIf(Fold.buckets(in: packages).isEmpty, "No fold packages in \(packages.path)")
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
}
