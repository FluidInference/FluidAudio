import Foundation
import XCTest

@testable import FluidAudio

final class KokoroAneV3Tests: XCTestCase {
    func testCacheSeparatesLanguageAndPinnedRelease() throws {
        let directory = URL(fileURLWithPath: "/tmp/kokoro-v3-test")
        let english = try KokoroAneV3Assets.cacheDirectory(variant: .english, directory: directory)
        let japanese = try KokoroAneV3Assets.cacheDirectory(variant: .japanese, directory: directory)
        let mandarin = try KokoroAneV3Assets.cacheDirectory(variant: .mandarin, directory: directory)
        XCTAssertEqual(Set([english, japanese, mandarin]).count, 3)
        XCTAssertTrue(english.path.contains(KokoroAneV3Assets.revision))
        XCTAssertEqual(KokoroAneV3Assets.prefix(.english), "ANE-v3")
        XCTAssertEqual(KokoroAneV3Assets.prefix(.japanese), "ANE-v3/ja")
        XCTAssertEqual(KokoroAneV3Assets.prefix(.mandarin), "ANE-v3/zh")
        XCTAssertEqual(KokoroAneModelStore().version, .legacy)
        XCTAssertEqual(KokoroAneModelStore(version: .v3).version, .v3)
    }

    /// HF `8707eee7` adds the 100/140/180/240 decoder and fold pairs to `7b391e2d` (which added the 128-token
    /// Albert, the 160-frame decoder and the 120/160/200 fold packages to `6c0750dd`) in the English manifest
    /// alone; the Japanese and Mandarin manifests are the `6c0750dd` files.
    func testPinnedReleaseExtendsTheEarlierOnes() {
        XCTAssertEqual(KokoroAneV3Assets.revision, "8707eee7982d47e7d8010b20af482dff78ef3ca4")
        XCTAssertEqual(
            KokoroAneV3Assets.earlierRevisions,
            ["7b391e2db8bb430c1932089b62d6ac4ef4f2ae89", "6c0750dd02ef9d981fb82f147d784a3f171755ee"])
        XCTAssertEqual(
            KokoroAneV3Assets.manifestHash(.english), "8c832ff9daa04c638ec32e39a3edf795612a63e13ff102181e69a918a2551367"
        )
        for shared in [KokoroAneVariant.spanish, .french] {
            XCTAssertEqual(KokoroAneV3Assets.manifestHash(shared), KokoroAneV3Assets.manifestHash(.english))
        }
        XCTAssertEqual(
            KokoroAneV3Assets.manifestHash(.japanese),
            "588ef27b57d604b66f4b45a13f1ec2d03f42dbf2df64bae09574c586bf3a58db")
        XCTAssertEqual(
            KokoroAneV3Assets.manifestHash(.mandarin),
            "b27d67089f99d4de1d965d349a619c04d08acf1a16e917223864ae479c0f9702")
        let english = KokoroAneV3Assets.requiredPackages(language: "en")
        let shared = KokoroAneV3Assets.requiredPackages(language: "ja")
        XCTAssertEqual(KokoroAneV3Assets.requiredPackages(language: "zh"), shared)
        XCTAssertEqual(shared.count, 5)
        XCTAssertEqual(KokoroAneV3Assets.bucketPairs, [100, 120, 140, 160, 180, 200, 240])
        XCTAssertEqual(
            Set(english).subtracting(shared),
            Set(
                ["fast/KokoroAlbert_128"] + [100, 140, 160, 180, 240].map { "decoder/KokoroDecoderPre_\($0)" }
                    + KokoroAneV3Assets.foldPackages))
        XCTAssertEqual(english.count, Set(english).count, "no package is required twice")
        XCTAssertEqual(
            KokoroAneV3Assets.foldPackages.map { Int($0.dropFirst("fold/KokoroGeneratorFold_".count)) },
            KokoroAneV3Assets.bucketPairs)
        // Every pinned pair has both halves required, and the English manifest does pin them.
        for bucket in KokoroAneV3Assets.bucketPairs {
            XCTAssertTrue(english.contains("decoder/KokoroDecoderPre_\(bucket)"), "\(bucket)")
            XCTAssertTrue(english.contains("fold/KokoroGeneratorFold_\(bucket)"), "\(bucket)")
        }
    }

    /// A cache from the earlier release is renamed to the new revision once, every language at a time,
    /// instead of being fetched again; never over an existing new root, and nothing else is touched.
    func testAdoptsTheEarlierReleaseCacheByRename() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "kokoro-v3-adopt-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let releases = try KokoroAneV3Assets.releasesDirectory(directory: directory)
        XCTAssertEqual(releases.path, directory.appendingPathComponent("kokoro-82m-coreml/ANE-v3").path)
        let earlier = releases.appendingPathComponent(KokoroAneV3Assets.earlierRevisions[0], isDirectory: true)
        let current = releases.appendingPathComponent(KokoroAneV3Assets.revision, isDirectory: true)
        func write(_ text: String, to url: URL) throws {
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(text.utf8).write(to: url)
        }
        func exists(_ url: URL) -> Bool { FileManager.default.fileExists(atPath: url.path) }
        // Nothing on disk: nothing to adopt, nothing created.
        XCTAssertNil(try KokoroAneV3Assets.adoptEarlierRelease(directory: directory))
        XCTAssertFalse(exists(releases))
        // The earlier root moves whole, with every language in it.
        try write("en manifest", to: earlier.appendingPathComponent("en/manifest.json"))
        try write("ja albert", to: earlier.appendingPathComponent("ja/fast/KokoroAlbert_32.mlmodelc/coremldata.bin"))
        XCTAssertEqual(
            try KokoroAneV3Assets.adoptEarlierRelease(directory: directory), KokoroAneV3Assets.earlierRevisions[0])
        XCTAssertFalse(exists(earlier))
        XCTAssertEqual(
            try Data(contentsOf: current.appendingPathComponent("en/manifest.json")), Data("en manifest".utf8))
        XCTAssertTrue(
            KokoroAneV3Assets.isCompiledBundle(at: current.appendingPathComponent("ja/fast/KokoroAlbert_32.mlmodelc")))
        XCTAssertEqual(
            try KokoroAneV3Assets.cacheDirectory(variant: .english, directory: directory).path,
            current.appendingPathComponent("en").path)
        // Idempotent, and an earlier root that reappears next to the new one is left alone.
        XCTAssertNil(try KokoroAneV3Assets.adoptEarlierRelease(directory: directory))
        try write("zh", to: earlier.appendingPathComponent("zh/manifest.json"))
        XCTAssertNil(try KokoroAneV3Assets.adoptEarlierRelease(directory: directory))
        XCTAssertTrue(exists(earlier.appendingPathComponent("zh/manifest.json")))
        XCTAssertFalse(exists(current.appendingPathComponent("zh")))
        // A plain file where the earlier root would be is not a cache.
        try FileManager.default.removeItem(at: current)
        try FileManager.default.removeItem(at: earlier)
        try write("stray", to: earlier)
        XCTAssertNil(try KokoroAneV3Assets.adoptEarlierRelease(directory: directory))
        XCTAssertFalse(exists(current))
    }

    /// A cache two releases old (`6c0750dd`, before the first fold packages) moves straight to the pinned
    /// root, and when more than one earlier root is on disk the newest one is adopted and the rest left alone.
    func testAdoptsTheNewestEarlierReleaseAcrossTheChain() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "kokoro-v3-adopt-chain-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let releases = try KokoroAneV3Assets.releasesDirectory(directory: directory)
        let current = releases.appendingPathComponent(KokoroAneV3Assets.revision, isDirectory: true)
        let earlier = KokoroAneV3Assets.earlierRevisions.map { releases.appendingPathComponent($0, isDirectory: true) }
        XCTAssertEqual(earlier.count, 2)
        func write(_ text: String, to url: URL) throws {
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(text.utf8).write(to: url)
        }
        func exists(_ url: URL) -> Bool { FileManager.default.fileExists(atPath: url.path) }
        // Oldest release alone: renamed directly to the pinned revision, skipping the one in between.
        try write(
            "oldest", to: earlier[1].appendingPathComponent("en/fold/KokoroGeneratorFold_120.mlmodelc/coremldata.bin"))
        XCTAssertEqual(
            try KokoroAneV3Assets.adoptEarlierRelease(directory: directory), KokoroAneV3Assets.earlierRevisions[1])
        XCTAssertFalse(exists(earlier[1]))
        XCTAssertFalse(exists(earlier[0]))
        XCTAssertTrue(
            KokoroAneV3Assets.isCompiledBundle(
                at: current.appendingPathComponent("en/fold/KokoroGeneratorFold_120.mlmodelc")))
        // Both earlier releases on disk: the newest wins, the oldest is left where it is.
        try FileManager.default.removeItem(at: current)
        try write("newer", to: earlier[0].appendingPathComponent("en/manifest.json"))
        try write("oldest", to: earlier[1].appendingPathComponent("en/manifest.json"))
        XCTAssertEqual(
            try KokoroAneV3Assets.adoptEarlierRelease(directory: directory), KokoroAneV3Assets.earlierRevisions[0])
        XCTAssertEqual(try Data(contentsOf: current.appendingPathComponent("en/manifest.json")), Data("newer".utf8))
        XCTAssertFalse(exists(earlier[0]))
        XCTAssertEqual(try Data(contentsOf: earlier[1].appendingPathComponent("en/manifest.json")), Data("oldest".utf8))
        XCTAssertNil(try KokoroAneV3Assets.adoptEarlierRelease(directory: directory))
    }

    func testRejectsUnsafeManifestPathsAndWrongLanguageVoices() throws {
        for path in ["../weights", "/tmp/file", "fast/../../file", "fast//file", "a%2fb", "a?query", "a\\b"] {
            XCTAssertThrowsError(try KokoroAneV3Assets.validatePath(path))
        }
        XCTAssertNoThrow(try KokoroAneV3Assets.validatePath("fast/KokoroAlbert_32.mlpackage/Manifest.json"))
        XCTAssertNoThrow(try KokoroAneV3Assets.validateVoice("af_bella", variant: .english))
        XCTAssertNoThrow(try KokoroAneV3Assets.validateVoice("jm_kumo", variant: .japanese))
        XCTAssertNoThrow(try KokoroAneV3Assets.validateVoice("zm_010", variant: .mandarin))
        XCTAssertThrowsError(try KokoroAneV3Assets.validateVoice("zf_001", variant: .japanese))
        XCTAssertThrowsError(try KokoroAneV3Assets.validateVoice("af_heart/../../", variant: .english))
        XCTAssertThrowsError(try KokoroAneV3Assets.decodeVoiceRows(Data("{}".utf8)))
    }

    // #1155, #1172: v3 takes a custom routing, and the fast vocoder follows its tail.
    func testCustomRoutingKeepsFastVocoderTiedToTheTail() {
        var cpuStages = KokoroAneComputeUnits.aneTailGpu
        cpuStages.postAlbert = .cpuOnly
        cpuStages.alignment = .cpuOnly
        XCTAssertTrue(KokoroAneV3Pipeline.usesFastVocoder(cpuStages))
        XCTAssertFalse(KokoroAneV3Pipeline.usesFastVocoder(.cpuOnly))
    }

    func testRejectsGpuProsodyBeforeDownloading() async throws {
        // Prosody's RNN aborts the process on the GPU (`GPURNNOps.mm: JIT not supported`).
        var allProsody = KokoroAneComputeUnits.default
        allProsody.prosody = .all
        for units in [KokoroAneComputeUnits.cpuAndGpu, allProsody] {
            let store = KokoroAneModelStore(computeUnits: units, version: .v3)
            do {
                try await store.loadIfNeeded()
                XCTFail("GPU Prosody routing was not rejected")
            } catch {
                XCTAssertTrue(error.localizedDescription.contains("Prosody"))
            }
            let loaded = await store.isLoaded
            XCTAssertFalse(loaded)
        }
    }

    // #1135: the fp32 `KokoroVocoder_v2` was published after the base checkpoint was pinned, so v3
    // takes the compiled bundle from its own immutable revision, next to the other base stages,
    // for the English (`ANE`, shared by ja/es/fr) and Mandarin (`ANE-zh`) directories alike.
    func testFp32VocoderComesFromItsOwnPinnedRevision() throws {
        XCTAssertNotEqual(KokoroAneV3Assets.vocoderFloat32Revision, KokoroAneV3Assets.baseRevision)
        XCTAssertEqual(KokoroAneV3Assets.vocoderFloat32Revision.count, 40)
        for (directory, manifest) in [("ANE", "en"), ("ANE-zh", "zh")] {
            let json = """
                {"schema_version": 1, "language": "\(manifest)", "files": [],
                 "base": {"repo_id": "\(KokoroAneV3Assets.repository)", "revision": "\(KokoroAneV3Assets.baseRevision)",
                          "directory": "\(directory)", "models": \(Array(KokoroAneV3Assets.originalBaseModels))}}
                """
            let decoded = try JSONDecoder().decode(KokoroAneV3Assets.Manifest.self, from: Data(json.utf8))
            let prefix = KokoroAneV3Assets.vocoderFloat32Prefix(decoded)
            XCTAssertEqual(prefix, "\(directory)/KokoroVocoder_v2.mlmodelc/")
            XCTAssertTrue(prefix.hasSuffix(".mlmodelc/"), "published compiled bundle, like Prosody_v2 and Tail_v2")
            // Not part of the base listing: it is only fetched when the resolved precision is fp32.
            XCTAssertFalse(KokoroAneV3Assets.basePackagePrefixes(decoded).contains(prefix))
            XCTAssertTrue(
                KokoroAneV3Assets.basePackagePrefixes(decoded).contains("\(directory)/KokoroVocoder.mlpackage/"))
        }
    }

    // #1103: a Metal-free routing (the OS 27 default) skips the fast vocoder,
    // whose SourceGenerator only pays off on the GPU, and never fetches its assets.
    // The fold packages belong to the Metal-free route alone: the GPU route never fetches them.
    func testMetalFreeRoutingSkipsFastVocoderAndItsAssets() {
        XCTAssertTrue(KokoroAneV3Pipeline.usesFastVocoder(.aneTailGpu))
        XCTAssertFalse(KokoroAneV3Pipeline.usesFastVocoder(.aneTailCpu))
        for path in [
            "decoder/KokoroDecoderPre_120.mlpackage/Manifest.json",
            "fast/KokoroSourceGenerator.mlpackage/Manifest.json", "fast/native-source.json",
        ] {
            XCTAssertTrue(KokoroAneV3Assets.isFastVocoderFile(path), path)
            XCTAssertFalse(KokoroAneV3Assets.isFoldedGeneratorFile(path), path)
        }
        for path in [
            "fast/KokoroAlbert_32.mlpackage/Manifest.json", "vocab.json", "af_heart.bin",
            "fold/KokoroGeneratorFold_120.mlpackage/Manifest.json",
        ] {
            XCTAssertFalse(KokoroAneV3Assets.isFastVocoderFile(path), path)
        }
        for path in [
            "fold/KokoroGeneratorFold_120.mlpackage/Manifest.json",
            "fold/KokoroGeneratorFold_160.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
        ] {
            XCTAssertTrue(KokoroAneV3Assets.isFoldedGeneratorFile(path), path)
            XCTAssertFalse(KokoroAneV3Assets.isDecoderFile(path), path)
        }
    }

    func testIntegrityRejectsChangedOrTruncatedContent() {
        // Standard SHA-256 test vector, independent of the implementation.
        let file = KokoroAneV3Assets.File(
            path: "manifest.json", bytes: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        XCTAssertTrue(KokoroAneV3Assets.matches(Data("abc".utf8), file: file))
        XCTAssertFalse(KokoroAneV3Assets.matches(Data("abd".utf8), file: file))
        XCTAssertFalse(KokoroAneV3Assets.matches(Data("ab".utf8), file: file))
    }

    func testCompiledBundleMapsSourcePackageFiles() throws {
        // #1043: ensure() skips a source-package file once the pipeline has
        // compiled its sibling .mlmodelc. Pure path mapping; the gated
        // real-model test covers the filesystem behavior end to end.
        let root = URL(fileURLWithPath: "/models/en", isDirectory: true)
        func bundle(_ path: String) -> String? {
            KokoroAneV3Assets.compiledBundleURL(forSourceFile: path, root: root)?.path
        }
        XCTAssertEqual(
            bundle("fast/KokoroAlbert_32.mlpackage/Manifest.json"), "/models/en/fast/KokoroAlbert_32.mlmodelc")
        XCTAssertEqual(
            bundle("fast/KokoroAlbert_32.mlpackage/Data/com.apple.CoreML/weights/weight.bin"),
            "/models/en/fast/KokoroAlbert_32.mlmodelc")
        XCTAssertEqual(
            bundle("decoder/KokoroDecoderPre_120.mlpackage/Manifest.json"),
            "/models/en/decoder/KokoroDecoderPre_120.mlmodelc")
        XCTAssertEqual(
            bundle("base/KokoroAlbert.mlpackage/Data/com.apple.CoreML/model.mlmodel"),
            "/models/en/base/KokoroAlbert.mlmodelc")
        // Loose assets and the published compiled bundles have no source
        // package, so they are always verified.
        for path in [
            "vocab.json", "af_heart.bin", "fast/native-source.json",
            "base/KokoroProsody_v2.mlmodelc/model.mil", "base/KokoroTail_v2.mlmodelc/weights/weight.bin",
            "base/KokoroVocoder_v2.mlmodelc/coremldata.bin",
        ] {
            XCTAssertNil(bundle(path), path)
            XCTAssertFalse(KokoroAneV3Assets.hasCompiledBundle(forSourceFile: path, root: root), path)
        }
        // No bundle on disk: the source is still checked.
        XCTAssertFalse(
            KokoroAneV3Assets.isCompiledBundle(at: root.appendingPathComponent("fast/KokoroAlbert_32.mlmodelc")))
        XCTAssertFalse(
            KokoroAneV3Assets.hasCompiledBundle(
                forSourceFile: "fast/KokoroAlbert_32.mlpackage/Manifest.json", root: root))
    }

    /// Spanish and French run on the English assets, as in the legacy chain, with their own voices.
    func testSpanishAndFrenchShareTheEnglishAssets() throws {
        let directory = FileManager.default.temporaryDirectory
        let english = try KokoroAneV3Assets.cacheDirectory(variant: .english, directory: directory)
        for variant in [KokoroAneVariant.spanish, .french] {
            XCTAssertEqual(KokoroAneV3Assets.assetVariant(variant), .english)
            XCTAssertEqual(try KokoroAneV3Assets.cacheDirectory(variant: variant, directory: directory), english)
        }
        for variant in KokoroAneVariant.allCases {
            XCTAssertNoThrow(try KokoroAneV3Assets.validateVoice(variant.defaultVoice, variant: variant))
        }
        XCTAssertNoThrow(try KokoroAneV3Assets.validateVoice("em_santa", variant: .spanish))
        XCTAssertThrowsError(try KokoroAneV3Assets.validateVoice("af_heart", variant: .spanish))
        XCTAssertThrowsError(try KokoroAneV3Assets.validateVoice("ef_dora", variant: .french))
    }

    func testChunkTimingAccumulatesAllV3Stages() {
        var total = KokoroAneStageTimings()
        var first = KokoroAneStageTimings()
        first.albert = 1
        first.nativeSource = 2
        first.decoder = 3
        first.generator = 4
        var second = KokoroAneStageTimings()
        second.vocoder = 5
        second.tail = 6
        total.add(first)
        total.add(second)
        XCTAssertEqual(total.totalMs, 21)
        XCTAssertEqual(total.generator, 4)
        XCTAssertEqual(total.vocoder, 5)
    }

    /// Locally compiled stages under `fast/`, `decoder/` and `base/` that have
    /// (or had) a source package; the published compiled bundles are excluded.
    private func compiledStagesWithSource(under root: URL) throws -> [URL] {
        var bundles: [URL] = []
        for folder in ["fast", "decoder", "base"] {
            let directory = root.appendingPathComponent(folder)
            guard FileManager.default.fileExists(atPath: directory.path) else { continue }
            bundles += try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
                .filter {
                    $0.pathExtension == "mlmodelc" && KokoroAneV3Assets.isCompiledBundle(at: $0)
                        && !["KokoroProsody_v2", "KokoroTail_v2", "KokoroVocoder_v2"].contains(
                            $0.deletingPathExtension().lastPathComponent)
                }
        }
        return bundles
    }

    private func sourcePackage(for compiled: URL) -> URL {
        compiled.deletingPathExtension().appendingPathExtension("mlpackage")
    }

    func testRealSDKInputsAndFallbacks() async throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_KOKORO_V3"] == "1",
            "Explicitly enable the bounded real-model integration check")
        let directory = ProcessInfo.processInfo.environment["KOKORO_V3_TEST_CACHE"].map { URL(fileURLWithPath: $0) }
        let english = KokoroAneManager(directory: directory, computeUnits: Self.routing, version: .v3)
        let hello = "həlˈoʊ wˈɜːld"
        let fox = "ðə kwɪk bɹaʊn fɑːks dʒʌmps oʊvɚ ðə leɪzi dɑːɡ."
        var parts: [KokoroAneSynthesisResult] = []
        // Uses the SDK's downloader, source-package compilation, vocab and voice indexing. Three foxes
        // (~140 phonemes, ~345 frames) are above every decoder bucket on disk, the pinned 240 included.
        let foxes = [fox, fox, fox].joined(separator: " ")
        for (phonemes, speed, fast) in [(hello, Float(1), true), (fox, 1, true), (fox, 0.7, true), (foxes, 1, false)] {
            let result = try await english.synthesizeFromPhonemesDetailed(phonemes, speed: speed)
            try check(result, fast: fast)
            parts.append(result)
        }
        let joined = KokoroAneSynthesisResult.concatenating(parts)
        XCTAssertFalse(joined.usedFastVocoder)
        XCTAssertEqual(joined.predictedDurations, parts.flatMap(\.predictedDurations))
        XCTAssertEqual(joined.timings.totalMs, parts.reduce(0) { $0 + $1.timings.totalMs }, accuracy: 0.0001)
        let alternate = try await english.synthesizeFromPhonemesDetailed(hello, voice: "af_bella")
        try check(alternate, fast: true)
        // Repair a corrupted asset without replacing valid locally compiled models.
        let root = try KokoroAneV3Assets.cacheDirectory(variant: .english, directory: directory)
        let vocabURL = root.appendingPathComponent("vocab.json")
        let vocabData = try Data(contentsOf: vocabURL)
        defer { try? vocabData.write(to: vocabURL, options: .atomic) }
        try Data("{}".utf8).write(to: vocabURL, options: .atomic)
        let voiceURL = try await KokoroAneV3Assets.ensureVoice("af_bella", variant: .english, root: root)
        let voiceData = try Data(contentsOf: voiceURL)
        defer { try? voiceData.write(to: voiceURL, options: .atomic) }
        try voiceData.prefix(128).write(to: voiceURL, options: .atomic)
        let repaired = try await KokoroAneV3Assets.ensureVoice("af_bella", variant: .english, root: root)
        XCTAssertEqual(try Data(contentsOf: repaired), voiceData)
        await english.cleanup()
        let reloaded = try await english.synthesizeFromPhonemesDetailed(hello)
        try check(reloaded, fast: true)
        XCTAssertEqual(try Data(contentsOf: vocabURL), vocabData)
        // #1043: with every stage compiled, the .mlpackage sources are dead
        // weight. Deleting them must not trigger a re-download on the next
        // load, and synthesis must keep running from the compiled bundles.
        // Idempotent: on a cache that was already stripped, this only checks
        // that nothing comes back.
        await english.cleanup()
        let compiledStages = try compiledStagesWithSource(under: root)
        XCTAssertFalse(compiledStages.isEmpty)
        for bundle in compiledStages {
            try? FileManager.default.removeItem(at: sourcePackage(for: bundle))
        }
        let afterRemoval = try await english.synthesizeFromPhonemesDetailed(hello)
        try check(afterRemoval, fast: true)
        for bundle in compiledStages {
            XCTAssertFalse(
                FileManager.default.fileExists(atPath: sourcePackage(for: bundle).path),
                "\(bundle.lastPathComponent) source was re-downloaded although the compiled bundle exists")
        }
        // Recovery with the source gone: a compiled bundle that no longer
        // loads is dropped, the load fails once, and the next load re-fetches
        // and recompiles that stage's source.
        await english.cleanup()
        let damaged = root.appendingPathComponent("fast/KokoroAlbert_32.mlmodelc")
        XCTAssertTrue(KokoroAneV3Assets.isCompiledBundle(at: damaged))
        try Data("x".utf8).write(to: damaged.appendingPathComponent("coremldata.bin"), options: .atomic)
        do {
            _ = try await english.synthesizeFromPhonemesDetailed(hello)
            XCTFail("Expected the damaged compiled bundle to fail to load")
        } catch {
            XCTAssertFalse(FileManager.default.fileExists(atPath: damaged.path), "damaged bundle must be dropped")
        }
        let recovered = try await english.synthesizeFromPhonemesDetailed(hello)
        try check(recovered, fast: true)
        XCTAssertTrue(KokoroAneV3Assets.isCompiledBundle(at: damaged))
        XCTAssertTrue(FileManager.default.fileExists(atPath: sourcePackage(for: damaged).path))
        try await english.initialize()
        try check(try await english.synthesizeDetailed(text: "Hello world."), fast: true)
        await english.cleanup()

        let japanese = KokoroAneManager(
            variant: .japanese, directory: directory, computeUnits: Self.routing, version: .v3)
        let ja = "koɲɲiʨiβa, sekai."
        try check(try await japanese.synthesizeFromPhonemesDetailed(ja), fast: true, variant: .japanese)
        try check(
            try await japanese.synthesizeFromPhonemesDetailed(ja, voice: "jm_kumo"), fast: true, variant: .japanese)
        let japaneseText = try await japanese.synthesizeDetailed(text: "こんにちは、世界。")
        try check(japaneseText, fast: true, variant: .japanese)
        XCTAssertFalse(japaneseText.phonemes.isEmpty)
        XCTAssertEqual(japaneseText.normalizedText, "こんにちは、世界。")
        await japanese.cleanup()

        let mandarin = KokoroAneManager(
            variant: .mandarin, directory: directory, computeUnits: Self.routing, version: .v3)
        let zh = "ㄋㄧ2ㄏㄠ3/ㄕ十4ㄐㄝ4."
        try check(try await mandarin.synthesizeFromPhonemesDetailed(zh), fast: true, variant: .mandarin)
        try check(
            try await mandarin.synthesizeFromPhonemesDetailed(zh, voice: "zm_010"), fast: true, variant: .mandarin)
        // Exercise the published Mandarin Noise_v2 compiled fallback too.
        try check(
            try await mandarin.synthesizeFromPhonemesDetailed(
                Array(repeating: zh, count: 4).joined(separator: " "), speed: 0.7),
            fast: false, variant: .mandarin)
        try check(try await mandarin.synthesizeDetailed(text: "你好世界。"), fast: true, variant: .mandarin)
        // A punctuation pause rewrites the 、 cluster (`,` + ` `) and silences it.
        await mandarin.setPunctuationPauses(["、": .milliseconds(400)])
        let paused = try await mandarin.synthesizeDetailed(text: "你好、世界。")
        try check(paused, fast: true, variant: .mandarin)
        let comma = try XCTUnwrap(paused.inputIds.firstIndex(of: 3))
        XCTAssertEqual(paused.predictedDurations[comma] + paused.predictedDurations[comma + 1], 16)
        let start = (Int(paused.predictedDurations[..<comma].reduce(0, +)) + 1) * 600
        let interior = paused.samples[start..<(start + 13 * 600)]
        XCTAssertLessThan(interior.map { abs($0) }.max() ?? 1, 0.001)
        await mandarin.cleanup()

        for (variant, text, voice) in [
            (KokoroAneVariant.spanish, "Hola, ¿cómo estás?", "em_alex"),
            (.french, "Bonjour tout le monde.", "ff_siwis"),
        ] {
            let manager = KokoroAneManager(
                variant: variant, directory: directory, computeUnits: Self.routing, version: .v3)
            let result = try await manager.synthesizeDetailed(text: text)
            try check(result, fast: true, variant: variant)
            XCTAssertFalse(result.phonemes.isEmpty)
            try check(try await manager.synthesizeDetailed(text: text, voice: voice), fast: true, variant: variant)
            await manager.cleanup()
        }
    }

    /// #1182: the fast generator spoke 1.5x (+3.5 dB) louder than the base chain, whose level
    /// matches the PyTorch reference. Both routes must now match.
    func testFastGeneratorMatchesTheBaseChainLevel() async throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_KOKORO_V3"] == "1",
            "Explicitly enable the bounded real-model integration check")
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["KOKORO_V3_TEST_UNITS"] == "aneTailCpu",
            "Needs the GPU route, which aborts on some macOS 27.0.1 Macs (#1103)")
        let directory = ProcessInfo.processInfo.environment["KOKORO_V3_TEST_CACHE"].map { URL(fileURLWithPath: $0) }
        let fast = KokoroAneManager(directory: directory, computeUnits: .aneTailGpu, version: .v3)
        // The base chain, not the folded ANE generator the Metal-free route runs when its packages are present.
        let base = KokoroAneManager(
            directory: directory, computeUnits: .aneTailCpu, version: .v3, foldedGenerator: false)
        let text = "The river was quiet that morning, and nobody spoke until the boats came in."
        let fastResult = try await fast.synthesizeDetailed(text: text)
        let baseResult = try await base.synthesizeDetailed(text: text)
        XCTAssertTrue(fastResult.usedFastVocoder)
        XCTAssertFalse(baseResult.usedFastVocoder)
        func rms(_ samples: [Float]) -> Double {
            (samples.reduce(0) { $0 + Double($1) * Double($1) } / Double(samples.count)).squareRoot()
        }
        XCTAssertEqual(20 * log10(rms(fastResult.samples) / rms(baseResult.samples)), 0, accuracy: 0.25)
        await fast.cleanup()
        await base.cleanup()
    }

    /// The real-model test runs the OS default routing. Set
    /// `KOKORO_V3_TEST_UNITS=aneTailGpu` or `aneTailCpu` to run the other one;
    /// the GPU route aborts on some macOS 27.0.1 Macs (#1103). `cpuStages` runs
    /// the OS default with PostAlbert and Alignment on the CPU (#1155, #1172).
    private static var routing: KokoroAneComputeUnits {
        switch ProcessInfo.processInfo.environment["KOKORO_V3_TEST_UNITS"] {
        case "aneTailGpu": return .aneTailGpu
        case "aneTailCpu": return .aneTailCpu
        case "cpuStages": return cpuStages
        default: return .default
        }
    }

    private static var cpuStages: KokoroAneComputeUnits {
        var units = KokoroAneComputeUnits.default
        units.postAlbert = .cpuOnly
        units.alignment = .cpuOnly
        return units
    }

    /// The Metal-free route runs the folded ANE generator on the English assets (the pinned packages
    /// under `<v3 root>/fold`, or `FLUIDAUDIO_KOKORO_FOLD_DIR`), else the base chain.
    private static func foldedGeneratorAvailable(_ variant: KokoroAneVariant) -> Bool {
        let directory = ProcessInfo.processInfo.environment["KOKORO_V3_TEST_CACHE"].map { URL(fileURLWithPath: $0) }
        guard let root = try? KokoroAneV3Assets.cacheDirectory(variant: variant, directory: directory) else {
            return false
        }
        return KokoroAneV3Pipeline.usesFoldedGenerator(
            routing, foldDirectory: KokoroAneV3FoldedGenerator.directory(v3Root: root, variant: variant))
    }

    /// `fast`: the request fits a decoder bucket. The fast vocoder runs only
    /// when the routing also allows it: the GPU SourceGenerator, or the folded
    /// ANE generator on a Metal-free routing with its packages present.
    private func check(
        _ result: KokoroAneSynthesisResult, fast: Bool, variant: KokoroAneVariant = .english
    ) throws {
        let fast =
            fast && (KokoroAneV3Pipeline.usesFastVocoder(Self.routing) || Self.foldedGeneratorAvailable(variant))
        XCTAssertEqual(result.inputIds.count, result.encoderTokens)
        XCTAssertEqual(result.predictedDurations.count, result.inputIds.count)
        XCTAssertEqual(result.predictedDurations.reduce(0) { $0 + Int($1) }, result.acousticFrames)
        XCTAssertFalse(result.phonemes.isEmpty)
        XCTAssertEqual(result.sampleRate, 24_000)
        XCTAssertEqual(result.samples.count, result.acousticFrames * 600)
        XCTAssertTrue(result.samples.allSatisfy(\.isFinite))
        XCTAssertTrue(result.samples.contains { abs($0) > 0.001 })
        XCTAssertEqual(result.usedFastVocoder, fast)
        XCTAssertGreaterThan(result.timings.albert, 0)
        if fast {
            XCTAssertGreaterThan(result.timings.nativeSource, 0)
            XCTAssertGreaterThan(result.timings.decoder, 0)
            XCTAssertGreaterThan(result.timings.generator, 0)
            XCTAssertEqual(result.timings.vocoder, 0)
        } else {
            XCTAssertEqual(result.timings.generator, 0)
            XCTAssertGreaterThan(result.timings.vocoder, 0)
            XCTAssertGreaterThan(result.timings.tail, 0)
        }
    }
}
