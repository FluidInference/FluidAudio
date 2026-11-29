import Foundation
import XCTest

@testable import FluidAudio

/// #1135 at length: on the Core ML CPU path, which the flexible fp16 `KokoroVocoder` takes under the
/// default `.cpuAndNeuralEngine` routing, a pass over ~780 or more acoustic frames opens weak and partly
/// unvoiced (-5 dB over the first half second against PyTorch and the fp32 Vocoder) and the leading
/// silence comes out as a burst of up to -25 dBFS at the start of the file. The default precision must
/// give the fp32 result there, and keep the fp16 Vocoder, loaded alone, for the passes below
/// `KokoroAneVocoderPrecision.float32Frames`, which the defect never reaches. Real models, gated like
/// the other Kokoro-ANE tests.
final class KokoroAneVocoderOpeningTests: XCTestCase {

    /// Harvard sentences, 322 phonemes, about 840 acoustic frames (21 s) in one pass at speed 1.
    static let harvard =
        "ðə bˈɜɹʧ kənˈu slˈɪd ˌɔn ðə smˈuð plˈæŋks. ɡlˈu ðə ʃˈit tə ðə dˈɑɹk blˈu bˈækɡɹˌWnd. "
        + "ˌɪts ˈizi tə tˈɛl ðə dˈɛpθ ʌv ɐ wˈɛl. ðˌiz dˈAz ɐ ʧˈɪkən lˈɛɡ ɪz ɐ ɹˈɛɹ dˈɪʃ. "
        + "ɹˈIs ɪz ˈɔfᵊn sˈɜɹvd ɪn ɹˈWnd bˈOlz. ðə ʤˈus ʌv lˈɛmənz mˌAks fˈIn pˈʌnʧ. "
        + "ðə bˈɑks wʌz θɹˈOn bəsˈId ðə pˈɑɹkt tɹˈʌk. ðə hˈɔɡz wɜɹ fˈɛd ʧˈɑpt kˈɔɹn ænd ɡˈɑɹbɪʤ."

    /// A 3.3 s reply, 134 acoustic frames: one legacy pass far below the threshold.
    static let reply = "Your next meeting is the design review at four."

    /// One 11 s sentence, 443 acoustic frames: on v3 above every decoder bucket (so the base Vocoder
    /// runs it) and below the threshold.
    static let storm =
        "Although the storm had passed by midnight, the river kept rising for two more days, and the town "
        + "council finally ordered everyone living near the old mill to move to higher ground."

    func testLegacyDefaultOpeningMatchesTheFp32Vocoder() async throws {
        try skipUnlessEnabled(.legacy)
        try await assertDefaultOpeningMatchesTheFp32Vocoder(version: .legacy)
    }

    func testV3DefaultOpeningMatchesTheFp32Vocoder() async throws {
        try skipUnlessEnabled(.v3)
        try await assertDefaultOpeningMatchesTheFp32Vocoder(version: .v3)
    }

    func testLegacyShortPassKeepsTheFp16Vocoder() async throws {
        try skipUnlessEnabled(.legacy)
        try await assertShortPassKeepsTheFp16Vocoder(version: .legacy, text: Self.reply, bitIdentical: true)
    }

    func testV3ShortPassKeepsTheFp16Vocoder() async throws {
        try skipUnlessEnabled(.v3)
        try await assertShortPassKeepsTheFp16Vocoder(version: .v3, text: Self.storm, bitIdentical: false)
    }

    private func skipUnlessEnabled(_ version: KokoroAneVersion) throws {
        switch version {
        case .legacy:
            try XCTSkipUnless(
                ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_KOKOROANE_E2E"] == "1",
                "Set FLUIDAUDIO_RUN_KOKOROANE_E2E=1 to run end-to-end Kokoro-ANE synth tests.")
        case .v3:
            try XCTSkipUnless(
                ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_KOKORO_V3"] == "1",
                "Explicitly enable the bounded real-model integration check")
        }
    }

    /// Phoneme input is rendered as given, so both runtimes make one pass over the whole paragraph,
    /// through the base Vocoder (above every decoder bucket on v3), which `.automatic` runs in fp32 there.
    private func assertDefaultOpeningMatchesTheFp32Vocoder(version: KokoroAneVersion) async throws {
        let store = KokoroAneModelStore(version: version)
        let automatic = KokoroAneManager(modelStore: store)
        let fp32 = KokoroAneManager(version: version, vocoderPrecision: .float32)
        defer {
            Task {
                await automatic.cleanup()
                await fp32.cleanup()
            }
        }
        let result = try await automatic.synthesizeFromPhonemesDetailed(Self.harvard)
        let reference = try await fp32.synthesizeFromPhonemesDetailed(Self.harvard)
        XCTAssertEqual(result.encoderTokens, 324, "one pass over the 322 phonemes plus BOS/EOS")
        XCTAssertGreaterThanOrEqual(result.acousticFrames, 780, "the defect needs ~780 frames or more")
        XCTAssertGreaterThanOrEqual(result.acousticFrames, KokoroAneVocoderPrecision.float32Frames)
        XCTAssertEqual(result.samples.count, reference.samples.count)
        XCTAssertEqual(result.predictedDurations, reference.predictedDurations, "same front end on both")
        let precision = await store.lastVocoderPrecision
        XCTAssertEqual(precision, .float32, "the pass ran the fp32 Vocoder")
        let loaded = await store.isVocoderFloat32Loaded
        XCTAssertTrue(loaded, "the fp32 Vocoder was loaded on demand by this pass")
        assertCleanOpening(result, reference: reference)
    }

    /// (a) The first acoustic frame is BOS silence: the correct Vocoder starts the file below -140 dBFS,
    ///     the fp16 CPU path at up to -25 dBFS.
    /// (b) The first half second of speech is at the fp32 level (the fp16 CPU path is -5 dB here).
    private func assertCleanOpening(_ result: KokoroAneSynthesisResult, reference: KokoroAneSynthesisResult) {
        let head = result.samples.prefix(240).map { abs($0) }.max() ?? 1
        XCTAssertLessThan(head, 1e-3, "start-of-file burst: peak \(head) over the first 240 samples")
        let onset = Int(result.predictedDurations[0]) * 600
        let window = onset..<(onset + 12_000)
        func rms(_ samples: ArraySlice<Float>) -> Double {
            (samples.reduce(0) { $0 + Double($1) * Double($1) } / Double(samples.count)).squareRoot()
        }
        let level = 20 * log10(rms(result.samples[window]) / rms(reference.samples[window]))
        XCTAssertEqual(level, 0, accuracy: 1.5, "opening level vs the fp32 Vocoder: \(level) dB")
    }

    /// A pass below the threshold runs the fp16 Vocoder, the only one loaded until a long pass needs the
    /// fp32 one, and gives the explicit `.float16` output: bit for bit at 134 frames (`bitIdentical`),
    /// within the fp16 CPU path's run-to-run noise at 443 frames, where two instances of the same bundle
    /// differ by up to 1.8e-3 at 50-65 dB SNR while the fp32 Vocoder is 10 dB SNR away (M5 Pro, macOS 27).
    /// The long pass then loads the fp32 Vocoder without changing what a later short pass runs.
    private func assertShortPassKeepsTheFp16Vocoder(
        version: KokoroAneVersion, text: String, bitIdentical: Bool
    ) async throws {
        let store = KokoroAneModelStore(version: version)
        let automatic = KokoroAneManager(modelStore: store)
        let fp16 = KokoroAneManager(version: version, vocoderPrecision: .float16)
        defer {
            Task {
                await automatic.cleanup()
                await fp16.cleanup()
            }
        }
        let result = try await automatic.synthesizeDetailed(text: text)
        let reference = try await fp16.synthesizeDetailed(text: text)
        XCTAssertLessThan(result.acousticFrames, KokoroAneVocoderPrecision.float32Frames)
        XCTAssertFalse(result.usedFastVocoder, "the base Vocoder served the pass")
        if version == .v3 {
            XCTAssertGreaterThan(result.acousticFrames, 200, "one sentence above every decoder bucket")
        }
        XCTAssertEqual(result.predictedDurations, reference.predictedDurations, "same front end on both")
        var precision = await store.lastVocoderPrecision
        XCTAssertEqual(precision, .float16, "a pass below the threshold runs the fp16 Vocoder")
        var loaded = await store.isVocoderFloat32Loaded
        XCTAssertFalse(loaded, "the fp32 Vocoder is not loaded until a pass needs it")
        assertMatchesTheFp16Vocoder(result, reference: reference, bitIdentical: bitIdentical)

        let long = try await automatic.synthesizeFromPhonemesDetailed(Self.harvard)
        XCTAssertGreaterThanOrEqual(long.acousticFrames, KokoroAneVocoderPrecision.float32Frames)
        precision = await store.lastVocoderPrecision
        XCTAssertEqual(precision, .float32)
        loaded = await store.isVocoderFloat32Loaded
        XCTAssertTrue(loaded, "the first long pass loaded the fp32 Vocoder")
        let head = long.samples.prefix(240).map { abs($0) }.max() ?? 1
        XCTAssertLessThan(head, 1e-3, "start-of-file burst: peak \(head) over the first 240 samples")

        let again = try await automatic.synthesizeDetailed(text: text)
        precision = await store.lastVocoderPrecision
        XCTAssertEqual(precision, .float16, "short passes keep the fp16 Vocoder once the fp32 one is loaded")
        assertMatchesTheFp16Vocoder(again, reference: reference, bitIdentical: bitIdentical)
    }

    private func assertMatchesTheFp16Vocoder(
        _ result: KokoroAneSynthesisResult, reference: KokoroAneSynthesisResult, bitIdentical: Bool
    ) {
        XCTAssertEqual(result.samples.count, reference.samples.count)
        guard !bitIdentical else {
            XCTAssertEqual(result.samples, reference.samples, "bit-identical to the explicit fp16 Vocoder")
            return
        }
        var signal = 0.0
        var noise = 0.0
        for (sample, expected) in zip(result.samples, reference.samples) {
            signal += Double(expected) * Double(expected)
            noise += Double(sample - expected) * Double(sample - expected)
        }
        let snr = 10 * log10(signal / max(noise, 1e-30))
        XCTAssertGreaterThanOrEqual(snr, 40, "fp16 Vocoder run-to-run noise is 50-65 dB SNR, fp32 is 10 dB: \(snr)")
    }
}
