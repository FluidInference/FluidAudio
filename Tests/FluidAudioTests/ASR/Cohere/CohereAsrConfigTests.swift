import Foundation
import XCTest

@testable import FluidAudio

final class CohereAsrConfigTests: XCTestCase {

    // MARK: - Config Constants

    func testSampleRateIs16kHz() {
        XCTAssertEqual(CohereAsrConfig.sampleRate, 16000)
    }

    func testMaxAudioDurationIs35Seconds() {
        // Matches the encoder mel input [1, 128, 3500] (3500 * 160 / 16000 = 35s).
        XCTAssertEqual(CohereAsrConfig.maxAudioSeconds, 35.0)
    }

    func testMaxSamplesMatchesDurationAndSampleRate() {
        let expectedSamples = Int(CohereAsrConfig.maxAudioSeconds * Float(CohereAsrConfig.sampleRate))
        XCTAssertEqual(CohereAsrConfig.maxSamples, expectedSamples)
        XCTAssertEqual(CohereAsrConfig.maxSamples, 560_000)
    }

    func testVocabSizeIs16384() {
        XCTAssertEqual(CohereAsrConfig.vocabSize, 16_384)
    }

    func testMaxSeqLenIs108() {
        // KV cache capacity
        XCTAssertEqual(CohereAsrConfig.maxSeqLen, 108)
    }

    func testHeadDimMatchesDecoderDimension() {
        let expectedHeadDim = CohereAsrConfig.decoderHiddenSize / CohereAsrConfig.numDecoderHeads
        XCTAssertEqual(CohereAsrConfig.headDim, expectedHeadDim)
        XCTAssertEqual(CohereAsrConfig.headDim, 128)
    }

    // MARK: - Special Tokens

    func testSpecialTokenIdsAreInRange() {
        let vocabSize = CohereAsrConfig.vocabSize
        let tokenIds = [
            CohereAsrConfig.SpecialTokens.unkToken,
            CohereAsrConfig.SpecialTokens.noSpeechToken,
            CohereAsrConfig.SpecialTokens.padToken,
            CohereAsrConfig.SpecialTokens.eosToken,
            CohereAsrConfig.SpecialTokens.startToken,
        ]

        for tokenId in tokenIds {
            XCTAssertGreaterThanOrEqual(tokenId, 0, "Token ID \(tokenId) should be non-negative")
            XCTAssertLessThan(tokenId, vocabSize, "Token ID \(tokenId) should be < vocabSize (\(vocabSize))")
        }
    }

    func testSpecialTokensAreUnique() {
        let tokens = Set([
            CohereAsrConfig.SpecialTokens.unkToken,
            CohereAsrConfig.SpecialTokens.noSpeechToken,
            CohereAsrConfig.SpecialTokens.padToken,
            CohereAsrConfig.SpecialTokens.eosToken,
            CohereAsrConfig.SpecialTokens.startToken,
        ])
        XCTAssertEqual(tokens.count, 5, "Special tokens should be unique")
    }

    func testEosTokenId() {
        XCTAssertEqual(CohereAsrConfig.SpecialTokens.eosToken, 3)
    }

    func testStartTokenId() {
        XCTAssertEqual(CohereAsrConfig.SpecialTokens.startToken, 4)
    }

    // MARK: - Mel Spectrogram Parameters

    func testMelSpecParametersAreValid() {
        XCTAssertEqual(CohereAsrConfig.MelSpec.nFFT, 512)
        XCTAssertEqual(CohereAsrConfig.MelSpec.hopLength, 160)
        XCTAssertEqual(CohereAsrConfig.MelSpec.nMels, 128)
        XCTAssertEqual(CohereAsrConfig.numMelBins, 128)
    }

    func testMelSpecFrequencyRange() {
        XCTAssertEqual(CohereAsrConfig.MelSpec.fMin, 0.0)
        XCTAssertEqual(CohereAsrConfig.MelSpec.fMax, 8000.0)
        XCTAssertLessThanOrEqual(
            CohereAsrConfig.MelSpec.fMax,
            Float(CohereAsrConfig.sampleRate) / 2.0,
            "fMax should not exceed Nyquist frequency"
        )
    }

    func testPreemphasisIsValid() {
        XCTAssertGreaterThan(CohereAsrConfig.MelSpec.preemphasis, 0.0)
        XCTAssertLessThanOrEqual(CohereAsrConfig.MelSpec.preemphasis, 1.0)
    }

    func testNFFTIsPowerOfTwo() {
        let nFFT = CohereAsrConfig.MelSpec.nFFT
        XCTAssertTrue(nFFT > 0 && (nFFT & (nFFT - 1)) == 0, "nFFT should be a power of 2")
    }

    // MARK: - Language

    func testLanguageRawValuesAreIsoCodes() {
        XCTAssertEqual(CohereAsrConfig.Language.english.rawValue, "en")
        XCTAssertEqual(CohereAsrConfig.Language.french.rawValue, "fr")
        XCTAssertEqual(CohereAsrConfig.Language.german.rawValue, "de")
        XCTAssertEqual(CohereAsrConfig.Language.spanish.rawValue, "es")
        XCTAssertEqual(CohereAsrConfig.Language.italian.rawValue, "it")
        XCTAssertEqual(CohereAsrConfig.Language.portuguese.rawValue, "pt")
        XCTAssertEqual(CohereAsrConfig.Language.dutch.rawValue, "nl")
        XCTAssertEqual(CohereAsrConfig.Language.polish.rawValue, "pl")
        XCTAssertEqual(CohereAsrConfig.Language.greek.rawValue, "el")
        XCTAssertEqual(CohereAsrConfig.Language.arabic.rawValue, "ar")
        XCTAssertEqual(CohereAsrConfig.Language.japanese.rawValue, "ja")
        XCTAssertEqual(CohereAsrConfig.Language.chinese.rawValue, "zh")
        XCTAssertEqual(CohereAsrConfig.Language.vietnamese.rawValue, "vi")
        XCTAssertEqual(CohereAsrConfig.Language.korean.rawValue, "ko")
    }

    func testAllLanguagesHaveEnglishNames() {
        for language in CohereAsrConfig.Language.allCases {
            XCTAssertFalse(language.englishName.isEmpty, "\(language) should have a non-empty English name")
        }
    }

    func testLanguageCount() {
        XCTAssertEqual(CohereAsrConfig.Language.allCases.count, 14, "Cohere supports 14 languages")
    }

    func testEnglishNameExamples() {
        XCTAssertEqual(CohereAsrConfig.Language.english.englishName, "English")
        XCTAssertEqual(CohereAsrConfig.Language.french.englishName, "French")
        XCTAssertEqual(CohereAsrConfig.Language.japanese.englishName, "Japanese")
    }

    // MARK: - Model (checkpoint) differences

    func testModelRawValuesAndRepos() {
        XCTAssertEqual(CohereAsrConfig.Model(rawValue: "03-2026"), .transcribeMarch2026)
        XCTAssertEqual(CohereAsrConfig.Model(rawValue: "2.0-nano"), .transcribe2Nano)
        XCTAssertEqual(CohereAsrConfig.Model(rawValue: "2.0"), .transcribe2)
        XCTAssertEqual(CohereAsrConfig.Model.transcribeMarch2026.repo, .cohereTranscribeCoreml)
        XCTAssertEqual(CohereAsrConfig.Model.transcribe2Nano.repo, .cohereTranscribe2NanoCoreml)
        XCTAssertEqual(CohereAsrConfig.Model.transcribe2.repo, .cohereTranscribe2Coreml)
        XCTAssertEqual(
            Repo.cohereTranscribe2NanoCoreml.rawValue, "FluidInference/cohere-transcribe-2.0-nano-coreml/q8")
        XCTAssertEqual(Repo.cohereTranscribe2Coreml.rawValue, "FluidInference/cohere-transcribe-2.0-coreml/f16")
    }

    func testLegacyPromptIsUnchanged() throws {
        // The 03-2026 prompt is the 10-token sequence the shipped export was validated with.
        let prompt = try CohereAsrConfig.Model.transcribeMarch2026.promptSequence(language: .english)
        XCTAssertEqual(prompt, CohereAsrConfig.Language.english.promptSequence)
        XCTAssertEqual(prompt, [13764, 7, 4, 16, 62, 62, 5, 9, 11, 13])
        // Ignores the transcript mode: there is no slot for it.
        XCTAssertEqual(
            try CohereAsrConfig.Model.transcribeMarch2026.promptSequence(language: .english, mode: .clean), prompt)
        XCTAssertFalse(CohereAsrConfig.Model.transcribeMarch2026.detectsLanguage)
        XCTAssertFalse(CohereAsrConfig.Model.transcribeMarch2026.supportsTranscriptModes)
    }

    func testLegacyModelNeedsALanguage() {
        XCTAssertThrowsError(try CohereAsrConfig.Model.transcribeMarch2026.promptSequence(language: nil))
    }

    func testTranscribe2PromptMatchesUpstreamTemplate() throws {
        // processor_config.json prompt_template:
        // ▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|{transcript_mode}|> <|{language}|>
        // (ids from tokenizer.json; the first six tokens of transformers' decoder_input_ids).
        for model in [CohereAsrConfig.Model.transcribe2Nano, .transcribe2] {
            XCTAssertEqual(try model.promptSequence(language: .english), [13764, 7, 4, 5, 221, 62])
            XCTAssertEqual(try model.promptSequence(language: .japanese, mode: .clean), [13764, 7, 4, 5, 222, 98])
            XCTAssertEqual(try model.promptSequence(language: nil), [13764, 7, 4, 5, 221, 21])
            XCTAssertTrue(model.detectsLanguage)
            XCTAssertTrue(model.supportsTranscriptModes)
        }
        XCTAssertEqual(CohereAsrConfig.TranscriptMode.verbatim.tokenId, 221)
        XCTAssertEqual(CohereAsrConfig.TranscriptMode.clean.tokenId, 222)
        XCTAssertEqual(CohereAsrConfig.SpecialTokens.unknownLanguage, 21)
    }

    func testDecoderLayoutIdentifiesEachCheckpoint() {
        XCTAssertEqual(CohereAsrConfig.Model.matching(decoderLayers: 8, kvHeads: 8), .transcribeMarch2026)
        XCTAssertEqual(CohereAsrConfig.Model.matching(decoderLayers: 4, kvHeads: 4), .transcribe2Nano)
        XCTAssertEqual(CohereAsrConfig.Model.matching(decoderLayers: 8, kvHeads: 4), .transcribe2)
        XCTAssertNil(CohereAsrConfig.Model.matching(decoderLayers: 4, kvHeads: 8))
        for model in CohereAsrConfig.Model.allCases {
            let layout = model.decoderLayout
            XCTAssertEqual(CohereAsrConfig.Model.matching(decoderLayers: layout.layers, kvHeads: layout.kvHeads), model)
        }
    }

    func testAntiLoopFiltersDefaultOnlyForTheLegacyModel() {
        // The 03-2026 port's penalties stay; 2.0 decodes plain greedy like upstream,
        // so its verbatim mode can keep repeated words.
        XCTAssertEqual(CohereAsrConfig.Model.transcribeMarch2026.defaultRepetitionPenalty, 1.1)
        XCTAssertEqual(CohereAsrConfig.Model.transcribeMarch2026.defaultNoRepeatNgram, 3)
        for model in [CohereAsrConfig.Model.transcribe2Nano, .transcribe2] {
            XCTAssertEqual(model.defaultRepetitionPenalty, 1.0)
            XCTAssertEqual(model.defaultNoRepeatNgram, 0)
        }
    }

    func testTranscribe2EncoderFramesFollowTheSubsampler() {
        // transformers `_get_subsampling_output_length`: three times floor((n - 1) / 2) + 1.
        let model = CohereAsrConfig.Model.transcribe2Nano
        XCTAssertEqual(model.encoderValidFrames(featureLength: 3500, encoderSeqLen: 438), 438)
        XCTAssertEqual(model.encoderValidFrames(featureLength: 1002, encoderSeqLen: 438), 126)
        XCTAssertEqual(model.encoderValidFrames(featureLength: 160, encoderSeqLen: 438), 20)
        XCTAssertEqual(model.encoderValidFrames(featureLength: 1, encoderSeqLen: 438), 1)
        // Never past the encoder output, never below one frame.
        XCTAssertEqual(model.encoderValidFrames(featureLength: 9999, encoderSeqLen: 438), 438)
        XCTAssertEqual(model.encoderValidFrames(featureLength: 0, encoderSeqLen: 438), 1)
        // 03-2026 keeps the proportional estimate.
        XCTAssertEqual(
            CohereAsrConfig.Model.transcribeMarch2026.encoderValidFrames(featureLength: 1002, encoderSeqLen: 438),
            CoherePipeline.encoderValidFrames(featureLength: 1002, encoderSeqLen: 438))
    }

    // MARK: - Model Architecture (03-2026 constants)

    func testEncoderParameters() {
        XCTAssertEqual(CohereAsrConfig.encoderHiddenSize, 1280)
        XCTAssertEqual(CohereAsrConfig.numEncoderLayers, 48)
    }

    func testDecoderParameters() {
        XCTAssertEqual(CohereAsrConfig.decoderHiddenSize, 1024)
        XCTAssertEqual(CohereAsrConfig.numDecoderLayers, 8)
        XCTAssertEqual(CohereAsrConfig.numDecoderHeads, 8)
    }
}
