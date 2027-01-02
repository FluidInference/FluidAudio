import Foundation

/// A published TinyASR model and the languages it writes. Packs are separate models: each is downloaded on its own.
public enum TinyAsrPack: String, CaseIterable, Sendable {
    case hindiMarathiUrdu = "hi-mr-ur"
    case englishRussianUkrainian = "en-ru-uk"
    case englishSpanishItalianPortuguese = "en-es-it-pt"
    case korean = "ko"

    var repo: Repo {
        switch self {
        case .hindiMarathiUrdu: return .tinyAsrHiMrUr
        case .englishRussianUkrainian: return .tinyAsrEnRuUk
        case .englishSpanishItalianPortuguese: return .tinyAsrEnEsItPt
        case .korean: return .tinyAsrKo
        }
    }
}

/// Output languages of the packs, by TinyASR's own codes.
public enum TinyAsrLanguage: String, CaseIterable, Sendable {
    case english = "en"
    case russian = "ru"
    case ukrainian = "uk"
    case spanish = "es"
    case italian = "it"
    case portuguese = "pt"
    case korean = "ko"
    /// Hindi with English words in Latin letters ("return flow"). Sentences end with `.`
    case hindi = "hi"
    /// Hindi entirely in Devanagari ("रिटर्न फ्लो"). Sentences end with a danda (`।`).
    case hindiDevanagari = "hi-Deva"
    /// Marathi with English words in Latin letters. Sentences end with `.`
    case marathi = "mr"
    /// Marathi entirely in Devanagari. Sentences end with a danda (`।`).
    case marathiDevanagari = "mr-Deva"
    case urdu = "ur"
}

/// A pack's `pack.json`: what differs between packs.
struct TinyAsrPackSettings: Decodable, Sendable, Equatable {
    struct Language: Decodable, Sendable, Equatable {
        let code: String
        /// What the live session writes at the end of a sentence the model left open.
        let fullStop: String
    }

    let pack: String
    /// In the order of the model's language tables.
    let languages: [Language]
    /// Newest tokens the decoder sees.
    let contextSize: Int
    /// Width of the decoder's LSTM state, 0 without one.
    let stateSize: Int
    /// The joint predicts how many frames each token takes (TDT). Without it the search is RNN-T.
    let hasDurations: Bool
    let hasEndOfTurn: Bool

    func index(of language: TinyAsrLanguage) throws -> Int {
        guard let index = languages.firstIndex(where: { $0.code == language.rawValue }) else {
            let codes = languages.map(\.code).joined(separator: ", ")
            throw ASRError.processingFailed(
                "The TinyASR pack \(pack) does not write \(language.rawValue). It writes: \(codes)")
        }
        return index
    }
}
