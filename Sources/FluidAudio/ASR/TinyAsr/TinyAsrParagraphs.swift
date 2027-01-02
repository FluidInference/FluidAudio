@preconcurrency import CoreML
import Foundation

/// Lays a long transcript out in paragraphs and lines, from its text alone.
///
/// The model reads up to 60 sentences at once, in any of 125 languages. Texts under 300 characters are left as they are.
public struct TinyAsrParagraphs: Sendable {
    /// The chance of a space, a new line and a new paragraph before a sentence.
    struct Break: Sendable, Equatable {
        let space: Float
        let line: Float
        let paragraph: Float
    }

    private let model: MLModel
    private let languages: [String]

    public init(directory: URL) throws {
        let configuration = MLModelConfiguration()
        // One small call per transcript.
        configuration.computeUnits = .cpuOnly
        model = try MLModel(
            contentsOf: directory.appendingPathComponent(ModelNames.TinyAsrParagraphs.modelFile),
            configuration: configuration)
        languages = try JSONDecoder().decode(
            [String].self,
            from: Data(contentsOf: directory.appendingPathComponent(ModelNames.TinyAsrParagraphs.languagesFile)))
    }

    /// Loads the model from the default cache, downloading it if needed.
    public static func load(progressHandler: ProgressHandler? = nil) async throws -> TinyAsrParagraphs {
        try await TinyAsrModels.loadRepo(.tinyAsrParagraphs, progressHandler: progressHandler) {
            try TinyAsrParagraphs(directory: $0)
        }
    }

    /// `text` with some of its spaces replaced by `\n` or `\n\n`. Breaks fall only between sentences.
    public func format(_ text: String, language: TinyAsrLanguage) throws -> String {
        let sentences = Self.sentences(in: text)
        let lengths = sentences.map(\.unicodeScalars.count)
        guard sentences.count > 1, lengths.reduce(0, +) >= Self.minimumCharacters else { return text }
        let separators = Self.separators(
            for: try breaks(before: sentences, language: language.rawValue), lengths: lengths)
        return zip(separators, sentences).map { $0 + $1 }.joined()
    }

    // MARK: - Layout

    private static let minimumCharacters = 300
    private static let minimumParagraphSentences = 2
    private static let minimumParagraphCharacters = 180
    private static let lineThreshold: Float = 0.45
    private static let paragraphThreshold: Float = 0.5
    /// A paragraph this long is split where a break is likeliest, if at least this likely.
    private static let longParagraphSentences = 8
    private static let longParagraphThreshold: Float = 0.22

    /// What to write before each sentence, by the reference runtime's rules.
    static func separators(for breaks: [Break], lengths: [Int]) -> [String] {
        var separators = breaks.map { item in
            if item.line >= lineThreshold, item.line >= item.paragraph { return "\n" }
            return item.paragraph >= paragraphThreshold ? "\n\n" : " "
        }
        guard !separators.isEmpty else { return [] }
        separators[0] = ""

        var start = 0
        for index in separators.indices.dropFirst() where separators[index] != " " {
            let isTooShort =
                index - start < minimumParagraphSentences
                || lengths[start..<index].reduce(0, +) < minimumParagraphCharacters
            if separators[index] == "\n\n", isTooShort {
                separators[index] = " "
            } else {
                start = index
            }
        }

        start = 0
        var index = 1
        while index < separators.count {
            if separators[index] != " " {
                start = index
            } else if index - start >= longParagraphSentences {
                var best = start + 3
                for candidate in best...index where breaks[candidate].paragraph > breaks[best].paragraph {
                    best = candidate
                }
                if breaks[best].paragraph >= longParagraphThreshold {
                    separators[best] = "\n\n"
                    start = best
                    index = best
                }
            }
            index += 1
        }
        return separators
    }

    /// Sentences end at closing punctuation, unless the next word starts in lowercase ("e.g. this").
    static func sentences(in text: String) -> [String] {
        let words = text.split(whereSeparator: \.isWhitespace)
        var sentences: [String] = []
        var current: [Substring] = []
        for (index, word) in words.enumerated() {
            current.append(word)
            let isNextLowercase = index + 1 < words.count && startsLowercase(words[index + 1])
            guard endsSentence(word), !isNextLowercase else { continue }
            sentences.append(current.joined(separator: " "))
            current = []
        }
        if !current.isEmpty { sentences.append(current.joined(separator: " ")) }
        return sentences
    }

    private static func startsLowercase(_ word: Substring) -> Bool {
        word.unicodeScalars.first { $0.properties.isAlphabetic }?.properties.isLowercase ?? false
    }

    private static let closingMarks: Set<Character> = ["\"", "'", "»", "”", ")", "]"]
    private static let sentenceEnds: Set<Unicode.Scalar> = [
        ".", "!", "?", "。", "？", "！", "؟", "।", "॥", "។", "៕", "။", "።", "։", "۔", "།",
    ]

    private static func endsSentence(_ word: Substring) -> Bool {
        var word = word
        while let last = word.last, closingMarks.contains(last) { word.removeLast() }
        guard !word.hasSuffix("..."), let last = word.unicodeScalars.last else { return false }
        return sentenceEnds.contains(last)
    }

    // MARK: - Model

    private static let windowSentences = 60
    private static let windowStep = 56
    /// The first sentences of a later window were better judged at the end of the one before.
    private static let windowContext = 4

    func breaks(before sentences: [String], language: String) throws -> [Break] {
        var breaks = [Break](repeating: Break(space: 1, line: 0, paragraph: 0), count: sentences.count)
        var start = 0
        while true {
            let end = min(start + Self.windowSentences, sentences.count)
            let window = try predict(Array(sentences[start..<end]), language: language)
            for index in window.indices.dropFirst(start == 0 ? 0 : Self.windowContext) {
                breaks[start + index] = window[index]
            }
            if end == sentences.count { return breaks }
            start += Self.windowStep
        }
    }

    private func predict(_ sentences: [String], language: String) throws -> [Break] {
        let rows = TinyAsrParagraphFeatures.maxSentences
        let features = TinyAsrParagraphFeatures(sentences)
        let base = language.prefix { $0 != "-" && $0 != "_" }
        let mask = (0..<rows).map { Float($0 < sentences.count ? 1 : 0) }
        let output = try model.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "grams": MLMultiArray(
                    MLShapedArray(scalars: features.grams, shape: [rows, features.grams.count / rows])),
                "scalars": MLMultiArray(
                    MLShapedArray(scalars: features.scalars, shape: [rows, features.scalars.count / rows])),
                // 0 is "unknown".
                "language": MLMultiArray(
                    MLShapedArray(scalars: [Int32(languages.firstIndex(of: String(base)) ?? 0)], shape: [1])),
                "mask": MLMultiArray(MLShapedArray(scalars: mask, shape: [rows])),
            ]))
        guard let result = output.featureValue(for: "breaks")?.multiArrayValue, result.count == rows * 3 else {
            throw ASRError.processingFailed("The paragraph model returned no result")
        }
        let values = MLShapedArray<Float>(converting: result).scalars
        return sentences.indices.map {
            Break(space: values[$0 * 3], line: values[$0 * 3 + 1], paragraph: values[$0 * 3 + 2])
        }
    }
}

/// What the paragraph model knows about each sentence: hashed letter groups of its start, body and end, and 15 numbers.
struct TinyAsrParagraphFeatures {
    static let maxSentences = 64
    /// Letter groups the model takes from the first 24, first 220 and last 20 characters.
    private static let gramCapacities = [32, 256, 32]
    private static let buckets: Int32 = 8192
    private static let scalarCount = 15
    private static let bodyLength = 220

    private(set) var grams: [Int32] = []
    private(set) var scalars: [Float] = []

    private typealias Group = ArraySlice<Unicode.Scalar>

    init(_ sentences: [String]) {
        let sentences = sentences.prefix(Self.maxSentences).map { Array($0.unicodeScalars) }
        let groups = sentences.map(Self.letterGroups)
        let words = sentences.map(Self.longWords)
        for (index, sentence) in sentences.enumerated() {
            for (part, capacity) in zip(
                [sentence.prefix(24), sentence.prefix(Self.bodyLength), sentence.suffix(20)], Self.gramCapacities)
            {
                let hashed = Self.hashedGrams(part).prefix(capacity)
                grams += hashed + [Int32](repeating: Self.buckets, count: capacity - hashed.count)
            }

            let similarity = { (count: Int) -> Float in
                let previous = groups[max(0, index - count)..<index]
                return Self.similarity(previous.reduce(into: []) { $0.formUnion($1) }, groups[index])
            }
            let text = String(String.UnicodeScalarView(sentence))
            scalars += [
                log(1 + Float(sentence.count)) / 5,
                log(1 + Float(text.split(whereSeparator: \.isWhitespace).count)) / 4,
                Self.flag(sentence.last.map { "?؟？".unicodeScalars.contains($0) }),
                Self.flag(sentence.last.map { "!！".unicodeScalars.contains($0) }),
                Self.flag(sentence.last == ":"),
                Self.flag(text.hasSuffix("...") || sentence.last == "…"),
                Self.flag(sentence.contains { ("0"..."9").contains($0) }),
                Self.flag(sentence.first.map { "\"'«“—-".unicodeScalars.contains($0) }),
                similarity(1), similarity(2), similarity(3),
                index + 1 < sentences.count ? Self.similarity(groups[index], groups[index + 1]) : 0,
                index > 0 ? Self.similarity(words[index - 1], words[index]) : 0,
                // The pause before the sentence and whether it is known: the reference runtime uses the text alone.
                0, 0,
            ]
        }
        let missing = Self.maxSentences - sentences.count
        grams += [Int32](repeating: Self.buckets, count: missing * Self.gramCapacities.reduce(0, +))
        scalars += [Float](repeating: 0, count: missing * Self.scalarCount)
    }

    private static func flag(_ value: Bool?) -> Float { value == true ? 1 : 0 }

    private static func lowercased(_ scalars: some Sequence<Unicode.Scalar>) -> [Unicode.Scalar] {
        var view = String.UnicodeScalarView()
        view.append(contentsOf: scalars)
        return Array(String(view).trimmingCharacters(in: .whitespacesAndNewlines).lowercased().unicodeScalars)
    }

    private static func isIdeographic(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x3040...0x30FF, 0x3400...0x4DBF, 0x4E00...0x9FFF, 0xAC00...0xD7AF: return true
        default: return false
        }
    }

    private static func windows(of scalars: [Unicode.Scalar], size: Int) -> [Group] {
        guard scalars.count >= size else { return [scalars[...]] }
        return (0...scalars.count - size).map { scalars[$0..<$0 + size] }
    }

    private static func hashedGrams(_ part: some Sequence<Unicode.Scalar>) -> [Int32] {
        let text = [" "] + lowercased(part) + [" "]
        return windows(of: text, size: text.contains(where: isIdeographic) ? 2 : 3).map { group in
            // FNV-1a of the UTF-8 bytes.
            let hash = group.flatMap { UTF8.encode($0).map(Array.init) ?? [] }
                .reduce(UInt32(2_166_136_261)) { ($0 ^ UInt32($1)) &* 16_777_619 }
            return Int32(hash % UInt32(buckets))
        }
    }

    private static func letterGroups(_ sentence: [Unicode.Scalar]) -> Set<Group> {
        let text = Array(lowercased(sentence).prefix(bodyLength))
        guard !text.isEmpty else { return [] }
        return Set(windows(of: text, size: text.contains(where: isIdeographic) ? 2 : 4))
    }

    /// Words of three letters or more.
    private static func longWords(_ sentence: [Unicode.Scalar]) -> Set<Group> {
        Set(
            lowercased(sentence).split { scalar in
                switch scalar.properties.generalCategory {
                case .decimalNumber, .letterNumber, .otherNumber: return false
                default: return !scalar.properties.isAlphabetic && scalar != "_"
                }
            }.filter { $0.count >= 3 })
    }

    private static func similarity(_ left: Set<Group>, _ right: Set<Group>) -> Float {
        guard !left.isEmpty, !right.isEmpty else { return 0 }
        let shared = left.intersection(right).count
        return Float(shared) / Float(left.count + right.count - shared)
    }
}
