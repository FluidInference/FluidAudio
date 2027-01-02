import Foundation

/// The reference runtime's finishing touches on text that no longer changes.
enum TinyAsrText {
    typealias Word = TinyAsrSegmenter.Word

    /// Pairs the quotation marks and, at the start of a sentence, writes the first letter as a capital: the model often
    /// goes on in lowercase after a sentence it heard as context.
    static func finished(_ words: [Word], startsSentence: Bool) -> [Word] {
        let paired = pairingQuotes(words)
        return startsSentence ? capitalizingFirstLetter(paired) : paired
    }

    static func capitalizingFirstLetter(_ words: [Word]) -> [Word] {
        var words = words
        for word in words.indices {
            for token in words[word].indices {
                let text = words[word][token].token
                guard let index = text.firstIndex(where: { $0.isLetter || $0.isNumber }) else { continue }
                // Not after a digit: "20th".
                guard text[index].isLetter else { return words }
                words[word][token] = words[word][token].replacingText(
                    text[..<index] + text[index].uppercased() + text[text.index(after: index)...])
                return words
            }
        }
        return words
    }

    /// The model puts « and » in the right places but often picks the wrong one. A mark before a word opens and one after
    /// it closes. Marks left without a partner are dropped.
    static func pairingQuotes(_ words: [Word]) -> [Word] {
        guard words.contains(where: { $0.contains { $0.token.contains { $0 == "«" || $0 == "»" } } }) else {
            return words
        }
        var characters: [(character: Character, word: Int, token: Int)] = []
        for (word, tokens) in words.enumerated() {
            let start = characters.count
            for (token, timing) in tokens.enumerated() {
                characters += timing.token.map { ($0, word, token) }
            }
            let isLetter = { (index: Int) in
                characters[index].character.isLetter || characters[index].character.isNumber
            }
            let all = start..<characters.count
            let first = all.first(where: isLetter) ?? all.upperBound
            let last = all.last(where: isLetter) ?? start - 1
            for index in all where characters[index].character == "«" || characters[index].character == "»" {
                if index < first { characters[index].character = "«" }
                if index > last { characters[index].character = "»" }
            }
        }
        var open: [Int] = []
        var unpaired: Set<Int> = []
        for (index, item) in characters.enumerated() {
            if item.character == "«" { open.append(index) }
            if item.character == "»", open.popLast() == nil { unpaired.insert(index) }
        }
        unpaired.formUnion(open)

        var texts = words.map { $0.map { _ in "" } }
        for (index, item) in characters.enumerated() where !unpaired.contains(index) {
            texts[item.word][item.token].append(item.character)
        }
        return zip(words, texts).map { word, texts in
            zip(word, texts).map { $0.replacingText($1) }
        }.filter { !TinyAsrSegmenter.text(of: $0).isEmpty }
    }
}

extension TokenTiming {
    func replacingText(_ text: some StringProtocol) -> TokenTiming {
        TokenTiming(
            token: String(text), tokenId: tokenId, startTime: startTime, endTime: endTime, confidence: confidence)
    }
}
