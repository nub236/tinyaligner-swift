import Foundation

/// One spoken word after normalization, with the original text it came from.
/// Example: "$250" -> [("two", "$250"), ("hundred", "$250"), ("fifty", "$250"), ("dollars", "$250")]
public struct SpokenWord: Sendable, Equatable {
    public let text: String
    public let original: String
    public init(text: String, original: String) {
        self.text = text
        self.original = original
    }
}

/// Text normalization rules: numbers, currency, dates, times, ordinals,
/// decimals, percentages, abbreviations, acronyms, contractions and punctuation.
public enum TextNormalizer {
    static let small: [String] = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                                  "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
                                  "seventeen", "eighteen", "nineteen"]
    static let tens: [String] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

    static let abbreviations: [String: String] = [
        "mr": "mister", "mrs": "missus", "ms": "miz", "dr": "doctor", "prof": "professor",
        "st": "saint", "jr": "junior", "sr": "senior", "vs": "versus", "etc": "et cetera",
        "inc": "incorporated", "ltd": "limited", "co": "company", "dept": "department",
        "fig": "figure", "no": "number", "vol": "volume", "pp": "pages", "approx": "approximately",
        "jan": "january", "feb": "february", "mar": "march", "apr": "april", "jun": "june",
        "jul": "july", "aug": "august", "sep": "september", "sept": "september", "oct": "october",
        "nov": "november", "dec": "december", "mon": "monday", "tue": "tuesday", "tues": "tuesday",
        "wed": "wednesday", "thu": "thursday", "thur": "thursday", "thurs": "thursday",
        "fri": "friday", "sat": "saturday", "sun": "sunday",
        "e.g": "for example", "i.e": "that is",
    ]

    static let courseAbbrev: [String: String] = [:]

    public static func expand(_ input: String) -> [SpokenWord] {
        var out: [SpokenWord] = []
        let pieces = input.split(whereSeparator: { $0.isWhitespace })
        // Track multi-dot abbreviations like "e.g." by simple token handling.
        for piece in pieces {
            let raw = String(piece)
            expandToken(raw, into: &out)
        }
        return out
    }

    private static func stripOuter(_ s: String) -> String {
        var t = s
        let trimSet = CharacterSet(charactersIn: "\"'“”‘’()[]{}<>.,;:!?—–-")
        while let f = t.unicodeScalars.first, trimSet.contains(f) { t.removeFirst() }
        while let l = t.unicodeScalars.last, trimSet.contains(l) { t.removeLast() }
        return t
    }

    private static func expandToken(_ rawToken: String, into out: inout [SpokenWord]) {
        let rawCurly = rawToken.replacingOccurrences(of: "’", with: "'")
        // Keep trailing period for abbreviation detection (Dr., etc.), trim other outer punctuation.
        let trimmed = rawCurly.trimmingCharacters(in: CharacterSet(charactersIn: "\"'“”‘’()[]{}<>—–"))
        if trimmed.isEmpty { return }
        let core = trimmed.trimmingCharacters(in: CharacterSet(charactersIn: ",;:!?"))

        // e.g. / i.e.
        let lower = core.lowercased()
        let lowerNoDot = lower.hasSuffix(".") ? String(lower.dropLast()) : lower
        if let expanded = abbreviations[lowerNoDot], lowerNoDot.contains(".") || lower.hasSuffix(".") || !core.contains(".") || core == lowerNoDot {
            // Single-word abbreviations only apply when written with a period or known short form
            // that is not a normal word (no, st, etc). "no" alone stays "no".
            if ["no", "st", "co", "mar", "sat", "sun", "wed", "fig", "vol"].contains(lowerNoDot) && !lower.hasSuffix(".") {
                // fall through to normal word
            } else {
                let words = expanded.split(separator: " ").map(String.init)
                for w in words { out.append(SpokenWord(text: w, original: stripOuter(core))) }
                return
            }
        }

        // Multi-dot abbreviations with internal dots, e.g. "e.g." handled by tokenizer differently.
        let token = stripOuter(core)

        // Percent
        if token.hasSuffix("%"), let value = Double(token.dropLast().replacingOccurrences(of: ",", with: "")) {
            let words = numberWords(token.dropLast().replacingOccurrences(of: ",", with: "")) + ["percent"]
            _ = value
            for w in words { out.append(SpokenWord(text: w, original: token)) }
            return
        }

        // Currency
        if let first = token.first, "$€£".contains(first) {
            let rest = String(token.dropFirst()).replacingOccurrences(of: ",", with: "")
            let unit = first == "$" ? "dollar" : (first == "€" ? "euro" : "pound")
            let plural = unit + "s"
            if let amount = Double(rest) {
                let whole = Int(amount)
                let cents = Int((amount - Double(whole)) * 100 + 0.5)
                var words = numberWords(String(whole))
                words.append(whole == 1 ? unit : plural)
                if cents > 0 {
                    words += numberWords(String(cents))
                    words.append(cents == 1 ? "cent" : "cents")
                }
                for w in words { out.append(SpokenWord(text: w, original: token)) }
                return
            }
        }

        // Ordinal digits: 1st, 2nd, 3rd, 4th
        if let w = ordinalWords(token) {
            for x in w { out.append(SpokenWord(text: x, original: token)) }
            return
        }

        // Time HH:MM
        if token.contains(":"), !token.contains("/") {
            let parts = token.split(separator: ":")
            if parts.count == 2, let h = Int(parts[0]), let m = Int(parts[1]), h >= 0, h <= 24, m >= 0, m < 60 {
                var words = numberWords(String(h))
                if m == 0 {
                    words.append("o'clock")
                } else if m < 10 {
                    words.append("oh"); words += numberWords(String(m))
                } else {
                    words += numberWords(String(m))
                }
                for x in words { out.append(SpokenWord(text: x, original: token)) }
                return
            }
        }

        // Date MM/DD/YYYY or DD-MM-YYYY
        if token.contains("/") || (token.contains("-") && token.allSatisfy { $0.isNumber || $0 == "-" }) {
            let sep: Character = token.contains("/") ? "/" : "-"
            let parts = token.split(separator: sep)
            if parts.count == 3, let a = Int(parts[0]), let b = Int(parts[1]), let c = Int(parts[2]) {
                var words: [String] = []
                if sep == "/" && a >= 1 && a <= 12 {
                    words.append(monthNames[a - 1])
                    words += ordinalDay(b)
                    words += yearWords(c)
                } else {
                    words += ordinalDay(a)
                    words.append(monthNames[min(max(b - 1, 0), 11)])
                    words += yearWords(c)
                }
                for x in words { out.append(SpokenWord(text: x, original: token)) }
                return
            }
        }

        // Decimal numbers
        if token.contains("."), token.allSatisfy({ $0.isNumber || $0 == "." || $0 == "," }), token.filter({ $0 == "." }).count == 1 {
            let parts = token.split(separator: ".")
            if parts.count == 2, let _ = Int(parts[0]) {
                var words = numberWords(String(parts[0]))
                words.append("point")
                for ch in parts[1] { if let d = ch.wholeNumberValue { words.append(small[d]) } }
                for x in words { out.append(SpokenWord(text: x, original: token)) }
                return
            }
        }

        // Plain integer (with optional commas) or 4 digit year
        let digitsOnly = token.replacingOccurrences(of: ",", with: "")
        if !digitsOnly.isEmpty, digitsOnly.allSatisfy({ $0.isNumber }) {
            if digitsOnly.count == 4, let y = Int(digitsOnly), y >= 1100, y <= 2099 {
                let words = yearWords(y)
                for x in words { out.append(SpokenWord(text: x, original: token)) }
            } else {
                for x in numberWords(digitsOnly) { out.append(SpokenWord(text: x, original: token)) }
            }
            return
        }

        // Hyphenated words: split into parts (keep original raw token)
        if token.contains("-") && token.contains(where: { $0.isLetter }) {
            let parts = token.split(separator: "-").map(String.init).filter { !$0.isEmpty }
            if parts.count > 1 {
                for p in parts {
                    let sub = p.replacingOccurrences(of: "'", with: "'")
                    out.append(SpokenWord(text: sub, original: token))
                }
                return
            }
        }

        // Ordinary word / contraction / acronym: strip non-word outer characters
        let cleaned = token.trimmingCharacters(in: CharacterSet(charactersIn: "`~^*_=+|\\/"))
        if cleaned.isEmpty { return }
        out.append(SpokenWord(text: cleaned, original: stripOuter(core)))
    }

    static let monthNames = ["january", "february", "march", "april", "may", "june", "july",
                             "august", "september", "october", "november", "december"]

    static func ordinalDay(_ d: Int) -> [String] {
        let suffix: String
        switch d % 100 {
        case 11, 12, 13: suffix = "th"
        default:
            switch d % 10 {
            case 1: suffix = "st"
            case 2: suffix = "nd"
            case 3: suffix = "rd"
            default: suffix = "th"
            }
        }
        var w = cardinal(d)
        if let last = w.popLast() { w.append(ordinalWord(last)) } else { w = ["zeroth"] }
        _ = suffix
        return w
    }

    static func yearWords(_ y: Int) -> [String] {
        if y >= 2000 && y <= 2009 { return ["two", "thousand"] + (y == 2000 ? [] : [small[y - 2000]]) }
        if y >= 2010 && y <= 2099 { return ["twenty"] + cardinal(y - 2000) }
        if y >= 1100 && y <= 1999 {
            let hi = y / 100, lo = y % 100
            if lo == 0 { return cardinal(hi) + ["hundred"] }
            if lo < 10 { return cardinal(hi) + ["oh"] + cardinal(lo) }
            return cardinal(hi) + cardinal(lo)
        }
        return cardinal(y)
    }

    static func cardinal(_ n: Int) -> [String] {
        if n < 0 { return ["minus"] + cardinal(-n) }
        if n < 20 { return [small[n]] }
        if n < 100 {
            let t = n / 10, r = n % 10
            return r == 0 ? [tens[t]] : [tens[t], small[r]]
        }
        if n < 1000 {
            let h = n / 100, r = n % 100
            var w = [small[h], "hundred"]
            if r > 0 { w += cardinal(r) }
            return w
        }
        let scales: [(Int, String)] = [(1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand")]
        for (value, name) in scales where n >= value {
            let q = n / value, r = n % value
            var w = cardinal(q) + [name]
            if r > 0 { w += cardinal(r) }
            return w
        }
        return cardinal(n)
    }

    static func ordinalWord(_ w: String) -> String {
        switch w {
        case "one": return "first"
        case "two": return "second"
        case "three": return "third"
        case "five": return "fifth"
        case "eight": return "eighth"
        case "nine": return "ninth"
        case "twelve": return "twelfth"
        case "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety":
            return String(w.dropLast()) + "ieth"
        default:
            if w.hasSuffix("y") { return String(w.dropLast()) + "ieth" }
            return w + "th"
        }
    }

    static func ordinalWords(_ token: String) -> [String]? {
        let lower = token.lowercased()
        for suf in ["st", "nd", "rd", "th"] where lower.hasSuffix(suf) {
            let numPart = String(lower.dropLast(2))
            guard !numPart.isEmpty, numPart.allSatisfy({ $0.isNumber }), let n = Int(numPart) else { return nil }
            var w = cardinal(n)
            guard let last = w.popLast() else { return nil }
            w.append(ordinalWord(last))
            return w
        }
        return nil
    }

    static func numberWords(_ s: String) -> [String] {
        let clean = s.replacingOccurrences(of: ",", with: "")
        if clean.contains(".") {
            let parts = clean.split(separator: ".")
            guard let first = parts.first, let n = Int(first) else { return [] }
            var w = cardinal(n) + ["point"]
            if parts.count > 1 { for ch in parts[1] { if let d = ch.wholeNumberValue { w.append(small[d]) } } }
            return w
        }
        guard let n = Int(clean) else {
            return clean.compactMap { ch in ch.wholeNumberValue.map { small[$0] } }
        }
        return cardinal(n)
    }
}

/// TinyAligner text branch: normalized words -> stress-stripped ARPAbet phones -> phone IDs.
public enum TextProcessor {
    public struct Prepared: Sendable {
        public let tokens: [String]
        public let originals: [String]
        public let phones: [String]
        public let phoneIds: [Int]
        public let counts: [Int]
    }

    public static func prepare(_ transcript: String, lexicon: Lexicon) -> Prepared {
        let spoken = TextNormalizer.expand(transcript)
        var tokens: [String] = []
        var originals: [String] = []
        var phones: [String] = []
        var counts: [Int] = []
        for (i, w) in spoken.enumerated() {
            let prev = i > 0 ? spoken[i - 1].text : ""
            let next = i + 1 < spoken.count ? spoken[i + 1].text : ""
            let p = phonesFor(w.text, prev: prev, next: next, lexicon: lexicon)
            tokens.append(w.text)
            originals.append(w.original)
            counts.append(p.count)
            phones.append(contentsOf: p)
        }
        var allPhones: [String] = []
        if let sil = lexicon.silId, let silName = lexicon.idx2phone[sil] { allPhones.append(silName) }
        allPhones.append(contentsOf: phones)
        if let sil = lexicon.silId, let silName = lexicon.idx2phone[sil] { allPhones.append(silName) }
        let ids = allPhones.map { lexicon.phone2idx[$0] ?? lexicon.unkId }
        return Prepared(tokens: tokens, originals: originals, phones: allPhones, phoneIds: ids, counts: counts)
    }

    public static func phonesFor(_ word: String, prev: String = "", next: String = "", lexicon: Lexicon) -> [String] {
        if let ov = HomographResolver.resolve(word: word, prev: prev, next: next, lexicon: lexicon) {
            return ov
        }
        let upper = word.uppercased()
        if let p = lexicon.words[upper] { return p }
        // Possessive / plural fallback: strip 's
        if upper.hasSuffix("'S"), let base = lexicon.words[String(upper.dropLast(2))] {
            return base + ["Z"]
        }
        if upper.hasSuffix("S'"), let base = lexicon.words[String(upper.dropLast(2))] {
            return base + ["Z"]
        }
        // Acronym / initialism: all caps, short, each letter in lexicon
        let letters = Array(word)
        if word.count >= 2 && word.count <= 5, word == word.uppercased(), letters.allSatisfy({ $0.isLetter }) {
            var out: [String] = []
            for ch in letters {
                if let p = lexicon.words[String(ch)] { out.append(contentsOf: p) } else { out = []; break }
            }
            if !out.isEmpty { return out }
        }
        // Unknown: G2P heuristic fallback
        return G2P.pronounce(word, lexicon: lexicon)
    }
}

/// Small context override table for common heteronyms (read, refuse, live, lead, ...).
public enum HomographResolver {
    static let presentReadNext: Set<String> = ["a", "an", "the", "it", "this", "that", "these", "those", "my", "your",
                                               "his", "her", "its", "our", "their", "every", "each", "books", "book",
                                               "newspapers", "paper", "papers", "aloud", "to", "and", "or", "with"]
    static let pastMarkers: Set<String> = ["yesterday", "last", "ago", "already", "before", "earlier", "once"]
    static let modal: Set<String> = ["to", "will", "would", "can", "could", "should", "shall", "may", "might", "must",
                                     "do", "does", "did", "don't", "doesn't", "didn't", "not", "never", "often",
                                     "usually", "always", "cannot", "can't", "won't"]
    static let articles: Set<String> = ["a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her",
                                        "its", "our", "their", "some", "any", "no"]
    static let beVerbs: Set<String> = ["is", "are", "was", "were", "be", "been", "being", "very", "so", "too", "quite", "more", "most"]

    static func resolve(word: String, prev: String, next: String, lexicon: Lexicon) -> [String]? {
        let w = word.uppercased()
        let p = prev.lowercased(), n = next.lowercased()
        func seq(_ s: String) -> [String]? {
            let parts = s.split(separator: " ").map(String.init)
            guard parts.allSatisfy({ lexicon.phone2idx[$0] != nil }) else { return nil }
            return parts
        }
        switch w {
        case "READ":
            if pastMarkers.contains(n) || pastMarkers.contains(p) { return lexicon.words["READ"] }
            if presentReadNext.contains(n) || modal.contains(p) || n.hasSuffix("s") || n.hasSuffix("ing") {
                return seq("R IY D")
            }
            // Pronoun before "read" with past marker handled above; default present.
            if ["i", "we", "you", "they", "he", "she", "it"].contains(p) && !pastMarkers.contains(n) {
                return seq("R IY D")
            }
            return lexicon.words["READ"]
        case "REFUSE":
            if modal.contains(p) || n == "to" { return seq("R IH F Y UW Z") }
            if articles.contains(p) || n == "of" { return seq("R EH F Y UW S") }
            return seq("R IH F Y UW Z")
        case "LIVE":
            let liveAdjNext: Set<String> = ["music", "show", "broadcast", "performance", "stream", "audience", "band",
                                            "concert", "album", "recording", "television", "tv", "event", "animals",
                                            "bait", "oak", "wire", "stock"]
            if liveAdjNext.contains(n) { return seq("L AY V") }
            return seq("L IH V")
        case "LEAD":
            if modal.contains(p) || ["to", "the", "a", "an", "them", "us", "me", "him", "her", "people", "you", "way"].contains(n) {
                return seq("L IY D")
            }
            return seq("L EH D")
        case "CLOSE":
            if beVerbs.contains(p) || ["friends", "family", "relative", "call"].contains(n) { return seq("K L OW S") }
            if ["to", "the", "a", "your", "my", "it", "them", "door", "window"].contains(n) || modal.contains(p) {
                return seq("K L OW Z")
            }
            return seq("K L OW Z")
        case "PRESENT":
            if modal.contains(p) || n == "to" { return seq("P R IY Z EH N T") }
            return seq("P R EH Z AH N T")
        case "RECORD":
            if articles.contains(p) || n == "of" { return seq("R EH K ER D") }
            return seq("R IH K AO R D")
        case "OBJECT":
            if modal.contains(p) || p == "to" { return seq("AH B JH EH K T") }
            return seq("AA B JH EH K T")
        case "USE":
            if articles.contains(p) || n == "of" { return seq("Y UW S") }
            return seq("Y UW Z")
        case "WIND":
            if modal.contains(p) || ["to", "up", "down", "around", "through"].contains(n) { return seq("W AY N D") }
            return seq("W IH N D")
        case "BASS":
            if ["guitar", "player", "guitars", "line", "clef", "voice"].contains(n) { return seq("B EY S") }
            return seq("B AE S")
        case "DESERT":
            if modal.contains(p) || n == "to" { return seq("D IH Z ER T") }
            return seq("D EH Z ER T")
        case "TEAR":
            if articles.contains(p) { return seq("T IH R") }
            return seq("T EH R")
        case "WOUND":
            if modal.contains(p) || ["around", "up"].contains(n) { return seq("W AW N D") }
            return seq("W UW N D")
        case "MINUTE":
            return seq("M IH N AH T")
        default:
            return nil
        }
    }
}

/// Lightweight G2P fallback for words missing from the dictionary.
/// Letter/digraph rules -> stress-stripped ARPAbet phones known to TinyAligner.
public enum G2P {
    static let digraphs: [(String, [String])] = [
        ("TION", ["SH", "AH", "N"]), ("SION", ["ZH", "AH", "N"]), ("OUGH", ["AO"]),
        ("CH", ["CH"]), ("SH", ["SH"]), ("TH", ["TH"]), ("PH", ["F"]), ("WH", ["W"]), ("CK", ["K"]),
        ("NG", ["NG"]), ("QU", ["K", "W"]), ("EE", ["IY"]), ("OO", ["UW"]), ("EA", ["IY"]),
        ("AI", ["EY"]), ("AY", ["EY"]), ("OA", ["OW"]), ("OU", ["AW"]), ("OW", ["OW"]),
        ("OI", ["OY"]), ("OY", ["OY"]), ("AU", ["AO"]), ("AW", ["AO"]), ("ER", ["ER"]),
        ("IR", ["ER"]), ("UR", ["ER"]), ("AR", ["AA", "R"]), ("OR", ["AO", "R"]),
    ]
    static let single: [Character: [String]] = [
        "A": ["AE"], "B": ["B"], "C": ["K"], "D": ["D"], "E": ["EH"], "F": ["F"], "G": ["G"],
        "H": ["HH"], "I": ["IH"], "J": ["JH"], "K": ["K"], "L": ["L"], "M": ["M"], "N": ["N"],
        "O": ["AA"], "P": ["P"], "Q": ["K"], "R": ["R"], "S": ["S"], "T": ["T"], "U": ["AH"],
        "V": ["V"], "W": ["W"], "X": ["K", "S"], "Y": ["Y"], "Z": ["Z"],
    ]

    public static func pronounce(_ word: String, lexicon: Lexicon) -> [String] {
        if let model = G2PModel.shared {
            let raw = model.predict(word)
            var out: [String] = []
            for p in raw {
                var s = p
                if let last = s.last, last.isNumber { s.removeLast() }
                if lexicon.phone2idx[s] != nil { out.append(s) }
            }
            if !out.isEmpty { return out }
        }
        return rulePronounce(word, lexicon: lexicon)
    }

    /// Rule-based fallback, used only if the neural weights are missing or fail.
    static func rulePronounce(_ word: String, lexicon: Lexicon) -> [String] {
        let letters = Array(word.uppercased().filter { $0.isLetter })
        if letters.isEmpty { return [lexicon.idx2phone[lexicon.unkId] ?? "<unk>"] }
        var out: [String] = []
        var i = 0
        let s = String(letters)
        while i < letters.count {
            var matched = false
            // try 4,3,2 letter rules
            for len in stride(from: min(4, letters.count - i), through: 2, by: -1) {
                let start = s.index(s.startIndex, offsetBy: i)
                let end = s.index(start, offsetBy: len)
                let piece = String(s[start..<end])
                if let rule = digraphs.first(where: { $0.0 == piece }) {
                    out.append(contentsOf: rule.1); i += len; matched = true; break
                }
            }
            if matched { continue }
            if let p = single[letters[i]] { out.append(contentsOf: p) }
            i += 1
        }
        let known = out.filter { lexicon.phone2idx[$0] != nil }
        if known.isEmpty { return [lexicon.idx2phone[lexicon.unkId] ?? "<unk>"] }
        return known
    }
}
