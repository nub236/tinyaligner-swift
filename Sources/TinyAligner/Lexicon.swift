import Foundation

/// English pronunciation lexicon + phone vocabulary used by TinyAligner.
public struct Lexicon: Sendable {
    public let words: [String: [String]]
    public let phone2idx: [String: Int]
    public let idx2phone: [Int: String]
    public let blankId: Int
    public let unkId: Int
    public let silId: Int?

    struct Raw: Decodable {
        let lexicon: [String: [String]]
        let phone2idx: [String: Int]
        let idx2phone: [String: String]
    }

    public init(data: Data) throws {
        let raw = try JSONDecoder().decode(Raw.self, from: data)
        var words: [String: [String]] = [:]
        words.reserveCapacity(raw.lexicon.count)
        for (k, v) in raw.lexicon { words[k.uppercased()] = v }
        self.words = words
        self.phone2idx = raw.phone2idx
        var idx: [Int: String] = [:]
        for (k, v) in raw.idx2phone { if let i = Int(k) { idx[i] = v } }
        self.idx2phone = idx
        self.blankId = raw.phone2idx["<blank>"] ?? 0
        self.unkId = raw.phone2idx["<unk>"] ?? 0
        self.silId = raw.phone2idx["sil"]
    }

    public static func loadBundled() throws -> Lexicon {
        guard let url = Bundle.module.url(forResource: "lexicon_en", withExtension: "json") else {
            throw TinyAlignerError.missingResource("lexicon_en.json")
        }
        return try Lexicon(data: Data(contentsOf: url))
    }
}

public enum TinyAlignerError: Error, LocalizedError, CustomStringConvertible {
    case missingResource(String)
    case emptyTranscript
    case emptyAudio
    case modelFailed(String)

    public var description: String {
        switch self {
        case .missingResource(let n): return "Missing bundled resource: \(n)"
        case .emptyTranscript: return "Transcript is empty."
        case .emptyAudio: return "Audio is empty."
        case .modelFailed(let m): return "Model failed: \(m)"
        }
    }
    public var errorDescription: String? { description }
}
