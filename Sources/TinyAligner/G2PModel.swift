import Foundation

/// Neural G2P fallback (Kyubyong/g2p, G2P-EN): character embedding ->
/// GRU encoder -> GRU decoder -> linear projection. Ported from its NumPy
/// inference code; weights come from checkpoint20.npz via tools/build_g2p_weights.py.
///
/// Only used for words missing from the bundled lexicon.
public final class G2PModel: @unchecked Sendable {
    static let graphemes = ["<pad>", "<unk>", "</s>"] + Array("abcdefghijklmnopqrstuvwxyz").map(String.init)
    static let phonemes: [String] = ["<pad>", "<unk>", "<s>", "</s>",
        "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0",
        "AO1", "AO2", "AW0", "AW1", "AW2", "AY0", "AY1", "AY2", "B", "CH", "D", "DH",
        "EH0", "EH1", "EH2", "ER0", "ER1", "ER2", "EY0", "EY1",
        "EY2", "F", "G", "HH",
        "IH0", "IH1", "IH2", "IY0", "IY1", "IY2", "JH", "K", "L",
        "M", "N", "NG", "OW0", "OW1",
        "OW2", "OY0", "OY1", "OY2", "P", "R", "S", "SH", "T", "TH",
        "UH0", "UH1", "UH2", "UW",
        "UW0", "UW1", "UW2", "V", "W", "Y", "Z", "ZH"]

    static let hidden = 256
    static let emb = 256
    static let maxDecodeSteps = 20
    static let eosPhoneId = 3  // </s>

    // All row-major, matching the flat layout written by build_g2p_weights.py.
    private let encEmb: [Float]      // 29 * 256
    private let encWih: [Float]      // 768 * 256
    private let encWhh: [Float]      // 768 * 256
    private let encBih: [Float]      // 768
    private let encBhh: [Float]      // 768
    private let decEmb: [Float]      // 74 * 256
    private let decWih: [Float]      // 768 * 256
    private let decWhh: [Float]      // 768 * 256
    private let decBih: [Float]      // 768
    private let decBhh: [Float]      // 768
    private let fcW: [Float]         // 74 * 256
    private let fcB: [Float]         // 74

    static let shared: G2PModel? = {
        try? G2PModel.bundled()
    }()

    public static func bundled() throws -> G2PModel {
        guard let url = Bundle.module.url(forResource: "g2p_weights", withExtension: "bin") else {
            throw TinyAlignerError.missingResource("g2p_weights.bin")
        }
        return try G2PModel(data: Data(contentsOf: url))
    }

    public init(data: Data) throws {
        let g = G2PModel.self
        let expected = (g.graphemes.count * g.emb)
            + 2 * (3 * g.hidden * g.emb) + 2 * (3 * g.hidden)
            + (g.phonemes.count * g.emb)
            + 2 * (3 * g.hidden * g.hidden) + 2 * (3 * g.hidden)
            + (g.phonemes.count * g.hidden) + g.phonemes.count
        guard data.count == expected * MemoryLayout<Float>.size else {
            throw TinyAlignerError.missingResource("g2p_weights.bin (bad size)")
        }
        let floats: [Float] = data.withUnsafeBytes { raw in
            let buf = raw.bindMemory(to: Float32.self)
            return buf.map { Float($0) }
        }
        var off = 0
        func take(_ n: Int) -> [Float] {
            let slice = Array(floats[off..<(off + n)])
            off += n
            return slice
        }
        encEmb = take(g.graphemes.count * g.emb)
        encWih = take(3 * g.hidden * g.emb)
        encWhh = take(3 * g.hidden * g.hidden)
        encBih = take(3 * g.hidden)
        encBhh = take(3 * g.hidden)
        decEmb = take(g.phonemes.count * g.emb)
        decWih = take(3 * g.hidden * g.emb)
        decWhh = take(3 * g.hidden * g.hidden)
        decBih = take(3 * g.hidden)
        decBhh = take(3 * g.hidden)
        fcW = take(g.phonemes.count * g.hidden)
        fcB = take(g.phonemes.count)
    }

    /// Predict stress-kept ARPAbet phones for a word (same as g2p.py predict()).
    public func predict(_ word: String) -> [String] {
        let g = G2PModel.self
        let hSize = g.hidden
        let inSize = g.emb

        // Encode: embedding lookup over chars + </s>.
        var h = [Float](repeating: 0, count: hSize)
        let chars = word.lowercased().map(String.init) + ["</s>"]
        for ch in chars {
            let id = g.graphemes.firstIndex(of: String(ch)) ?? 1  // <unk>
            let x = Array(encEmb[(id * inSize)..<((id + 1) * inSize)])
            h = gruCell(x: x, h: h, wIh: encWih, wHh: encWhh, bIh: encBih, bHh: encBhh)
        }

        // Decode up to 20 steps starting from <s> (id 2).
        var preds: [Int] = []
        var dec = Array(decEmb[(2 * inSize)..<(3 * inSize)])
        let pHidden = g.phonemes.count
        for _ in 0..<g.maxDecodeSteps {
            h = gruCell(x: dec, h: h, wIh: decWih, wHh: decWhh, bIh: decBih, bHh: decBhh)
            // logits = fcW * h + fcB
            var best = 0
            var bestVal = -Float.greatestFiniteMagnitude
            for j in 0..<pHidden {
                var sum = fcB[j]
                let row = j * hSize
                for i in 0..<hSize { sum += fcW[row + i] * h[i] }
                if sum > bestVal {
                    bestVal = sum
                    best = j
                }
            }
            if best == g.eosPhoneId { break }
            preds.append(best)
            dec = Array(decEmb[(best * inSize)..<((best + 1) * inSize)])
        }
        return preds.map { g.phonemes[$0] }
    }

    /// One GRU step. Gate order is [r, z, n] (PyTorch/NumPy order).
    private func gruCell(x: [Float], h: [Float],
                         wIh: [Float], wHh: [Float], bIh: [Float], bHh: [Float]) -> [Float] {
        let H = G2PModel.hidden
        let I = G2PModel.emb
        let gates = 3 * H
        var r = [Float](repeating: 0, count: H)
        var z = [Float](repeating: 0, count: H)
        var nIh = [Float](repeating: 0, count: H)
        var nHh = [Float](repeating: 0, count: H)

        for o in 0..<gates {
            let rowI = o * I
            var s = bIh[o]
            for i in 0..<I { s += wIh[rowI + i] * x[i] }
            let rowH = o * H
            var sh = bHh[o]
            for i in 0..<H { sh += wHh[rowH + i] * h[i] }
            if o < H {
                r[o] = 1 / (1 + exp(-(s + sh)))
            } else if o < 2 * H {
                z[o - H] = 1 / (1 + exp(-(s + sh)))
            } else {
                nIh[o - 2 * H] = s
                nHh[o - 2 * H] = sh
            }
        }

        var hNext = [Float](repeating: 0, count: H)
        for k in 0..<H {
            let n = tanh(nIh[k] + r[k] * nHh[k])
            hNext[k] = (1 - z[k]) * n + z[k] * h[k]
        }
        return hNext
    }
}
