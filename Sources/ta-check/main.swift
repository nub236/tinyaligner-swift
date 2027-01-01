import Foundation
import TinyAligner

// ta-check --text <transcript-file>
// ta-check <audio> <transcript-file> [--dump <prefix>]
let args = CommandLine.arguments
guard args.count >= 3 else {
    print("usage: ta-check --text <transcript-file> | ta-check <audio> <transcript-file> [--dump <prefix>]")
    exit(2)
}

if args[1] == "--text" {
    do {
        let lexicon = try Lexicon.loadBundled()
        let transcript = try String(contentsOfFile: args[2], encoding: .utf8)
        let prepared = TextProcessor.prepare(transcript, lexicon: lexicon)
        for (i, tok) in prepared.tokens.enumerated() {
            let orig = i < prepared.originals.count ? prepared.originals[i] : ""
            let start = prepared.phones.count
            _ = start
            print("\(tok)\t[\(orig)]")
        }
        print("phones: \(prepared.phones.joined(separator: " "))")
        print("ids: \(prepared.phoneIds.count) counts: \(prepared.counts.count)")
    } catch {
        FileHandle.standardError.write(Data("error: \(error)\n".utf8))
        exit(1)
    }
    exit(0)
}

let audioURL = URL(fileURLWithPath: args[1])
let text = try String(contentsOfFile: args[2], encoding: .utf8)
let dumpIndex = args.firstIndex(of: "--dump")
let dumpPrefix = dumpIndex.flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil }

do {
    let start = Date()
    let engine = try TinyAlignerEngine.makeDefault()
    let loaded = Date()
    let result = try engine.align(audioURL: audioURL, transcript: text)
    let done = Date()
    let json = try JSONEncoder().encode(result)
    if let dumpPrefix {
        try json.write(to: URL(fileURLWithPath: dumpPrefix + "_result.json"))
    }
    if let s = String(data: json, encoding: .utf8) { print(s) }
    FileHandle.standardError.write(Data(String(format: "load %.2fs align %.2fs duration %.3fs words %d\n",
        loaded.timeIntervalSince(start), done.timeIntervalSince(loaded), result.duration, result.words.count).utf8))

    // Optional feature dump for cross-checking against the Python reference.
    if let dumpPrefix {
        let samples = try AudioProcessor.loadMono16k(url: audioURL)
        let f = AudioProcessor.logMel(samples)
        f.mel.withUnsafeBufferPointer { p in
            try? Data(buffer: p).write(to: URL(fileURLWithPath: dumpPrefix + "_swift_mel.f32"))
        }
        try "\(f.frames) \(AudioProcessor.nMels)".write(toFile: dumpPrefix + "_swift_mel_dims.txt", atomically: true, encoding: .utf8)
        let model = try AcousticModel.bundled()
        let lp = try model.logProbs(mel: f.mel, frames: f.frames)
        lp.data.withUnsafeBufferPointer { p in
            try? Data(buffer: p).write(to: URL(fileURLWithPath: dumpPrefix + "_swift_lp.f32"))
        }
        try "\(lp.timeSteps) \(lp.vocabSize)".write(toFile: dumpPrefix + "_swift_lp_dims.txt", atomically: true, encoding: .utf8)
    }
} catch {
    FileHandle.standardError.write(Data("error: \(error)\n".utf8))
    exit(1)
}
