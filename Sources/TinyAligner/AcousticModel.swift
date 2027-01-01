import Foundation
import CoreML

/// Core ML wrapper for the TinyAligner acoustic model.
/// Input:  mel [1, T, 40] float32
/// Output: log_probs [T, 1, 258] float32
public final class AcousticModel {
    public let vocabSize: Int
    private let model: MLModel

    public static func bundledPackageURL() throws -> URL {
        guard let url = Bundle.module.url(forResource: "TinyAligner", withExtension: "mlpackage") else {
            throw TinyAlignerError.missingResource("TinyAligner.mlpackage")
        }
        return url
    }

    public init(packageURL: URL, computeUnits: MLComputeUnits = .all) throws {
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        let ext = packageURL.pathExtension
        let loadURL: URL
        if ext == "mlmodelc" {
            loadURL = packageURL
        } else {
            // Compile once and cache the compiled model next to the app's caches.
            let fm = FileManager.default
            let caches = try fm.url(forPackageName: "TinyAligner")
            let compiled = caches.appendingPathComponent("TinyAligner.mlmodelc")
            if fm.fileExists(atPath: compiled.path) {
                loadURL = compiled
            } else {
                let tmp = try MLModel.compileModel(at: packageURL)
                try? fm.removeItem(at: compiled)
                try fm.copyItem(at: tmp, to: compiled)
                loadURL = compiled
            }
        }
        do {
            self.model = try MLModel(contentsOf: loadURL, configuration: config)
        } catch {
            throw TinyAlignerError.modelFailed(error.localizedDescription)
        }
        // Infer vocabulary size from the output description.
        if let desc = self.model.modelDescription.outputDescriptionsByName["log_probs"]?.multiArrayConstraint {
            self.vocabSize = desc.shape.last?.intValue ?? 258
        } else {
            self.vocabSize = 258
        }
    }

    public static func bundled(computeUnits: MLComputeUnits = .all) throws -> AcousticModel {
        try AcousticModel(packageURL: try bundledPackageURL(), computeUnits: computeUnits)
    }

    /// Run the model on the whole input as one call.
    /// Note: Core ML's GRU path gets much slower than linear on long inputs
    /// (323 s audio = 29 s, but 10 s chunks = 0.9 s total). Prefer logProbsChunked.
    public func logProbs(mel: [Float], frames: Int) throws -> (data: [Float], timeSteps: Int, vocabSize: Int) {
        try predict(mel: mel, frames: frames)
    }

    /// Run the model in fixed-size chunks over the frame axis and stitch the
    /// outputs together. The mel features and CMVN are still computed once over
    /// the whole utterance; each chunk has a small overlap so the conv edges
    /// match the full-sequence result.
    public func logProbsChunked(mel: [Float], frames: Int,
                                chunkFrames: Int = 1200, overlapFrames: Int = 20)
        throws -> (data: [Float], timeSteps: Int, vocabSize: Int) {
        guard frames > 0 else { throw TinyAlignerError.emptyAudio }
        let nMels = AudioProcessor.nMels
        if frames <= chunkFrames { return try predict(mel: mel, frames: frames) }

        var out: [Float] = []
        var t = 0
        var totalOut = 0
        var vocab = vocabSize
        while t < frames {
            let end = min(t + chunkFrames, frames)
            let extStart = max(0, t - overlapFrames)
            let extEnd = min(frames, end + overlapFrames)
            let extFrames = extEnd - extStart
            let slice = Array(mel[(extStart * nMels)..<(extEnd * nMels)])
            let (cdata, cT, cV) = try predict(mel: slice, frames: extFrames)
            vocab = cV
            // Output frame j corresponds to input frame extStart + 2*j.
            let jStart = (t - extStart + 1) / 2
            let jEnd = min(cT, (end - extStart + 1) / 2)
            if jEnd > jStart {
                let from = jStart * cV
                let to = jEnd * cV
                out.append(contentsOf: cdata[from..<to])
                totalOut += jEnd - jStart
            }
            t = end
        }
        return (out, totalOut, vocab)
    }

    private func predict(mel: [Float], frames: Int) throws -> (data: [Float], timeSteps: Int, vocabSize: Int) {
        guard frames > 0 else { throw TinyAlignerError.emptyAudio }
        let shape: [NSNumber] = [1, NSNumber(value: frames), NSNumber(value: AudioProcessor.nMels)]
        let arr = try MLMultiArray(shape: shape, dataType: .float32)
        let dst = arr.dataPointer.bindMemory(to: Float.self, capacity: mel.count)
        mel.withUnsafeBufferPointer { src in
            dst.update(from: src.baseAddress!, count: mel.count)
        }
        let input = try MLDictionaryFeatureProvider(dictionary: ["mel": MLFeatureValue(multiArray: arr)])
        let output: MLFeatureProvider
        do {
            output = try model.prediction(from: input)
        } catch {
            throw TinyAlignerError.modelFailed(error.localizedDescription)
        }
        guard let out = output.featureValue(for: "log_probs")?.multiArrayValue else {
            throw TinyAlignerError.modelFailed("missing log_probs output")
        }
        // Output may be [T,1,V] or [1,T,V]; both flatten to row-major [T*V].
        let V = out.shape.last?.intValue ?? vocabSize
        let total = out.count
        let T = total / V
        var data = [Float](repeating: 0, count: total)
        if out.dataType == .float32 {
            let src = out.dataPointer.bindMemory(to: Float.self, capacity: total)
            data.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress!.update(from: src, count: total)
            }
        } else if out.dataType == .float16 {
            let src = out.dataPointer.bindMemory(to: Float16.self, capacity: total)
            for i in 0..<total { data[i] = Float(src[i]) }
        } else {
            for i in 0..<total { data[i] = out[i].floatValue }
        }
        return (data, T, V)
    }
}

private extension FileManager {
    func url(forPackageName name: String) throws -> URL {
        let base = try url(for: .applicationSupportDirectory, in: .userDomainMask,
                           appropriateFor: nil, create: true)
        let dir = base.appendingPathComponent(name, isDirectory: true)
        try createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }
}
