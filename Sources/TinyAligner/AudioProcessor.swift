import Foundation
import AVFoundation
import Accelerate

public struct AudioFeatures: Sendable {
    public let mel: [Float]      // row-major [frames * 40]
    public let frames: Int
    public let duration: Double
}

/// Audio branch: decode -> mono 16 kHz float PCM -> 40-d log-Mel -> per-utterance CMVN.
public enum AudioProcessor {
    public static let sampleRate = 16000
    public static let nMels = 40
    public static let winLength = 400
    public static let hopLength = 160
    public static let nFFT = 512
    public static let fMin: Float = 80
    public static let fMax: Float = 7600

    // MARK: - Loading

    public static func loadMono16k(url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        let chunk: AVAudioFrameCount = 8192
        guard let inBuf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: chunk) else {
            throw TinyAlignerError.emptyAudio
        }
        var mono: [Float] = []
        let ch = Int(format.channelCount)
        if format.commonFormat == .pcmFormatFloat32 {
            let total = file.length
            mono.reserveCapacity(Int(total))
            while file.framePosition < total {
                inBuf.frameLength = 0
                let remaining = AVAudioFrameCount(min(Int64(chunk), total - file.framePosition))
                try file.read(into: inBuf, frameCount: remaining)
                let n = Int(inBuf.frameLength)
                if n == 0 { break }
                if let data = inBuf.floatChannelData {
                    for i in 0..<n {
                        var v: Float = 0
                        for c in 0..<ch { v += data[c][i] }
                        mono.append(v / Float(ch))
                    }
                }
            }
        }
        guard !mono.isEmpty else { throw TinyAlignerError.emptyAudio }
        if format.sampleRate == Double(sampleRate) { return mono }
        guard let monoFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: format.sampleRate,
                                             channels: 1, interleaved: false),
              let buf = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: AVAudioFrameCount(mono.count))
        else { return mono }
        buf.frameLength = AVAudioFrameCount(mono.count)
        mono.withUnsafeBufferPointer { src in
            if let dst = buf.floatChannelData?[0] { dst.update(from: src.baseAddress!, count: mono.count) }
        }
        return try convertToMono16k(buf, from: monoFormat)
    }

    public static func convertToMono16k(_ samples: [Float], sampleRate: Double) throws -> [Float] {
        if sampleRate == Double(AudioProcessor.sampleRate) { return samples }
        guard let inFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate,
                                           channels: 1, interleaved: false),
              let buf = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: AVAudioFrameCount(samples.count))
        else { throw TinyAlignerError.emptyAudio }
        buf.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { src in
            if let dst = buf.floatChannelData?[0] {
                dst.update(from: src.baseAddress!, count: samples.count)
            }
        }
        return try convertToMono16k(buf, from: inFormat)
    }

    static func convertToMono16k(_ inBuf: AVAudioPCMBuffer, from inFormat: AVAudioFormat) throws -> [Float] {
        if inFormat.sampleRate == Double(sampleRate), inFormat.channelCount == 1,
           inFormat.commonFormat == .pcmFormatFloat32, let data = inBuf.floatChannelData?[0] {
            return Array(UnsafeBufferPointer(start: data, count: Int(inBuf.frameLength)))
        }
        guard let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate),
                                         channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: inFormat, to: target)
        else { throw TinyAlignerError.emptyAudio }
        let ratio = Double(sampleRate) / inFormat.sampleRate
        let capacity = AVAudioFrameCount(Double(inBuf.frameLength) * ratio) + 2048
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else {
            throw TinyAlignerError.emptyAudio
        }
        var consumed = false
        var convError: NSError?
        converter.convert(to: outBuf, error: &convError) { _, status in
            if consumed {
                status.pointee = .endOfStream
                return nil
            }
            consumed = true
            status.pointee = .haveData
            return inBuf
        }
        if let convError { throw convError }
        guard let data = outBuf.floatChannelData?[0] else { throw TinyAlignerError.emptyAudio }
        return Array(UnsafeBufferPointer(start: data, count: Int(outBuf.frameLength)))
    }

    // MARK: - Features

    static func hzToMel(_ hz: Float) -> Float { 2595 * log10(1 + hz / 700) }
    static func melToHz(_ mel: Float) -> Float { 700 * (pow(10, mel / 2595) - 1) }

    static let melFilterbank: [[Float]] = {
        let nFreqs = nFFT / 2 + 1
        let melMin = hzToMel(fMin), melMax = hzToMel(fMax)
        var bins = [Int]()
        for i in 0..<(nMels + 2) {
            let mel = melMin + (Float(i) / Float(nMels + 1)) * (melMax - melMin)
            let hz = melToHz(mel)
            bins.append(Int(floor(Float(nFFT + 1) * hz / Float(sampleRate))))
        }
        var filters = [[Float]]()
        for m in 1...nMels {
            var f = [Float](repeating: 0, count: nFreqs)
            let left = bins[m - 1], center = bins[m], right = bins[m + 1]
            if center > left {
                for k in left..<center where k >= 0 && k < nFreqs {
                    f[k] = Float(k - left) / Float(center - left)
                }
            }
            if right > center {
                for k in center..<right where k >= 0 && k < nFreqs {
                    f[k] = Float(right - k) / Float(right - center)
                }
            }
            filters.append(f)
        }
        return filters
    }()

    static let window: [Float] = {
        var w = [Float](repeating: 0, count: winLength)
        let denom = Float(winLength - 1)
        for n in 0..<winLength {
            w[n] = 0.5 - 0.5 * cos(2 * .pi * Float(n) / denom)
        }
        return w
    }()

    static func reflectPad(_ signal: [Float], _ pad: Int) -> [Float] {
        let n = signal.count
        if n == 0 { return [] }
        var out = [Float](repeating: 0, count: n + 2 * pad)
        for i in 0..<out.count {
            var idx = i - pad
            while idx < 0 || idx >= n {
                if idx < 0 { idx = -idx }
                if idx >= n { idx = 2 * n - 2 - idx }
            }
            out[i] = signal[idx]
        }
        return out
    }

    /// In-place radix-2 FFT (n must be a power of 2).
    static func fft(_ real: inout [Float], _ imag: inout [Float]) {
        let n = real.count
        var j = 0
        for i in 1..<n {
            var bit = n >> 1
            while j & bit != 0 { j ^= bit; bit >>= 1 }
            j ^= bit
            if i < j {
                real.swapAt(i, j)
                imag.swapAt(i, j)
            }
        }
        var len = 2
        while len <= n {
            let ang = -2.0 * Float.pi / Float(len)
            let wlenReal = cos(ang), wlenImag = sin(ang)
            var i = 0
            while i < n {
                var wReal: Float = 1, wImag: Float = 0
                let half = len / 2
                for k in 0..<half {
                    let uReal = real[i + k], uImag = imag[i + k]
                    let vReal = real[i + k + half] * wReal - imag[i + k + half] * wImag
                    let vImag = real[i + k + half] * wImag + imag[i + k + half] * wReal
                    real[i + k] = uReal + vReal
                    imag[i + k] = uImag + vImag
                    real[i + k + half] = uReal - vReal
                    imag[i + k + half] = uImag - vImag
                    let nextWReal = wReal * wlenReal - wImag * wlenImag
                    wImag = wReal * wlenImag + wImag * wlenReal
                    wReal = nextWReal
                    _ = k
                }
                i += len
            }
            len <<= 1
        }
    }

    public static func logMel(_ samples16k: [Float]) -> AudioFeatures {
        guard !samples16k.isEmpty else {
            return AudioFeatures(mel: [], frames: 0, duration: 0)
        }
        let padded = reflectPad(samples16k, nFFT / 2)
        let nFrames = max(1, (padded.count - nFFT) / hopLength + 1)
        let nFreqs = nFFT / 2 + 1
        var mel = [Float](repeating: 0, count: nFrames * nMels)
        var real = [Float](repeating: 0, count: nFFT)
        var imag = [Float](repeating: 0, count: nFFT)
        var power = [Float](repeating: 0, count: nFreqs)
        let filters = melFilterbank
        let win = window

        for t in 0..<nFrames {
            let start = t * hopLength
            for i in 0..<nFFT {
                if i < winLength {
                    real[i] = padded[start + i] * win[i]
                } else {
                    real[i] = 0
                }
                imag[i] = 0
            }
            fft(&real, &imag)
            for k in 0..<nFreqs {
                power[k] = real[k] * real[k] + imag[k] * imag[k]
            }
            for m in 0..<nMels {
                let filter = filters[m]
                var e: Float = 0
                for k in 0..<nFreqs { e += power[k] * filter[k] }
                mel[t * nMels + m] = log(e + 1e-6)
            }
        }

        // Per-utterance CMVN
        var sum: Double = 0
        for v in mel { sum += Double(v) }
        let mean = Float(sum / Double(mel.count))
        var varSum: Double = 0
        for v in mel { let d = Double(v - mean); varSum += d * d }
        let std = Float(sqrt(varSum / Double(mel.count)))
        let denom = std + 1e-5
        for i in 0..<mel.count { mel[i] = (mel[i] - mean) / denom }
        return AudioFeatures(mel: mel, frames: nFrames, duration: Double(samples16k.count) / Double(sampleRate))
    }
}
