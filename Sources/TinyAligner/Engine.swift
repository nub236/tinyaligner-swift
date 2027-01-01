import Foundation
import CoreML

public struct AlignedWord: Codable, Sendable, Equatable {
    /// Normalized spoken word (for example "two", "hundred", "dollars").
    public let word: String
    /// Original text this word came from (for example "$250").
    public let original: String
    public let start: Double
    public let end: Double
}

public struct PhoneSegment: Codable, Sendable, Equatable {
    public let phone: String
    public let start: Double
    public let end: Double
}

public struct AlignmentResult: Codable, Sendable {
    public let duration: Double
    public let words: [AlignedWord]
    public let phones: [PhoneSegment]
    public let tokens: [String]
    public let phoneNames: [String]
    public let phoneIds: [Int]
}

/// Everything the app calls: audio + transcript -> word and phone timestamps, on-device.
public final class TinyAlignerEngine {
    public let lexicon: Lexicon
    private let model: AcousticModel

    public init(lexicon: Lexicon, model: AcousticModel) {
        self.lexicon = lexicon
        self.model = model
    }

    public static func makeDefault(computeUnits: MLComputeUnits = .all) throws -> TinyAlignerEngine {
        let lexicon = try Lexicon.loadBundled()
        let model = try AcousticModel.bundled(computeUnits: computeUnits)
        return TinyAlignerEngine(lexicon: lexicon, model: model)
    }

    /// Align an audio file (any AVFoundation-readable format) with a transcript.
    public func align(audioURL: URL, transcript: String) throws -> AlignmentResult {
        let samples = try AudioProcessor.loadMono16k(url: audioURL)
        return try align(samples16k: samples, transcript: transcript)
    }

    /// Align mono float samples at any sample rate.
    public func align(samples: [Float], sampleRate: Double, transcript: String) throws -> AlignmentResult {
        let resampled = try AudioProcessor.convertToMono16k(samples, sampleRate: sampleRate)
        return try align(samples16k: resampled, transcript: transcript)
    }

    /// Align already-decoded 16 kHz mono float samples.
    public func align(samples16k: [Float], transcript: String) throws -> AlignmentResult {
        let clean = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { throw TinyAlignerError.emptyTranscript }
        guard !samples16k.isEmpty else { throw TinyAlignerError.emptyAudio }

        let prepared = TextProcessor.prepare(clean, lexicon: lexicon)
        guard !prepared.tokens.isEmpty, !prepared.phoneIds.isEmpty else {
            throw TinyAlignerError.emptyTranscript
        }

        let features = AudioProcessor.logMel(samples16k)
        let (logProbs, timeSteps, vocab) = try model.logProbsChunked(mel: features.mel, frames: features.frames)

        let framePhone = CTCAligner.forcedAlign(logProbs: logProbs, timeSteps: timeSteps,
                                                vocabSize: vocab, phoneIds: prepared.phoneIds,
                                                blankId: lexicon.blankId)
        let allSegments = CTCAligner.extractSegments(framePhoneIdx: framePhone, phones: prepared.phones)
        let phoneSegments = allSegments.filter { !$0.word.isEmpty }
        let wordIntervals = CTCAligner.buildWordIntervals(tokens: prepared.tokens,
                                                          phoneIntervals: phoneSegments,
                                                          tokenPhoneCounts: prepared.counts)
        var words: [AlignedWord] = []
        words.reserveCapacity(wordIntervals.count)
        for (i, w) in wordIntervals.enumerated() {
            let original = i < prepared.originals.count ? prepared.originals[i] : w.word
            words.append(AlignedWord(word: w.word, original: original, start: w.start, end: w.end))
        }
        let phones = phoneSegments.map { PhoneSegment(phone: $0.word, start: $0.start, end: $0.end) }
        return AlignmentResult(duration: features.duration, words: words, phones: phones,
                               tokens: prepared.tokens, phoneNames: prepared.phones, phoneIds: prepared.phoneIds)
    }
}
