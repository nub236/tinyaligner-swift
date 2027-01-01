import Foundation

public struct TimedToken: Codable, Sendable, Equatable {
    public let word: String
    public let start: Double
    public let end: Double
}

/// CTC forced alignment (Viterbi) and phone -> word timing grouping.
public enum CTCAligner {
    public static let outputFrameSeconds = 0.020

    /// Returns, for each output frame, the index of the phone it is aligned to (-1 = blank).
    public static func forcedAlign(logProbs: [Float], timeSteps: Int, vocabSize: Int,
                                   phoneIds: [Int], blankId: Int) -> [Int] {
        guard timeSteps > 0 else { return [] }
        var path: [Int] = [blankId]
        path.reserveCapacity(phoneIds.count * 2 + 1)
        for p in phoneIds {
            path.append(p)
            path.append(blankId)
        }
        let S = path.count
        let negInf: Double = -1e12
        var alpha = [Double](repeating: negInf, count: S)
        var newAlpha = [Double](repeating: negInf, count: S)
        alpha[0] = Double(logProbs[0 * vocabSize + blankId])
        if S > 1 { alpha[1] = Double(logProbs[0 * vocabSize + path[1]]) }
        var bp = [Int32](repeating: 0, count: timeSteps * S)

        for t in 1..<timeSteps {
            for s in 0..<S { newAlpha[s] = negInf }
            let row = t * vocabSize
            for s in 0..<S {
                var bestPrev = s
                var bestVal = alpha[s]
                if s > 0 && alpha[s - 1] > bestVal {
                    bestVal = alpha[s - 1]; bestPrev = s - 1
                }
                if s > 1 && path[s] != blankId && path[s] != path[s - 2] && alpha[s - 2] > bestVal {
                    bestVal = alpha[s - 2]; bestPrev = s - 2
                }
                newAlpha[s] = bestVal + Double(logProbs[row + path[s]])
                bp[t * S + s] = Int32(bestPrev)
            }
            swap(&alpha, &newAlpha)
        }

        var endState = S - 1
        if S > 1 && alpha[S - 2] > alpha[S - 1] { endState = S - 2 }
        var statePerFrame = [Int32](repeating: 0, count: timeSteps)
        var s = endState
        var t = timeSteps - 1
        while t >= 0 {
            statePerFrame[t] = Int32(s)
            s = Int(bp[t * S + s])
            t -= 1
        }
        var framePhone = [Int](repeating: -1, count: timeSteps)
        for t in 0..<timeSteps {
            let st = Int(statePerFrame[t])
            framePhone[t] = st % 2 == 0 ? -1 : (st - 1) >> 1
        }
        return framePhone
    }

    public static func extractSegments(framePhoneIdx: [Int], phones: [String],
                                       frameShift: Double = outputFrameSeconds) -> [TimedToken] {
        guard !framePhoneIdx.isEmpty else { return [] }
        var out: [TimedToken] = []
        var prev = framePhoneIdx[0]
        var startFrame = 0
        for t in 1..<framePhoneIdx.count {
            let idx = framePhoneIdx[t]
            if idx != prev {
                let name = prev >= 0 && prev < phones.count ? phones[prev] : ""
                out.append(TimedToken(word: name, start: Double(startFrame) * frameShift, end: Double(t) * frameShift))
                startFrame = t
                prev = idx
            }
        }
        let name = prev >= 0 && prev < phones.count ? phones[prev] : ""
        out.append(TimedToken(word: name, start: Double(startFrame) * frameShift,
                              end: Double(framePhoneIdx.count) * frameShift))
        return out
    }

    public static func buildWordIntervals(tokens: [String], phoneIntervals: [TimedToken],
                                          tokenPhoneCounts: [Int]) -> [TimedToken] {
        var out: [TimedToken] = []
        var phoneOffset = 1
        func startTime(_ idx: Int) -> Double {
            if idx < 0 || idx >= phoneIntervals.count { return 0 }
            return phoneIntervals[idx].start
        }
        func endTime(_ idx: Int) -> Double {
            if idx < 0 { return 0 }
            if idx >= phoneIntervals.count { return phoneIntervals.last?.end ?? 0 }
            return phoneIntervals[idx].end
        }
        for (i, tok) in tokens.enumerated() {
            let n = i < tokenPhoneCounts.count ? tokenPhoneCounts[i] : 1
            out.append(TimedToken(word: tok,
                                  start: startTime(phoneOffset - 1),
                                  end: endTime(phoneOffset + n - 2)))
            phoneOffset += n
        }
        return out
    }
}
