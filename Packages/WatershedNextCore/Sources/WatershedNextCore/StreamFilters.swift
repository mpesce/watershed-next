import Foundation

/// Splits a streamed Qwen generation into reasoning and answer text.
///
/// The Qwen3.5/3.6 chat template ends the prompt with `<think>\n` when
/// thinking is on, so generation starts *inside* the reasoning block and the
/// model only emits the closing `</think>`. Tags can be split across chunks,
/// so a possible partial tag at the end of a chunk is held back.
public struct ReasoningSplitter: Sendable {
    public enum Piece: Equatable, Sendable {
        case reasoning(String)
        case content(String)
    }

    static let open = "<think>"
    static let close = "</think>"

    private(set) var inReasoning: Bool
    private var pending = ""
    private var atReasoningStart: Bool
    private var atContentStart = false

    public init(startsInReasoning: Bool) {
        inReasoning = startsInReasoning
        atReasoningStart = startsInReasoning
    }

    public mutating func feed(_ text: String) -> [Piece] {
        var buffer = pending + text
        pending = ""
        var out: [Piece] = []

        while !buffer.isEmpty {
            if inReasoning {
                if atReasoningStart {
                    // Tolerate the model re-emitting the opening tag (and the
                    // newline after it) that the template already supplied.
                    let trimmed = buffer.drop(while: { $0 == "\n" })
                    if trimmed.isEmpty || Self.open.hasPrefix(trimmed) && trimmed.count < Self.open.count {
                        pending = buffer
                        return out
                    }
                    if trimmed.hasPrefix(Self.open) {
                        buffer = String(trimmed.dropFirst(Self.open.count).drop(while: { $0 == "\n" }))
                    }
                    atReasoningStart = false
                    continue
                }
                if let r = buffer.range(of: Self.close) {
                    let before = String(buffer[..<r.lowerBound])
                    if !before.isEmpty { out.append(.reasoning(before)) }
                    buffer = String(buffer[r.upperBound...])
                    inReasoning = false
                    atContentStart = true
                    continue
                }
                let hold = partialSuffixLength(buffer, of: [Self.close])
                let emit = String(buffer.dropLast(hold))
                pending = String(buffer.suffix(hold))
                if !emit.isEmpty { out.append(.reasoning(emit)) }
                return out
            } else {
                if atContentStart {
                    let trimmed = String(buffer.drop(while: { $0 == "\n" }))
                    if trimmed.isEmpty { return out }
                    buffer = trimmed
                    atContentStart = false
                }
                out.append(.content(buffer))
                return out
            }
        }
        return out
    }

    /// Flush anything held back at end of generation.
    public mutating func finish() -> [Piece] {
        defer { pending = "" }
        guard !pending.isEmpty else { return [] }
        if inReasoning {
            // An unfinished "<think" at the very start is just reasoning text.
            return [.reasoning(pending)]
        }
        return [.content(pending)]
    }
}

/// Applies OpenAI `stop` sequences to streamed text, holding back a possible
/// partial match at the end of each chunk.
public struct StopSequenceMatcher: Sendable {
    let stops: [String]
    private var pending = ""

    public init(_ stops: [String]) {
        self.stops = stops.filter { !$0.isEmpty }
    }

    public var isActive: Bool { !stops.isEmpty }

    /// Returns the text safe to emit and whether a stop sequence was hit
    /// (in which case the text is everything before the stop sequence).
    public mutating func feed(_ text: String) -> (text: String, stopped: Bool) {
        guard isActive else { return (text, false) }
        let buffer = pending + text
        pending = ""
        var earliest: Range<String.Index>?
        for stop in stops {
            if let r = buffer.range(of: stop),
                earliest == nil || r.lowerBound < earliest!.lowerBound
            {
                earliest = r
            }
        }
        if let r = earliest {
            return (String(buffer[..<r.lowerBound]), true)
        }
        let hold = partialSuffixLength(buffer, of: stops)
        pending = String(buffer.suffix(hold))
        return (String(buffer.dropLast(hold)), false)
    }

    public mutating func finish() -> String {
        defer { pending = "" }
        return pending
    }
}

/// Length (in Characters) of the longest suffix of `text` that is a proper
/// prefix of one of `needles`.
func partialSuffixLength(_ text: String, of needles: [String]) -> Int {
    let maxLen = min(text.count, (needles.map(\.count).max() ?? 1) - 1)
    guard maxLen > 0 else { return 0 }
    for k in stride(from: maxLen, through: 1, by: -1) {
        let suffix = text.suffix(k)
        if needles.contains(where: { $0.count > k && $0.hasPrefix(suffix) }) {
            return k
        }
    }
    return 0
}
