import Foundation

/// Pulls Qwen4 tool calls out of streamed answer text, as the model's own parser
/// (`parse_assistant_response_ids` in encoding_qwen4.py) reads them:
///
///     <tool_call>
///     <function=NAME>
///     <parameter=KEY>
///     VALUE
///     </parameter>
///     </function>
///     </tool_call>
///
/// The answer text is what precedes the first `<tool_call>`; text between or after calls is
/// dropped. Each parameter value is parsed as JSON, falling back to the raw string. A call whose
/// markup doesn't parse (or never closes) is passed through as answer text rather than lost.
public struct ToolCallExtractor: Sendable {
    public enum Piece: Equatable, Sendable {
        case content(String)
        case call(name: String, arguments: String)
    }

    static let open = "<tool_call>"
    static let close = "</tool_call>"

    private var pending = ""
    private var inCall = false
    private var sawCall = false

    public init() {}

    public mutating func feed(_ text: String) -> [Piece] {
        var buffer = pending + text
        pending = ""
        var out: [Piece] = []
        while !buffer.isEmpty {
            if inCall {
                guard let r = buffer.range(of: Self.close) else {
                    pending = buffer
                    return out
                }
                out.append(Self.parse(String(buffer[..<r.lowerBound])))
                buffer = String(buffer[r.upperBound...])
                inCall = false
            } else if let r = buffer.range(of: Self.open) {
                if !sawCall, r.lowerBound > buffer.startIndex {
                    out.append(.content(String(buffer[..<r.lowerBound])))
                }
                buffer = String(buffer[r.upperBound...])
                inCall = true
                sawCall = true
            } else {
                let hold = partialSuffixLength(buffer, of: [Self.open])
                if !sawCall, buffer.count > hold { out.append(.content(String(buffer.dropLast(hold)))) }
                pending = String(buffer.suffix(hold))
                return out
            }
        }
        return out
    }

    public mutating func finish() -> [Piece] {
        defer { pending = "" }
        if inCall { return [.content(Self.open + pending)] }
        if !sawCall, !pending.isEmpty { return [.content(pending)] }
        return []
    }

    private static let callPattern = try! NSRegularExpression(
        pattern: #"^\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n$"#, options: [.dotMatchesLineSeparators])
    /// encoding_qwen4.py's `_PARAMETER_RE`, plus empty values. The official encoder writes an empty
    /// value as `<parameter=x>\n\n</parameter>`, but the model sometimes writes `<parameter=x>\n</parameter>`
    /// (for example an edit tool's empty `newString` when deleting a line). The reference pattern needs
    /// a newline on each side of the value, so it reads that form's value as running on to the end of the
    /// *next* parameter, or drops it when it's the last one. The lazy optional group tries "no value"
    /// first, which matches only when `</parameter>` follows the opening tag directly; every other
    /// input parses as the reference parses it. Same fix as llama.cpp #33772.
    private static let parameterPattern = try! NSRegularExpression(
        pattern: #"(?:^|\r?\n)<parameter=(.*?)>(?:\r?\n)?(?:(.*?)\r?\n)??</parameter>"#,
        options: [.dotMatchesLineSeparators])

    /// `inner` is the text between `<tool_call>` and `</tool_call>`.
    static func parse(_ inner: String) -> Piece {
        let ns = inner as NSString
        guard let m = callPattern.firstMatch(in: inner, range: NSRange(location: 0, length: ns.length)) else {
            return .content(open + inner + close)
        }
        let name = ns.substring(with: m.range(at: 1))
        let body = ns.substring(with: m.range(at: 2))
        let bns = body as NSString
        var args: [(String, OrderedJSON)] = []
        for p in parameterPattern.matches(in: body, range: NSRange(location: 0, length: bns.length)) {
            let key = bns.substring(with: p.range(at: 1))
            let v = p.range(at: 2)
            let raw = v.location == NSNotFound ? "" : bns.substring(with: v)  // no value group: empty
            let value = OrderedJSON.parse(raw) ?? .string(raw)
            if let i = args.firstIndex(where: { $0.0 == key }) {
                args[i].1 = value  // a Python dict keeps the first position and the last value
            } else {
                args.append((key, value))
            }
        }
        return .call(name: name, arguments: OrderedJSON.object(args).compact)
    }
}
