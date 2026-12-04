import Foundation

/// An OpenAI chat request turned into the engine's chat JSON (see `q4e_encode_chat`), following
/// the model's official encoder (encoding_qwen4.py): thinking controls, tool normalisation,
/// argument rendering and tool-result ordering.
struct ChatPrompt {
    /// "off", "low", "high" or "xhigh".
    var effort: String
    var chatJSON: String

    var thinkingEnabled: Bool { effort != "off" }

    init(_ request: ChatCompletionRequest) throws {
        guard !request.messages.isEmpty else {
            throw EngineError.badRequest("`messages` must not be empty")
        }
        effort = try Self.resolveEffort(request)
        let raw = request.rawBody.flatMap { OrderedJSON.parse($0) }
        let rawMessages = raw?["messages"]?.arrayValue

        var messages: [[String: Any]] = []
        for (i, message) in request.messages.enumerated() {
            let role = message.role == "developer" ? "system" : message.role
            guard ["system", "user", "assistant", "tool"].contains(role) else {
                throw EngineError.badRequest("Unsupported message role '\(message.role)'")
            }
            var out: [String: Any] = ["role": role, "content": try Self.text(of: message.content)]
            if role == "assistant", let reasoning = message.reasoningContent {
                out["reasoning"] = reasoning
            }
            if let calls = message.toolCalls, !calls.isEmpty {
                let rawCalls = rawMessages.flatMap { i < $0.count ? $0[i]["tool_calls"]?.arrayValue : nil }
                out["tool_calls"] = calls.enumerated().map { k, call -> [String: Any] in
                    let rawArgs = rawCalls.flatMap { k < $0.count ? $0[k]["function"]?["arguments"] : nil }
                    return ["name": call.function.name, "arguments": Self.arguments(rawArgs, call.function.arguments)]
                }
                out["ids"] = calls.map { $0.id ?? "" }
            }
            if role == "tool", let id = message.toolCallId { out["tool_call_id"] = id }
            messages.append(out)
        }
        messages = Self.reorderToolResults(messages)
        for i in messages.indices {
            messages[i]["ids"] = nil
            messages[i]["tool_call_id"] = nil
        }

        var tools: [String] = []
        let toolChoiceNone = request.toolChoice?.stringValue == "none"
        if let requestTools = request.tools, !requestTools.isEmpty, !toolChoiceNone {
            let ordered = raw?["tools"]?.arrayValue ?? requestTools.map { OrderedJSON.from($0) }
            tools = ordered.map { Self.normalizeTool($0).pythonDumps }
        }

        let chat: [String: Any] = [
            "effort": effort, "messages": messages, "tools_json": tools, "generation_prompt": true,
        ]
        let data = try JSONSerialization.data(withJSONObject: chat)
        chatJSON = String(decoding: data, as: UTF8.self)
    }

    /// The official THINKING_MAPPING over (enable_thinking, reasoning_effort). The effort may come
    /// from `chat_template_kwargs.reasoning_effort` (Qwen's names) or OpenAI's top-level
    /// `reasoning_effort` (none / minimal → off, medium → high).
    static func resolveEffort(_ request: ChatCompletionRequest) throws -> String {
        let kwargs = request.chatTemplateKwargs ?? [:]
        var enable: Bool?
        if let v = kwargs["enable_thinking"], v != .null {
            guard let b = v.boolValue else {
                throw EngineError.badRequest("enable_thinking must be true or false")
            }
            enable = b
        }
        var effort = kwargs["reasoning_effort"]?.stringValue ?? request.reasoningEffort
        if let e = effort?.lowercased() {
            switch e {
            case "none", "minimal", "off": effort = "off"
            case "low": effort = "low"
            case "medium", "high": effort = "high"
            case "xhigh": effort = "xhigh"
            default:
                throw EngineError.badRequest(
                    "Unsupported reasoning_effort '\(e)'; use off, low, high or xhigh (or none, minimal, medium).")
            }
        }
        switch (enable, effort) {
        case (nil, nil), (true?, nil): return "high"
        case (false?, nil), (false?, "off"?): return "off"
        case (nil, let e?): return e
        case (true?, let e?) where e != "off": return e
        default:
            throw EngineError.badRequest(
                "Conflicting thinking settings: enable_thinking=\(enable.map(String.init) ?? "null"), reasoning_effort=\(effort ?? "null")"
            )
        }
    }

    static func text(of content: MessageContent?) throws -> String {
        switch content {
        case nil:
            return ""
        case .text(let s):
            return s
        case .parts(let parts):
            var texts: [String] = []
            for part in parts {
                switch part.type {
                case "text", "input_text":
                    texts.append(part.text ?? "")
                default:
                    throw EngineError.badRequest(
                        "Content type '\(part.type)' is not supported; this server is text-only.")
                }
            }
            return texts.joined()
        }
    }

    /// `_normalize_arguments` then `_as_text`: ordered (key, value text) pairs. Strings are used
    /// verbatim; other values as `json.dumps(v, ensure_ascii=False)`.
    static func arguments(_ raw: OrderedJSON?, _ decoded: JSON?) -> [[String]] {
        var value = raw ?? decoded.map { OrderedJSON.from($0) }
        if case .string(let s)? = value {
            let t = s.trimmingCharacters(in: .whitespacesAndNewlines)
            if t.isEmpty { return [] }
            guard let parsed = OrderedJSON.parse(t) else { return [["", s]] }
            value = parsed
        }
        var pairs: [(String, OrderedJSON)] = []
        switch value {
        case .object(let o)?: pairs = o
        case .array(let a)?:
            for item in a { if case .object(let o) = item { pairs += o } }
        case nil, .null?: return []
        case let v?: return [["", v.asText]]
        }
        return pairs.map { [$0.0, $0.1.asText] }
    }

    static func normalizeTool(_ t: OrderedJSON) -> OrderedJSON {
        if t["type"]?.stringValue == "function", t["function"] != nil { return t }
        if let fn = t["function"] { return .object([("type", .string("function")), ("function", fn)]) }
        return .object([("type", .string("function")), ("function", t)])
    }

    /// `_reorder_tool_results`: each run of tool messages is put in the order of the preceding
    /// assistant's tool calls, matched by id; a run with any unmatched id is left as is.
    static func reorderToolResults(_ messages: [[String: Any]]) -> [[String: Any]] {
        var out: [[String: Any]] = []
        var index: [String: Int] = [:]
        var i = 0
        while i < messages.count {
            let m = messages[i]
            let role = m["role"] as? String
            if role == "assistant" {
                index = [:]
                for (k, id) in ((m["ids"] as? [String]) ?? []).enumerated() where !id.isEmpty && index[id] == nil {
                    index[id] = k + 1
                }
            }
            guard role == "tool" else {
                out.append(m)
                i += 1
                continue
            }
            var run: [(Int?, Int, [String: Any])] = []
            var unresolved = false
            var off = 0
            while i < messages.count, messages[i]["role"] as? String == "tool" {
                let id = messages[i]["tool_call_id"] as? String
                let pos = id.flatMap { index[$0] }
                if pos == nil { unresolved = true }
                run.append((pos, off, messages[i]))
                off += 1
                i += 1
            }
            if !unresolved { run.sort { ($0.0!, $0.1) < ($1.0!, $1.1) } }
            out += run.map { $0.2 }
        }
        return out
    }
}

extension OrderedJSON {
    /// `_as_text`: a string as is, anything else as Python's json.dumps.
    var asText: String {
        if case .string(let s) = self { return s }
        return pythonDumps
    }

    /// From the order-losing `JSON` (keys sorted): the fallback when no raw body is available.
    static func from(_ j: JSON) -> OrderedJSON {
        switch j {
        case .null: return .null
        case .bool(let b): return .bool(b)
        case .int(let i): return .number(String(i))
        case .double(let d): return .number(String(d))
        case .string(let s): return .string(s)
        case .array(let a): return .array(a.map(from))
        case .object(let o): return .object(o.keys.sorted().map { ($0, from(o[$0]!)) })
        }
    }
}
