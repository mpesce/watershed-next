import Foundation

// MARK: - Requests

/// `POST /v1/chat/completions` request body (the subset we act on; unknown
/// fields are ignored).
public struct ChatCompletionRequest: Decodable, Sendable {
    public var model: String?
    public var messages: [ChatMessage]
    public var stream: Bool?
    public var streamOptions: StreamOptions?
    public var maxTokens: Int?
    public var maxCompletionTokens: Int?
    public var temperature: Double?
    public var topP: Double?
    public var topK: Int?
    public var minP: Double?
    public var presencePenalty: Double?
    public var frequencyPenalty: Double?
    public var repetitionPenalty: Double?
    public var seed: UInt64?
    public var stop: StopSequences?
    public var tools: [JSON]?
    public var toolChoice: JSON?
    /// Extra variables for the chat template, e.g. `{"enable_thinking": false}`
    /// (same convention as vLLM / llama.cpp / mlx_lm.server).
    public var chatTemplateKwargs: [String: JSON]?
    /// `"parsed"` (default): thinking goes in `reasoning_content`.
    /// `"none"`: thinking is left inline in `content` as `<think>...</think>`.
    public var reasoningFormat: String?
    /// OpenAI-style effort: none / minimal / low / medium / high / xhigh. Qwen4 has off, low,
    /// high and xhigh; see `PreparedChat.effort`.
    public var reasoningEffort: String?
    /// The undecoded request body, set by the server: tool schemas and tool-call arguments are
    /// re-read from it in their original key order, which the Qwen4 prompt format preserves.
    public var rawBody: Data? = nil

    public struct StreamOptions: Decodable, Sendable {
        public var includeUsage: Bool?
        enum CodingKeys: String, CodingKey { case includeUsage = "include_usage" }
    }

    enum CodingKeys: String, CodingKey {
        case model, messages, stream, temperature, seed, stop, tools
        case streamOptions = "stream_options"
        case maxTokens = "max_tokens"
        case maxCompletionTokens = "max_completion_tokens"
        case topP = "top_p"
        case topK = "top_k"
        case minP = "min_p"
        case presencePenalty = "presence_penalty"
        case frequencyPenalty = "frequency_penalty"
        case repetitionPenalty = "repetition_penalty"
        case toolChoice = "tool_choice"
        case chatTemplateKwargs = "chat_template_kwargs"
        case reasoningFormat = "reasoning_format"
        case reasoningEffort = "reasoning_effort"
    }
}

public struct StopSequences: Decodable, Sendable {
    public var values: [String]
    public init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if let s = try? c.decode(String.self) {
            values = [s]
        } else {
            values = try c.decode([String].self)
        }
    }
}

public struct ChatMessage: Decodable, Sendable {
    public var role: String
    public var content: MessageContent?
    public var name: String?
    public var toolCalls: [RequestToolCall]?
    public var toolCallId: String?
    public var reasoningContent: String?

    enum CodingKeys: String, CodingKey {
        case role, content, name
        case toolCalls = "tool_calls"
        case toolCallId = "tool_call_id"
        case reasoningContent = "reasoning_content"
        case reasoning
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        role = try c.decode(String.self, forKey: .role)
        content = try c.decodeIfPresent(MessageContent.self, forKey: .content)
        name = try c.decodeIfPresent(String.self, forKey: .name)
        toolCalls = try c.decodeIfPresent([RequestToolCall].self, forKey: .toolCalls)
        toolCallId = try c.decodeIfPresent(String.self, forKey: .toolCallId)
        // Accept both `reasoning_content` (DeepSeek/vLLM) and `reasoning` (OpenRouter).
        reasoningContent =
            try c.decodeIfPresent(String.self, forKey: .reasoningContent)
            ?? c.decodeIfPresent(String.self, forKey: .reasoning)
    }
}

/// Message content: either a plain string or an array of content parts.
public enum MessageContent: Decodable, Sendable {
    case text(String)
    case parts([ContentPart])

    public struct ContentPart: Decodable, Sendable {
        public var type: String
        public var text: String?
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if let s = try? c.decode(String.self) {
            self = .text(s)
        } else {
            self = .parts(try c.decode([ContentPart].self))
        }
    }
}

public struct RequestToolCall: Decodable, Sendable {
    public var id: String?
    public var type: String?
    public var function: Function

    public struct Function: Decodable, Sendable {
        public var name: String
        /// OpenAI sends arguments as a JSON-encoded string; some clients send an object.
        public var arguments: JSON?
    }
}

// MARK: - Responses

public struct ChatCompletionResponse: Encodable, Sendable {
    public var id: String
    public var object = "chat.completion"
    public var created: Int
    public var model: String
    public var choices: [Choice]
    public var usage: Usage

    public struct Choice: Encodable, Sendable {
        public var index = 0
        public var message: ResponseMessage
        public var finishReason: String

        enum CodingKeys: String, CodingKey {
            case index, message
            case finishReason = "finish_reason"
        }
    }
}

public struct ResponseMessage: Encodable, Sendable {
    public var role = "assistant"
    public var content: String?
    public var reasoningContent: String?
    public var toolCalls: [ResponseToolCall]?

    enum CodingKeys: String, CodingKey {
        case role, content
        case reasoningContent = "reasoning_content"
        case toolCalls = "tool_calls"
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(role, forKey: .role)
        // OpenAI always sends `content`, as null when there is none.
        try c.encode(content, forKey: .content)
        try c.encodeIfPresent(reasoningContent, forKey: .reasoningContent)
        try c.encodeIfPresent(toolCalls, forKey: .toolCalls)
    }
}

public struct ResponseToolCall: Encodable, Sendable {
    /// Only set in streaming deltas.
    public var index: Int?
    public var id: String
    public var type = "function"
    public var function: Function

    public struct Function: Encodable, Sendable {
        public var name: String
        public var arguments: String
    }
}

public struct Usage: Encodable, Sendable {
    public var promptTokens: Int
    public var completionTokens: Int
    /// Prompt tokens served from the prompt cache instead of being processed.
    public var cachedTokens: Int?
    public var totalTokens: Int { promptTokens + completionTokens }

    public init(promptTokens: Int, completionTokens: Int, cachedTokens: Int? = nil) {
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.cachedTokens = cachedTokens
    }

    enum CodingKeys: String, CodingKey {
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
        case totalTokens = "total_tokens"
        case promptTokensDetails = "prompt_tokens_details"
    }

    struct Details: Encodable {
        var cachedTokens: Int
        enum CodingKeys: String, CodingKey { case cachedTokens = "cached_tokens" }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(promptTokens, forKey: .promptTokens)
        try c.encode(completionTokens, forKey: .completionTokens)
        try c.encode(totalTokens, forKey: .totalTokens)
        if let cachedTokens {
            try c.encode(Details(cachedTokens: cachedTokens), forKey: .promptTokensDetails)
        }
    }
}

public struct ChatCompletionChunk: Encodable, Sendable {
    public var id: String
    public var object = "chat.completion.chunk"
    public var created: Int
    public var model: String
    public var choices: [Choice]
    public var usage: Usage?

    public struct Choice: Encodable, Sendable {
        public var index = 0
        public var delta: Delta
        public var finishReason: String?

        enum CodingKeys: String, CodingKey {
            case index, delta
            case finishReason = "finish_reason"
        }

        public func encode(to encoder: Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(index, forKey: .index)
            try c.encode(delta, forKey: .delta)
            try c.encode(finishReason, forKey: .finishReason)  // explicit null
        }
    }

    public struct Delta: Encodable, Sendable {
        public var role: String?
        public var content: String?
        public var reasoningContent: String?
        public var toolCalls: [ResponseToolCall]?

        public init(
            role: String? = nil, content: String? = nil, reasoningContent: String? = nil,
            toolCalls: [ResponseToolCall]? = nil
        ) {
            self.role = role
            self.content = content
            self.reasoningContent = reasoningContent
            self.toolCalls = toolCalls
        }

        enum CodingKeys: String, CodingKey {
            case role, content
            case reasoningContent = "reasoning_content"
            case toolCalls = "tool_calls"
        }
    }
}

public struct ModelList: Encodable, Sendable {
    public var object = "list"
    public var data: [ModelInfo]

    public struct ModelInfo: Encodable, Sendable {
        public var id: String
        public var object = "model"
        public var created: Int
        public var ownedBy: String
        /// Context limit (vLLM's field name; also read by several clients).
        public var maxModelLen: Int?

        enum CodingKeys: String, CodingKey {
            case id, object, created
            case ownedBy = "owned_by"
            case maxModelLen = "max_model_len"
        }
    }
}

public struct APIErrorBody: Encodable, Sendable {
    public var error: Detail

    public struct Detail: Encodable, Sendable {
        public var message: String
        public var type: String
        public var code: String?
    }

    public init(message: String, type: String, code: String? = nil) {
        error = Detail(message: message, type: type, code: code)
    }
}
