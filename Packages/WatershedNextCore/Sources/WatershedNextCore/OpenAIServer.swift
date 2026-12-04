import Foundation

/// Things the UI may want to show.
public enum ServerEvent: Sendable {
    case listener(HTTPServer.State)
    case request(method: String, path: String, remote: String, status: Int)
    case generationStarted(promptTokens: Int)
    case generationFinished(GenerationSummary)
    case generationFailed(String)
}

/// OpenAI-compatible HTTP API in front of an `InferenceEngine`.
///
///   GET  /v1/models
///   POST /v1/chat/completions   (stream or not)
///   GET  /health
public final class OpenAIServer: @unchecked Sendable {
    public static let defaultPort: UInt16 = 33335

    public let engine: InferenceEngine
    private var http: HTTPServer!
    private let onEvent: @Sendable (ServerEvent) -> Void
    private let apiKey: @Sendable () -> String?
    private let created = Int(Date().timeIntervalSince1970)

    public init(
        engine: InferenceEngine,
        port: UInt16 = OpenAIServer.defaultPort,
        apiKey: @escaping @Sendable () -> String? = { nil },
        onEvent: @escaping @Sendable (ServerEvent) -> Void = { _ in }
    ) {
        self.engine = engine
        self.apiKey = apiKey
        self.onEvent = onEvent
        self.http = HTTPServer(
            port: port,
            onStateChange: { state in onEvent(.listener(state)) },
            handler: { [unowned self] request, writer in
                await self.handle(request, writer)
            })
    }

    public var port: UInt16 { http.port }

    public func start() throws { try http.start() }
    public func stop() { http.stop() }

    // MARK: Routing

    private func handle(_ request: HTTPRequest, _ writer: HTTPResponseWriter) async {
        let status = await route(request, writer)
        onEvent(.request(method: request.method, path: request.path, remote: request.remote, status: status))
    }

    private func route(_ request: HTTPRequest, _ writer: HTTPResponseWriter) async -> Int {
        if request.method == "OPTIONS" {
            await writer.respond(status: 204)
            return 204
        }

        var path = request.path
        while path.count > 1 && path.hasSuffix("/") { path.removeLast() }

        if path == "/" || path == "/health" {
            return await health(writer)
        }

        if let key = apiKey(), !key.isEmpty {
            let auth = request.headers["authorization"] ?? ""
            let presented = auth.lowercased().hasPrefix("bearer ") ? String(auth.dropFirst(7)) : ""
            guard presented == key else {
                return await error(writer, 401, "Invalid or missing API key", type: "authentication_error")
            }
        }

        switch (request.method, path) {
        case ("GET", "/v1/models"), ("GET", "/models"):
            await writer.respondJSON(ModelList(data: [await modelInfo()]))
            return 200
        case ("GET", _) where path.hasPrefix("/v1/models/"):
            let id = String(path.dropFirst("/v1/models/".count))
            guard id == engine.config.modelID else {
                return await error(writer, 404, "Model '\(id)' not found", type: "invalid_request_error")
            }
            await writer.respondJSON(await modelInfo())
            return 200
        case ("POST", "/v1/chat/completions"), ("POST", "/chat/completions"):
            return await chatCompletions(request, writer)
        case (_, "/v1/chat/completions"), (_, "/v1/models"):
            return await error(writer, 405, "Method not allowed", type: "invalid_request_error")
        default:
            return await error(writer, 404, "No route for \(request.method) \(path)", type: "invalid_request_error")
        }
    }

    private func modelInfo() async -> ModelList.ModelInfo {
        .init(
            id: engine.config.modelID, created: created, ownedBy: "qwen",
            maxModelLen: await engine.effectiveContextLength)
    }

    private func health(_ writer: HTTPResponseWriter) async -> Int {
        struct Health: Encodable {
            var status: String
            var model: String
            var contextLength: Int
            var configuredContextLength: Int
            var queued: Int
            var backgroundGPU: Bool?
            /// nominal / fair / serious / critical. Phones throttle the GPU
            /// hard at "serious" (decode roughly halves).
            var thermalState: String
            var memory: Memory
            struct Memory: Encodable {
                /// Metal memory the engine has allocated (weights are mapped, not counted).
                var gpuAllocatedBytes: Int
                var appAvailableBytes: Int?
                var appFootprintBytes: Int?
                var appLimitBytes: Int?
                var peakFootprintBytes: Int
                var minAvailableBytes: Int?
                enum CodingKeys: String, CodingKey {
                    case gpuAllocatedBytes = "gpu_allocated_bytes"
                    case appAvailableBytes = "app_available_bytes"
                    case appFootprintBytes = "app_footprint_bytes"
                    case appLimitBytes = "app_limit_bytes"
                    case peakFootprintBytes = "peak_footprint_bytes"
                    case minAvailableBytes = "min_available_bytes"
                }
            }
            enum CodingKeys: String, CodingKey {
                case status, model, queued, memory
                case backgroundGPU = "background_gpu"
                case thermalState = "thermal_state"
                case contextLength = "context_length"
                case configuredContextLength = "configured_context_length"
            }
        }
        let state = await engine.state
        let status: String
        switch state {
        case .ready: status = "ok"
        case .loading, .idle: status = "loading"
        case .failed(let message): status = "error: \(message)"
        }
        let code = state == .ready ? 200 : 503
        // Peaks/minimums cover the latest request (or loading, before the first).
        let available = EngineMemory.appAvailable
        let footprint = EngineMemory.footprint
        let limit = available.flatMap { a in footprint.map { a + $0 } }
        await writer.respondJSON(
            status: code,
            Health(
                status: status, model: engine.config.modelID,
                contextLength: await engine.effectiveContextLength,
                configuredContextLength: engine.config.contextLength,
                queued: await engine.queueDepth,
                backgroundGPU: DeviceCapabilities.backgroundGPU,
                thermalState: DeviceCapabilities.thermalState,
                memory: .init(
                    gpuAllocatedBytes: await engine.gpuAllocatedBytes,
                    appAvailableBytes: available,
                    appFootprintBytes: footprint, appLimitBytes: limit,
                    peakFootprintBytes: MemoryWatermark.shared.peakFootprintBytes,
                    minAvailableBytes: MemoryWatermark.shared.minAvailableBytes)))
        return code
    }

    @discardableResult
    private func error(
        _ writer: HTTPResponseWriter, _ status: Int, _ message: String, type: String, code: String? = nil
    ) async -> Int {
        await writer.respondJSON(status: status, APIErrorBody(message: message, type: type, code: code))
        return status
    }

    private func error(_ writer: HTTPResponseWriter, for engineError: Error) async -> Int {
        switch engineError {
        case EngineError.contextLengthExceeded:
            return await error(
                writer, 400, engineError.localizedDescription, type: "invalid_request_error",
                code: "context_length_exceeded")
        case EngineError.badRequest:
            return await error(writer, 400, engineError.localizedDescription, type: "invalid_request_error")
        case EngineError.notReady, EngineError.paused:
            return await error(writer, 503, engineError.localizedDescription, type: "server_error")
        case is CancellationError:
            return 499
        default:
            return await error(writer, 500, String(describing: engineError), type: "server_error")
        }
    }

    // MARK: Chat completions

    private func chatCompletions(_ request: HTTPRequest, _ writer: HTTPResponseWriter) async -> Int {
        var body: ChatCompletionRequest
        do {
            body = try JSONDecoder().decode(ChatCompletionRequest.self, from: request.body)
            body.rawBody = request.body
        } catch {
            return await self.error(
                writer, 400, "Invalid request body: \(Self.describe(error))", type: "invalid_request_error")
        }

        let id = "chatcmpl-" + UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        let created = Int(Date().timeIntervalSince1970)
        let model = engine.config.modelID
        let events = engine.chat(body)

        if body.stream == true {
            return await stream(events, body, writer, id: id, created: created, model: model)
        }

        var content = ""
        var reasoning = ""
        var toolCalls: [ResponseToolCall] = []
        do {
            for try await event in events {
                switch event {
                case .started(let promptTokens):
                    onEvent(.generationStarted(promptTokens: promptTokens))
                case .reasoning(let text): reasoning += text
                case .content(let text): content += text
                case .toolCall(let call): toolCalls.append(call)
                case .done(let summary):
                    onEvent(.generationFinished(summary))
                    let message = ResponseMessage(
                        content: content.isEmpty && !toolCalls.isEmpty
                            ? nil : content.trimmingCharacters(in: .whitespacesAndNewlines),
                        reasoningContent: reasoning.isEmpty
                            ? nil : reasoning.trimmingCharacters(in: .whitespacesAndNewlines),
                        toolCalls: toolCalls.isEmpty ? nil : toolCalls)
                    await writer.respondJSON(
                        ChatCompletionResponse(
                            id: id, created: created, model: model,
                            choices: [.init(message: message, finishReason: summary.finishReason)],
                            usage: summary.usage))
                    return 200
                }
            }
            // Stream ended without a summary: the client went away.
            return 499
        } catch {
            if !(error is CancellationError) { onEvent(.generationFailed(error.localizedDescription)) }
            return await self.error(writer, for: error)
        }
    }

    private func stream(
        _ events: AsyncThrowingStream<EngineEvent, Error>,
        _ body: ChatCompletionRequest,
        _ writer: HTTPResponseWriter,
        id: String, created: Int, model: String
    ) async -> Int {
        func chunk(_ delta: ChatCompletionChunk.Delta, finish: String? = nil) -> ChatCompletionChunk {
            ChatCompletionChunk(
                id: id, created: created, model: model,
                choices: [.init(delta: delta, finishReason: finish)])
        }

        // Keep idle connections alive (SSE comments) while the prompt prefills,
        // which can take a while for long prompts on a phone.
        let heartbeat = Task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(10))
                if Task.isCancelled || !writer.headSent { continue }
                if !(await writer.sendRawEvent(": keep-alive\n\n")) { return }
            }
        }
        defer { heartbeat.cancel() }

        var toolIndex = 0
        do {
            for try await event in events {
                var ok = true
                switch event {
                case .started(let promptTokens):
                    onEvent(.generationStarted(promptTokens: promptTokens))
                    // Validation passed: commit to a 200 event stream.
                    ok = await writer.startEventStream()
                    if ok { ok = await writer.sendEvent(chunk(.init(role: "assistant", content: ""))) }
                case .reasoning(let text):
                    ok = await writer.sendEvent(chunk(.init(reasoningContent: text)))
                case .content(let text):
                    ok = await writer.sendEvent(chunk(.init(content: text)))
                case .toolCall(var call):
                    call.index = toolIndex
                    toolIndex += 1
                    ok = await writer.sendEvent(chunk(.init(toolCalls: [call])))
                case .done(let summary):
                    onEvent(.generationFinished(summary))
                    await writer.sendEvent(chunk(.init(), finish: summary.finishReason))
                    if body.streamOptions?.includeUsage == true {
                        await writer.sendEvent(
                            ChatCompletionChunk(
                                id: id, created: created, model: model, choices: [],
                                usage: summary.usage))
                    }
                    await writer.sendRawEvent("data: [DONE]\n\n")
                    return 200
                }
                if !ok { return 499 }  // client disconnected; dropping `events` cancels generation
            }
            return 499
        } catch {
            if !(error is CancellationError) { onEvent(.generationFailed(error.localizedDescription)) }
            if !writer.headSent {
                return await self.error(writer, for: error)
            }
            // Already streaming: report in-band, OpenAI style.
            await writer.sendEvent(
                APIErrorBody(message: error.localizedDescription, type: "server_error"))
            await writer.sendRawEvent("data: [DONE]\n\n")
            return 500
        }
    }

    static func describe(_ error: Error) -> String {
        switch error {
        case DecodingError.keyNotFound(let key, let context):
            return "missing field '\((context.codingPath + [key]).map(\.stringValue).joined(separator: "."))'"
        case DecodingError.typeMismatch(_, let context), DecodingError.valueNotFound(_, let context):
            return
                "wrong type for '\(context.codingPath.map(\.stringValue).joined(separator: "."))': \(context.debugDescription)"
        case DecodingError.dataCorrupted(let context):
            return context.debugDescription
        default:
            return error.localizedDescription
        }
    }
}
