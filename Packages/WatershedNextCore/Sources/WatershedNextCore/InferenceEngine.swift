import CQwen4
import Foundation

#if canImport(os)
    import os
#endif
#if os(iOS)
    import BackgroundTasks
#endif

public struct EngineConfig: Sendable {
    /// An iOS device with less than 10 GB of RAM (tested: iPad Pro 11-inch M2, 8 GB). iPadOS let the app have
    /// as much memory as that iPad has, backed by swap, so the 12 GB defaults below passed the memory check
    /// and then thrashed: the always-used weights were pushed out of memory and decode fell below 1 tok/s.
    /// Such devices get 16K context, no expert pool and 1,024-token prefill chunks instead: about 3 tok/s
    /// and 1.9 GB on that iPad, where flash reads, not the GPU, set the pace.
    #if os(iOS)
        public static let isSmallMemoryDevice = ProcessInfo.processInfo.physicalMemory < 10_000_000_000
    #else
        public static let isSmallMemoryDevice = false
    #endif
    /// The Unsloth MLX 4-bit model folder (config.json, tokenizer.json, the safetensors shards).
    public var modelDirectory: URL
    /// Name reported by /v1/models and echoed in responses.
    public var modelID = "qwen4-35b-a3b-4bit"
    /// Positions per request (prompt + completion). The KV caches are allocated for it at load,
    /// about 48 KB per position (28 KB with `kvHalf`). iPhone 18 Pro, 32K with kvHalf: 0.9 GB, leaving
    /// a 3.0 GB expert pool. 16K on a small-memory device.
    #if os(iOS)
        public var contextLength = EngineConfig.isSmallMemoryDevice ? 16_384 : 32_768
    #else
        public var contextLength = 16_384
    #endif
    /// Prompt tokens per prefill chunk (up to 2,048). Each chunk reads nearly every expert of
    /// each layer once, so larger chunks prefill faster; their activations take memory, about 0.25 GB per
    /// 512 tokens. 1,024 on a small-memory device: on the 8 GB iPad a 3,580-token prompt took 120 s at 512,
    /// 89 s at 1,024 and 71 s at 2,048.
    public var prefillChunk = EngineConfig.isSmallMemoryDevice ? 1_024 : 2_048
    /// Hold the GPU clock up while a request runs: on an M2 Max decode goes from ~17 to ~27 tok/s
    /// for ~20% more energy per token; on an iPhone 18 Pro from ~4.1 to ~6.4 tok/s (hot phone).
    /// On by default on iOS, off on the Mac.
    #if os(iOS)
        public var keepWarm = true
    #else
        public var keepWarm = false
    #endif
    /// Keep the processed conversation (up to the final generation prompt) and reuse it when the
    /// next request extends it, so only new tokens are prefilled.
    public var promptCaching = true
    /// Read experts with pread() instead of copying them from the file mapping.
    public var preadOnly = false
    /// Map only the always-used tensors (~3 GB) instead of all 34 GB of shards. Needed on iOS:
    /// mapping everything takes the extended-virtual-addressing entitlement, which free
    /// developer teams can't get. Experts and engram rows are read with pread either way.
    #if os(iOS)
        public var mapTensorsOnly = true
    #else
        public var mapTensorsOnly = false
    #endif
    /// Time each GPU component in its own command buffer and log the split (slower; diagnostics only).
    public var profile = false
    /// Experts kept in memory across tokens and used in place, in MB: > 0 a fixed size; < 0 (iOS) all
    /// the memory left after loading, less this much headroom; 0 off (every expert read every token,
    /// leaving caching to the page cache). On iOS the default is all but 1 GB: on an iPhone 18 Pro it
    /// raised decode from about 7 to about 10 tok/s (79% of expert bytes used in place at 8K context).
    /// Misses bypass the page cache on iOS and go through it on the Mac. Off by default on the Mac; on an
    /// M4 Air (24 GB) at 96K context, 1,500 MB was best: 13.9 tok/s against 12.5 without, 13.3 at 3,000 MB.
    /// Off on a small-memory device: on the 8 GB iPad, 1 GB gained nothing and 2 GB about 10% while iPadOS
    /// ended its own services for memory.
    #if os(iOS)
        public var expertPoolMB = EngineConfig.isSmallMemoryDevice ? 0 : -1_000
    #else
        public var expertPoolMB = 0
    #endif
    /// Threads for expert reads, i.e. reads in flight; 0 = one per CPU core.
    #if os(iOS)
        public var ioThreads = 16
    #else
        public var ioThreads = 0
    #endif
    /// QSA K / V caches in float16: half the context memory (about 28 KB a position instead of 48), at the
    /// cost of exact agreement with the float32 reference. On by default on iOS, where the memory goes to
    /// the expert pool; off on the Mac, which stays bit-exact with the reference.
    #if os(iOS)
        public var kvHalf = true
    #else
        public var kvHalf = false
    #endif
    /// Before loading, time Metal 4 tensor-op GEMMs against the engine's prefill GEMM (report on stderr).
    public var benchMatmul = false
    /// The Metal kernels' source; nil = the copy bundled with this package.
    public var shaderURL: URL?

    public init(modelDirectory: URL) {
        self.modelDirectory = modelDirectory
    }
}

public enum EngineState: Sendable, Equatable {
    case idle
    case loading
    case ready
    case failed(String)
}

public enum EngineEvent: Sendable {
    /// The request passed validation and is about to prefill.
    case started(promptTokens: Int)
    case reasoning(String)
    case content(String)
    case toolCall(ResponseToolCall)
    case done(GenerationSummary)
}

public struct GenerationSummary: Sendable {
    public var finishReason: String
    public var usage: Usage
    public var promptSeconds: Double
    public var generationSeconds: Double

    /// Prompt tokens actually processed (excludes tokens reused from the cache).
    public var processedPromptTokens: Int { usage.promptTokens - (usage.cachedTokens ?? 0) }

    public var promptTokensPerSecond: Double {
        promptSeconds > 0 ? Double(processedPromptTokens) / promptSeconds : 0
    }
    public var tokensPerSecond: Double {
        generationSeconds > 0 ? Double(usage.completionTokens) / generationSeconds : 0
    }
}

public enum EngineError: Error, LocalizedError, Sendable {
    case notReady(EngineState)
    case paused
    case contextLengthExceeded(prompt: Int, limit: Int)
    case badRequest(String)
    case engine(String)

    public var errorDescription: String? {
        switch self {
        case .notReady(let state):
            switch state {
            case .failed(let message): return "Model failed to load: \(message)"
            default: return "Model is still loading; try again shortly."
            }
        case .paused:
            return
                "watershed-next is not in the foreground. iOS does not let background apps use the GPU; bring the app to the front and retry."
        case .contextLengthExceeded(let prompt, let limit):
            return "This model's maximum context length is \(limit) tokens; the prompt is \(prompt) tokens."
        case .badRequest(let message):
            return message
        case .engine(let message):
            return "Engine error: \(message)"
        }
    }
}

/// The C engine handle, used only on `InferenceEngine.queue` (q4e_cancel excepted).
struct EngineHandle: @unchecked Sendable {
    let ptr: OpaquePointer
}

/// Loads the model once and runs chat completions one at a time.
public actor InferenceEngine {
    public let config: EngineConfig
    public private(set) var state: EngineState = .idle
    /// Context limit enforced: the KV capacity the engine allocated.
    public private(set) var effectiveContextLength: Int
    public private(set) var deviceName: String?
    private var handle: EngineHandle?
    private let gate = AsyncGate()
    private var paused = false
    private var onStateChange: (@Sendable (EngineState) -> Void)?

    /// The engine blocks while it runs; it gets its own thread rather than a cooperative one.
    static let queue = DispatchQueue(label: "watershed-next.engine", qos: .userInitiated)

    public init(config: EngineConfig) {
        self.config = config
        self.effectiveContextLength = config.contextLength
    }

    public func setStateObserver(_ observer: @escaping @Sendable (EngineState) -> Void) {
        onStateChange = observer
        observer(state)
    }

    private func setState(_ s: EngineState) {
        state = s
        onStateChange?(s)
    }

    private var isFailed: Bool {
        if case .failed = state { return true }
        return false
    }

    public static let simulatorMessage =
        "The iOS Simulator has no real GPU, so the engine can't run the model here. The server and UI still work; run on an iPhone or a Mac for inference."

    public func load() async {
        guard state == .idle || isFailed else { return }
        setState(.loading)
        #if targetEnvironment(simulator)
            setState(.failed(Self.simulatorMessage))
            return
        #endif
        MemoryWatermark.shared.start()
        guard let shader = config.shaderURL ?? Bundle.module.url(forResource: "qwen4_kernels", withExtension: "metalsrc")
        else {
            setState(.failed("the Metal kernel source is missing from the bundle"))
            return
        }
        let config = self.config
        let result: Result<EngineHandle, EngineError> = await withCheckedContinuation { cont in
            Self.queue.async {
                if config.benchMatmul { q4e_bench_matmul(shader.path) }
                var err = [CChar](repeating: 0, count: 512)
                let ptr = config.modelDirectory.path.withCString { model in
                    shader.path.withCString { sh in
                        var o = Q4EngineOptions(
                            model_dir: model, shader_path: sh, context: Int32(config.contextLength),
                            chunk: Int32(config.prefillChunk), keep_warm: config.keepWarm ? 1 : 0,
                            pread_only: config.preadOnly ? 1 : 0, map_tensors_only: config.mapTensorsOnly ? 1 : 0, profile: config.profile ? 1 : 0,
                            expert_pool_mb: Int32(config.expertPoolMB), io_threads: Int32(config.ioThreads),
                            kv_half: config.kvHalf ? 1 : 0)
                        return q4e_load(&o, &err, err.count)
                    }
                }
                if let ptr {
                    cont.resume(returning: .success(EngineHandle(ptr: ptr)))
                } else {
                    cont.resume(returning: .failure(.engine(err.withUnsafeBufferPointer { String(cString: $0.baseAddress!) })))
                }
            }
        }
        switch result {
        case .success(let h):
            handle = h
            effectiveContextLength = Int(q4e_context(h.ptr))
            deviceName = String(cString: q4e_device_name(h.ptr))
            setState(.ready)
        case .failure(let e):
            setState(.failed(e.errorDescription ?? "load failed"))
        }
    }

    public var queueDepth: Int {
        get async { await gate.waiting + (await gate.busy ? 1 : 0) }
    }

    /// Metal memory the engine allocated (KV caches, activations, expert staging). The dense
    /// weights are views of the file mapping and are not included.
    public var gpuAllocatedBytes: Int {
        handle.map { Int(q4e_gpu_allocated_bytes($0.ptr)) } ?? 0
    }

    /// Pause when the app leaves the foreground: in-flight generation stops at the next token and
    /// new work is refused until resumed (iOS forbids GPU use by background apps).
    public func setPaused(_ value: Bool) {
        paused = value
        if value, let handle { q4e_cancel(handle.ptr) }
    }

    /// Drop the prompt cache (the next request prefills from scratch).
    public func clearPromptCache() async {
        await gate.acquire()
        if let handle { Self.queue.sync { q4e_clear_cache(handle.ptr) } }
        await gate.release()
    }

    // MARK: - Chat completion

    public nonisolated func chat(_ request: ChatCompletionRequest) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                await self.run(request, continuation: continuation)
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private func run(_ request: ChatCompletionRequest, continuation: AsyncThrowingStream<EngineEvent, Error>.Continuation)
        async
    {
        await gate.acquire()
        do {
            try await generate(request, continuation: continuation)
            continuation.finish()
        } catch {
            continuation.finish(throwing: error)
        }
        await gate.release()
    }

    private func generate(
        _ request: ChatCompletionRequest, continuation: AsyncThrowingStream<EngineEvent, Error>.Continuation
    ) async throws {
        if paused { throw EngineError.paused }
        guard state == .ready, let handle else { throw EngineError.notReady(state) }
        try Task.checkCancellation()

        let prompt = try ChatPrompt(request)
        let limit = effectiveContextLength
        let ids: [Int32] = try Self.queue.sync {
            var out = [Int32](repeating: 0, count: limit)
            var err = [CChar](repeating: 0, count: 512)
            let n = q4e_encode_chat(handle.ptr, prompt.chatJSON, &out, Int32(limit), &err, err.count)
            guard n >= 0 else { throw EngineError.badRequest(err.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }) }
            return Array(out[0..<Int(n)])
        }
        guard ids.count < limit else {
            throw EngineError.contextLengthExceeded(prompt: ids.count, limit: limit)
        }
        let remaining = limit - ids.count
        let maxTokens = min(request.maxCompletionTokens ?? request.maxTokens ?? remaining, remaining)
        guard maxTokens > 0 else { throw EngineError.badRequest("max_tokens must be positive") }

        // The model card's recommended sampling: thinking temperature 1.0, top_p 0.95; non-thinking
        // 0.7, 0.8 and presence_penalty 1.5; top_k 20 and min_p 0 for both.
        let thinking = prompt.thinkingEnabled
        var sampling = Q4Sampling()
        sampling.max_tokens = Int32(maxTokens)
        sampling.temperature = Float(request.temperature ?? (thinking ? 1.0 : 0.7))
        sampling.top_p = Float(request.topP ?? (thinking ? 0.95 : 0.8))
        sampling.top_k = Int32(request.topK ?? 20)
        sampling.min_p = Float(request.minP ?? 0)
        sampling.presence_penalty = Float(request.presencePenalty ?? (thinking ? 0 : 1.5))
        sampling.frequency_penalty = Float(request.frequencyPenalty ?? 0)
        sampling.repetition_penalty = Float(request.repetitionPenalty ?? 1)
        sampling.seed = request.seed ?? UInt64.random(in: 1...UInt64.max)
        sampling.use_cache = config.promptCaching ? 1 : 0

        let inlineReasoning = request.reasoningFormat?.lowercased() == "none"
        let sink = TokenSink(
            continuation: continuation, startsInReasoning: thinking && !inlineReasoning,
            stops: request.stop?.values ?? [])
        continuation.yield(.started(promptTokens: ids.count))
        if inlineReasoning && thinking { continuation.yield(.content("<think>\n")) }

        // The generation prompt starts at the last <|im_start|>; everything before it renders the
        // same on the next turn, so the cache is kept up to there.
        let imStart = q4e_im_start_id(handle.ptr)
        let split = ids.lastIndex(of: imStart) ?? ids.count - 1

        MemoryWatermark.shared.reset()
        let fixedSampling = sampling
        let outcome: (Int32, Q4GenStats, String) = await withTaskCancellationHandler {
            await withCheckedContinuation { cont in
                Self.queue.async {
                    var stats = Q4GenStats()
                    var s = fixedSampling
                    var err = [CChar](repeating: 0, count: 512)
                    let ctx = Unmanaged.passUnretained(sink).toOpaque()
                    let rc = q4e_generate(
                        handle.ptr, ids, Int32(ids.count), Int32(split), &s,
                        { ctx, _, bytes, n in
                            Unmanaged<TokenSink>.fromOpaque(ctx!).takeUnretainedValue().receive(bytes, Int(n))
                        }, ctx, &stats, &err, err.count)
                    cont.resume(returning: (rc, stats, err.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }))
                }
            }
        } onCancel: {
            q4e_cancel(handle.ptr)
        }
        withExtendedLifetime(sink) {}
        let (rc, stats, message) = outcome
        guard rc == 0 else { throw EngineError.engine(message) }
        if paused { throw EngineError.paused }
        try Task.checkCancellation()
        sink.finish()

        let finishReason: String
        if sink.sawToolCall {
            finishReason = "tool_calls"
        } else if sink.hitStopSequence {
            finishReason = "stop"
        } else if stats.finish == Int32(Q4_FINISH_LENGTH) {
            finishReason = "length"
        } else {
            finishReason = "stop"
        }
        continuation.yield(
            .done(
                GenerationSummary(
                    finishReason: finishReason,
                    usage: Usage(
                        promptTokens: Int(stats.prompt_tokens), completionTokens: Int(stats.completion_tokens),
                        cachedTokens: config.promptCaching ? Int(stats.cached_tokens) : nil),
                    promptSeconds: stats.prompt_seconds, generationSeconds: stats.generation_seconds)))
    }
}

/// Receives the engine's token bytes on the engine thread and turns them into events:
/// UTF-8 assembly, then reasoning / answer split, then tool calls, then stop sequences.
final class TokenSink: @unchecked Sendable {
    let continuation: AsyncThrowingStream<EngineEvent, Error>.Continuation
    private var bytes: [UInt8] = []
    private var splitter: ReasoningSplitter
    private var extractor = ToolCallExtractor()
    private var stopper: StopSequenceMatcher
    private(set) var sawToolCall = false
    private(set) var hitStopSequence = false

    init(continuation: AsyncThrowingStream<EngineEvent, Error>.Continuation, startsInReasoning: Bool, stops: [String]) {
        self.continuation = continuation
        splitter = ReasoningSplitter(startsInReasoning: startsInReasoning)
        stopper = StopSequenceMatcher(stops)
    }

    /// Returns 1 to stop generation (a stop sequence was hit).
    func receive(_ p: UnsafePointer<CChar>?, _ n: Int) -> Int32 {
        guard let p, n > 0 else { return 0 }
        p.withMemoryRebound(to: UInt8.self, capacity: n) { bytes.append(contentsOf: UnsafeBufferPointer(start: $0, count: n)) }
        let cut = Self.completeUTF8Prefix(bytes)
        guard cut > 0 else { return 0 }
        let text = String(decoding: bytes[0..<cut], as: UTF8.self)
        bytes.removeFirst(cut)
        handle(splitter.feed(text))
        return hitStopSequence ? 1 : 0
    }

    /// Flush everything held back, once generation has ended.
    func finish() {
        if !bytes.isEmpty {
            let text = String(decoding: bytes, as: UTF8.self)
            bytes = []
            handle(splitter.feed(text))
        }
        guard !hitStopSequence else { return }
        handle(splitter.finish())
        guard !hitStopSequence else { return }
        answer(extractor.finish())
        guard !hitStopSequence else { return }
        let tail = stopper.finish()
        if !tail.isEmpty { continuation.yield(.content(tail)) }
    }

    private func handle(_ pieces: [ReasoningSplitter.Piece]) {
        for piece in pieces where !hitStopSequence {
            switch piece {
            case .reasoning(let text): continuation.yield(.reasoning(text))
            case .content(let text): answer(extractor.feed(text))
            }
        }
    }

    private func answer(_ pieces: [ToolCallExtractor.Piece]) {
        for piece in pieces where !hitStopSequence {
            switch piece {
            case .content(let text):
                let (safe, stopped) = stopper.feed(text)
                if !safe.isEmpty { continuation.yield(.content(safe)) }
                if stopped { hitStopSequence = true }
            case .call(let name, let arguments):
                sawToolCall = true
                let id = "call_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(24).lowercased()
                continuation.yield(
                    .toolCall(ResponseToolCall(index: nil, id: id, function: .init(name: name, arguments: arguments))))
            }
        }
    }

    /// Length of the longest prefix of `b` that ends on a UTF-8 character boundary.
    static func completeUTF8Prefix(_ b: [UInt8]) -> Int {
        var i = b.count - 1
        var back = 0
        while i >= 0, back < 4, b[i] & 0xC0 == 0x80 {
            i -= 1
            back += 1
        }
        guard i >= 0 else { return 0 }
        let c = b[i]
        let need = c < 0x80 ? 1 : c >> 5 == 6 ? 2 : c >> 4 == 14 ? 3 : c >> 3 == 30 ? 4 : 1
        return b.count - i < need ? i : b.count
    }
}

// MARK: - FIFO single-slot lock

actor AsyncGate {
    private(set) var busy = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    var waiting: Int { waiters.count }

    func acquire() async {
        if !busy {
            busy = true
            return
        }
        await withCheckedContinuation { waiters.append($0) }
    }

    func release() {
        if waiters.isEmpty {
            busy = false
        } else {
            waiters.removeFirst().resume()
        }
    }
}

// MARK: - Device and memory

public enum DeviceCapabilities {
    public static var thermalState: String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    /// Whether iOS will grant GPU time to a backgrounded app via a continued processing task
    /// (iOS 26+). nil where the question doesn't apply.
    public static var backgroundGPU: Bool? {
        #if os(iOS) && !targetEnvironment(simulator)
            if #available(iOS 26.0, *) {
                return BGTaskScheduler.supportedResources.contains(.gpu)
            }
            return false
        #else
            return nil
        #endif
    }
}

public enum EngineMemory {
    /// Bytes this process can still allocate before iOS terminates it (`os_proc_available_memory`).
    /// nil on macOS and in the Simulator.
    public static var appAvailable: Int? {
        #if os(iOS) && !targetEnvironment(simulator)
            let value = Int(os_proc_available_memory())
            return value > 0 ? value : nil
        #else
            return nil
        #endif
    }

    /// The app's physical footprint: what iOS compares against its memory limit.
    public static var footprint: Int? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Int(info.phys_footprint) : nil
    }

    /// Resident memory including file pages mapped into the process (the weights the engine has
    /// touched); these are clean and reclaimable, and do not count toward `footprint`.
    public static var resident: Int? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Int(info.resident_size) : nil
    }

    /// The app's total memory limit (footprint + available). nil on macOS and in the Simulator.
    public static var appLimit: Int? {
        guard let available = appAvailable, let footprint else { return nil }
        return available + footprint
    }
}

/// Samples the footprint and remaining allowance every 50 ms, so the worst point of a request is
/// visible afterwards in /health.
public final class MemoryWatermark: @unchecked Sendable {
    public static let shared = MemoryWatermark()

    private let lock = NSLock()
    private var peakFootprint = 0
    private var minAvailable = Int.max
    private var timer: DispatchSourceTimer?

    public func start() {
        lock.withLock {
            guard timer == nil else { return }
            let timer = DispatchSource.makeTimerSource(queue: .global(qos: .utility))
            timer.schedule(deadline: .now(), repeating: .milliseconds(50), leeway: .milliseconds(10))
            timer.setEventHandler { [weak self] in self?.sample() }
            timer.resume()
            self.timer = timer
        }
    }

    public func reset() {
        lock.withLock {
            peakFootprint = 0
            minAvailable = .max
        }
        sample()
    }

    private func sample() {
        let footprint = EngineMemory.footprint ?? 0
        let available = EngineMemory.appAvailable
        lock.withLock {
            peakFootprint = max(peakFootprint, footprint)
            if let available { minAvailable = min(minAvailable, available) }
        }
    }

    public var peakFootprintBytes: Int { lock.withLock { peakFootprint } }
    public var minAvailableBytes: Int? {
        lock.withLock { minAvailable == .max ? nil : minAvailable }
    }
}
