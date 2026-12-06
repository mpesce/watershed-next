import Foundation
import Observation
import UIKit
import WatershedNextCore
import os

@MainActor
@Observable
final class AppModel {
    enum ModelStatus: Equatable {
        case loading
        case ready
        case missing
        case failed(String)
    }

    struct LogLine: Identifiable {
        let id = UUID()
        let time = Date()
        let text: String
    }

    /// The model folder, copied into the app's Documents over USB (it is too large to bundle).
    static let modelFolderName = "Qwen4-35B-A3B-MLX-4bit"

    private(set) var modelStatus: ModelStatus = .loading
    private(set) var listenerStatus = "starting"
    private(set) var addresses: [NetworkAddress] = []
    private(set) var requestsServed = 0
    private(set) var generating: Int?  // prompt tokens of in-flight generation
    private(set) var lastSummary: GenerationSummary?
    private(set) var log: [LogLine] = []
    private(set) var availableMemory: Int = 0
    private(set) var footprint: Int = 0
    private(set) var peakFootprint: Int = 0
    private(set) var gpuAllocated: Int = 0
    private(set) var loadSeconds: Double?
    private(set) var paused = false
    private(set) var effectiveContext: Int?

    var keepScreenAwake: Bool {
        didSet {
            UserDefaults.standard.set(keepScreenAwake, forKey: "keepScreenAwake")
            UIApplication.shared.isIdleTimerDisabled = keepScreenAwake
        }
    }

    var apiKey: String {
        didSet { apiKeyBox.set(apiKey) }
    }

    /// Hold the GPU clock up during requests (faster decode on a Mac, more power). Read at launch.
    var keepWarm: Bool {
        didSet { UserDefaults.standard.set(keepWarm, forKey: "keepWarm") }
    }

    let port = OpenAIServer.defaultPort
    let engineConfig: EngineConfig
    let modelURL: URL
    private let engine: InferenceEngine
    private var server: OpenAIServer?
    private let apiKeyBox = LockedString()
    private var memoryTimer: Timer?

    init() {
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        modelURL = documents.appending(path: Self.modelFolderName)
        engineConfig = Self.makeEngineConfig(modelDirectory: modelURL)
        engine = InferenceEngine(config: engineConfig)

        keepScreenAwake = UserDefaults.standard.object(forKey: "keepScreenAwake") as? Bool ?? true
        apiKey = UserDefaults.standard.string(forKey: "apiKey") ?? ""
        keepWarm = engineConfig.keepWarm
        apiKeyBox.set(apiKey)
    }

    /// Engine settings, with launch-argument overrides for testing, e.g.
    /// `-contextLength 8192 -prefillChunk 512 -keepWarm YES -promptCache NO -profile YES -expertPoolMB 2000
    /// -ioThreads 16 -kvHalf YES -benchMatmul YES` (`-expertPoolMB 0` turns the pool off;
    /// `auto`, the default, is all the memory left after loading, less 1 GB; devices with less than 10 GB of RAM
    /// default to no pool, 16K context and 1,024-token chunks: see `EngineConfig.isSmallMemoryDevice`)
    /// (after the bundle id in `xcrun devicectl device process launch`). They last for that launch.
    private static func makeEngineConfig(modelDirectory: URL) -> EngineConfig {
        var config = EngineConfig(modelDirectory: modelDirectory)
        let defaults = UserDefaults.standard
        func has(_ key: String) -> Bool { defaults.object(forKey: key) != nil }
        if has("contextLength") { config.contextLength = defaults.integer(forKey: "contextLength") }
        if has("prefillChunk") { config.prefillChunk = defaults.integer(forKey: "prefillChunk") }
        if has("keepWarm") { config.keepWarm = defaults.bool(forKey: "keepWarm") }
        if has("promptCache") { config.promptCaching = defaults.bool(forKey: "promptCache") }
        if has("preadOnly") { config.preadOnly = defaults.bool(forKey: "preadOnly") }
        if has("profile") { config.profile = defaults.bool(forKey: "profile") }
        // `auto`: all memory left after loading, less 1 GB. (A negative number can't be passed: the argument
        // parser reads a value starting with "-" as the next key.)
        if let pool = defaults.string(forKey: "expertPoolMB") { config.expertPoolMB = pool == "auto" ? -1000 : Int(pool) ?? 0 }
        if has("ioThreads") { config.ioThreads = defaults.integer(forKey: "ioThreads") }
        if has("kvHalf") { config.kvHalf = defaults.bool(forKey: "kvHalf") }
        if has("benchMatmul") { config.benchMatmul = defaults.bool(forKey: "benchMatmul") }
        return config
    }

    func start() {
        guard server == nil else { return }
        UIApplication.shared.isIdleTimerDisabled = keepScreenAwake
        refreshAddresses()
        refreshMemory()
        if availableMemory > 0 {
            append("App memory headroom at launch: \(Self.format(bytes: availableMemory))")
        }
        if let gpu = DeviceCapabilities.backgroundGPU {
            append("Background GPU (continued processing): \(gpu ? "supported" : "not supported") on this device")
        }

        let apiKeyBox = self.apiKeyBox
        let server = OpenAIServer(
            engine: engine, port: port,
            apiKey: { apiKeyBox.get() },
            onEvent: { [weak self] event in
                Task { @MainActor in self?.handle(event) }
            })
        self.server = server
        do {
            try server.start()
        } catch {
            listenerStatus = "failed: \(error.localizedDescription)"
            append("Server failed to start: \(error.localizedDescription)")
        }

        memoryTimer = Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.refreshMemory() }
        }

        guard FileManager.default.fileExists(atPath: modelURL.appending(path: "config.json").path) else {
            modelStatus = .missing
            append("Model not found at Documents/\(Self.modelFolderName)")
            return
        }
        excludeModelFromBackup()

        let observer: @Sendable (EngineState) -> Void = { [weak self] state in
            Task { @MainActor in self?.engineStateChanged(state) }
        }
        Task {
            await engine.setStateObserver(observer)
            let started = Date()
            append("Loading model…")
            await engine.load()
            loadSeconds = Date().timeIntervalSince(started)
        }
    }

    /// 34 GB must never go into an iCloud or computer backup, nor be purged with backed-up data.
    private func excludeModelFromBackup() {
        var url = modelURL
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? url.setResourceValues(values)
    }

    func persistAPIKey() {
        UserDefaults.standard.set(apiKey, forKey: "apiKey")
    }

    /// Called on scene-phase changes. iOS does not let background apps use the GPU, so generation
    /// stops as soon as we stop being the active app.
    func setForeground(_ foreground: Bool) {
        guard paused == foreground else { return }
        paused = !foreground
        Task { await engine.setPaused(!foreground) }
        if foreground {
            refreshAddresses()
            UIApplication.shared.isIdleTimerDisabled = keepScreenAwake
        }
        append(foreground ? "Foreground: serving" : "Left foreground: paused (no GPU in background)")
    }

    func refreshAddresses() {
        addresses = NetworkAddress.current()
    }

    private func engineStateChanged(_ state: EngineState) {
        switch state {
        case .idle, .loading:
            modelStatus = .loading
        case .ready:
            modelStatus = .ready
            refreshMemory()
            Task {
                let context = await engine.effectiveContextLength
                let device = await engine.deviceName ?? "GPU"
                effectiveContext = context
                append(
                    "Model ready"
                        + (loadSeconds.map { String(format: " in %.1fs", $0) } ?? "")
                        + " on \(device): context \(context) tokens, footprint \(Self.format(bytes: footprint)), keep-warm \(engineConfig.keepWarm ? "on" : "off")"
                )
            }
        case .failed(let message):
            modelStatus = .failed(message)
            append("Model failed to load: \(message)")
        }
    }

    private func handle(_ event: ServerEvent) {
        switch event {
        case .listener(let state):
            switch state {
            case .listening: listenerStatus = "listening"
            case .starting: listenerStatus = "starting"
            case .stopped: listenerStatus = "stopped"
            case .failed(let message): listenerStatus = "failed: \(message)"
            }
        case .request(let method, let path, let remote, let status):
            if path != "/health" { requestsServed += 1 }
            append("\(remote) \(method) \(path) → \(status)")
        case .generationStarted(let promptTokens):
            generating = promptTokens
        case .generationFinished(let summary):
            generating = nil
            lastSummary = summary
            refreshMemory()
            append(
                String(
                    format: "%d prompt tok (%d cached) @ %.0f/s, %d generated @ %.1f/s (%@), peak footprint %@",
                    summary.usage.promptTokens, summary.usage.cachedTokens ?? 0, summary.promptTokensPerSecond,
                    summary.usage.completionTokens, summary.tokensPerSecond, summary.finishReason,
                    Self.format(bytes: MemoryWatermark.shared.peakFootprintBytes)))
        case .generationFailed(let message):
            generating = nil
            append("Generation failed: \(message)")
        }
    }

    private func refreshMemory() {
        availableMemory = Int(os_proc_available_memory())
        footprint = EngineMemory.footprint ?? 0
        peakFootprint = MemoryWatermark.shared.peakFootprintBytes
        let engine = self.engine
        Task { gpuAllocated = await engine.gpuAllocatedBytes }
    }

    private func append(_ text: String) {
        log.append(LogLine(text: text))
        if log.count > 200 { log.removeFirst(log.count - 200) }
    }

    static func format(bytes: Int) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .memory)
    }
}

/// Thread-safe string for the API key, read from the server's queues.
final class LockedString: @unchecked Sendable {
    private let lock = NSLock()
    private var value = ""
    func get() -> String { lock.withLock { value } }
    func set(_ v: String) { lock.withLock { value = v } }
}

struct NetworkAddress: Identifiable, Hashable {
    var id: String { interface + address }
    let interface: String
    let address: String

    var label: String {
        switch interface {
        case "en0": "Wi-Fi"
        case "lo0": "This device"
        case let i where i.hasPrefix("bridge"): "Personal Hotspot"
        case let i where i.hasPrefix("en"): "Ethernet (\(i))"
        default: interface
        }
    }

    /// IPv4 addresses of interfaces that are up, Wi-Fi first, loopback last.
    static func current() -> [NetworkAddress] {
        var result: [NetworkAddress] = []
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let first = ifaddr else { return [] }
        defer { freeifaddrs(ifaddr) }
        for ptr in sequence(first: first, next: { $0.pointee.ifa_next }) {
            let flags = Int32(ptr.pointee.ifa_flags)
            guard flags & IFF_UP != 0, let sa = ptr.pointee.ifa_addr,
                sa.pointee.sa_family == UInt8(AF_INET)
            else { continue }
            let name = String(cString: ptr.pointee.ifa_name)
            guard name == "lo0" || name.hasPrefix("en") || name.hasPrefix("bridge") else { continue }
            var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            if getnameinfo(
                sa, socklen_t(sa.pointee.sa_len), &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST)
                == 0
            {
                let address = host.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
                if address.hasPrefix("169.254.") { continue }  // link-local
                result.append(NetworkAddress(interface: name, address: address))
            }
        }
        return result.sorted { a, b in
            func rank(_ x: NetworkAddress) -> Int {
                x.interface == "en0" ? 0 : x.interface == "lo0" ? 9 : 5
            }
            return (rank(a), a.interface) < (rank(b), b.interface)
        }
    }
}
