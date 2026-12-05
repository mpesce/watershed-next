import Foundation
import WatershedNextCore

// Mac harness: the same engine and HTTP server as the iOS app.
//
//   watershed-next-cli --model <dir> [--port 33335] [--context N] [--chunk N] [--keep-warm]
//                      [--pread-only] [--map-tensors] [--no-prompt-cache] [--expert-pool-mb N]
//                      [--io-threads N] [--kv-half] [--bench-matmul] [--api-key KEY]
//                      [--shaders PATH]
//   watershed-next-cli --model <dir> --prompt "Hello" [--effort off|low|high|xhigh]
//                      [--max-tokens N] [--temperature T] [--seed N]
//
// --prompt runs one completion without starting the server and prints timing.

func usage() -> Never {
    print(
        """
        usage: watershed-next-cli --model <dir> [--port N] [--context N] [--chunk N] [--keep-warm]
                                  [--pread-only] [--map-tensors] [--no-prompt-cache] [--expert-pool-mb N]
                                  [--io-threads N] [--kv-half] [--bench-matmul] [--api-key KEY]
                                  [--shaders PATH]
                                  [--prompt TEXT | --prompt-file PATH] [--effort off|low|high|xhigh]
                                  [--max-tokens N] [--temperature T] [--seed N]
        """)
    exit(2)
}

var modelPath: String?
var port = OpenAIServer.defaultPort
var context: Int?
var chunk: Int?
var keepWarm = false
var preadOnly = false
var mapTensors = false
var promptCaching = true
var expertPoolMB = 0
var ioThreads = 0
var kvHalf = false
var benchMatmul = false
var apiKey: String?
var shaders: String?
var prompt: String?
var effort: String?
var maxTokens: Int?
var temperature: Double?
var seed: UInt64?

var args = CommandLine.arguments.dropFirst().makeIterator()
while let arg = args.next() {
    switch arg {
    case "--model": modelPath = args.next()
    case "--port": port = UInt16(args.next() ?? "") ?? port
    case "--context": context = Int(args.next() ?? "")
    case "--chunk": chunk = Int(args.next() ?? "")
    case "--keep-warm": keepWarm = true
    case "--pread-only": preadOnly = true
    case "--map-tensors": mapTensors = true
    case "--no-prompt-cache": promptCaching = false
    case "--expert-pool-mb": expertPoolMB = Int(args.next() ?? "") ?? 0
    case "--io-threads": ioThreads = Int(args.next() ?? "") ?? 0
    case "--kv-half": kvHalf = true
    case "--bench-matmul": benchMatmul = true
    case "--api-key": apiKey = args.next()
    case "--shaders": shaders = args.next()
    case "--prompt": prompt = args.next()
    case "--prompt-file":
        prompt = (try? String(contentsOfFile: args.next() ?? "", encoding: .utf8)) ?? ""
    case "--effort": effort = args.next()
    case "--max-tokens": maxTokens = Int(args.next() ?? "")
    case "--temperature": temperature = Double(args.next() ?? "")
    case "--seed": seed = UInt64(args.next() ?? "")
    default: usage()
    }
}
guard let modelPath else { usage() }

var config = EngineConfig(modelDirectory: URL(fileURLWithPath: modelPath))
if let context { config.contextLength = context }
if let chunk { config.prefillChunk = chunk }
config.keepWarm = keepWarm
config.preadOnly = preadOnly
config.mapTensorsOnly = mapTensors
config.promptCaching = promptCaching
config.expertPoolMB = expertPoolMB
config.ioThreads = ioThreads
config.kvHalf = kvHalf
config.benchMatmul = benchMatmul
if let shaders { config.shaderURL = URL(fileURLWithPath: shaders) }
let engine = InferenceEngine(config: config)

@Sendable func log(_ s: String) {
    FileHandle.standardError.write(Data("[watershed-next] \(s)\n".utf8))
}

@Sendable func gib(_ b: Int?) -> String { b.map { String(format: "%.2f GiB", Double($0) / 1_073_741_824) } ?? "n/a" }

let loadStart = Date()
log("loading \(modelPath) ...")
await engine.load()
let state = await engine.state
guard state == .ready else {
    log("load failed: \(state)")
    exit(1)
}
log(
    String(format: "model ready in %.1fs on %@, context %d, keep-warm %@", Date().timeIntervalSince(loadStart),
        await engine.deviceName ?? "?", await engine.effectiveContextLength, keepWarm ? "on" : "off")
        + "; footprint \(gib(EngineMemory.footprint)), GPU allocated \(gib(await engine.gpuAllocatedBytes))")

if let prompt {
    var body: [String: Any] = ["messages": [["role": "user", "content": prompt]]]
    if let maxTokens { body["max_tokens"] = maxTokens }
    if let temperature { body["temperature"] = temperature }
    if let seed { body["seed"] = seed }
    if let effort { body["reasoning_effort"] = effort }
    let data = try JSONSerialization.data(withJSONObject: body)
    var request = try JSONDecoder().decode(ChatCompletionRequest.self, from: data)
    request.rawBody = data
    var inReasoning = false
    for try await event in engine.chat(request) {
        switch event {
        case .started(let n):
            log("prompt tokens: \(n)")
        case .reasoning(let text):
            if !inReasoning {
                print("\u{1B}[2m", terminator: "")
                inReasoning = true
            }
            print(text, terminator: "")
            fflush(stdout)
        case .content(let text):
            if inReasoning {
                print("\u{1B}[0m\n---")
                inReasoning = false
            }
            print(text, terminator: "")
            fflush(stdout)
        case .toolCall(let call):
            print("\n[tool call] \(call.function.name) \(call.function.arguments)")
        case .done(let s):
            print("\u{1B}[0m")
            log(
                String(
                    format: "finish=%@ prompt=%d tok (%.1f tok/s)  completion=%d tok (%.2f tok/s)",
                    s.finishReason, s.usage.promptTokens, s.promptTokensPerSecond,
                    s.usage.completionTokens, s.tokensPerSecond) + " cached=\(s.usage.cachedTokens ?? 0)")
            log("peak footprint \(gib(MemoryWatermark.shared.peakFootprintBytes)), resident incl. mapped weights \(gib(EngineMemory.resident))")
        }
    }
    exit(0)
}

let fixedAPIKey = apiKey
let server = OpenAIServer(
    engine: engine, port: port, apiKey: { fixedAPIKey },
    onEvent: { event in
        switch event {
        case .listener(let s): log("listener: \(s)")
        case .request(let m, let p, let r, let status): log("\(r) \(m) \(p) -> \(status)")
        case .generationStarted(let n): log("generating (prompt \(n) tokens)")
        case .generationFinished(let s):
            log(
                String(
                    format: "done: %@, prompt %d tok @ %.1f tok/s, completion %d tok @ %.2f tok/s",
                    s.finishReason, s.usage.promptTokens, s.promptTokensPerSecond,
                    s.usage.completionTokens, s.tokensPerSecond)
                    + " cached=\(s.usage.cachedTokens ?? 0), peak footprint \(gib(MemoryWatermark.shared.peakFootprintBytes))")
        case .generationFailed(let e): log("generation failed: \(e)")
        }
    })
try server.start()
log("serving OpenAI API on http://0.0.0.0:\(port)/v1")

while true {
    try await Task.sleep(for: .seconds(3600))
}
