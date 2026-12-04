import Foundation
import Network

/// A parsed HTTP/1.1 request.
public struct HTTPRequest: Sendable {
    public var method: String
    public var path: String
    public var query: String?
    /// Header names are lower-cased.
    public var headers: [String: String]
    public var body: Data
    public var remote: String

    var keepAlive: Bool {
        headers["connection"]?.lowercased() != "close"
    }
}

public typealias HTTPHandler = @Sendable (HTTPRequest, HTTPResponseWriter) async -> Void

/// Minimal HTTP/1.1 server on Network.framework: Content-Length request
/// bodies, keep-alive for ordinary responses, and Server-Sent Events.
public final class HTTPServer: @unchecked Sendable {
    public enum State: Sendable, Equatable {
        case stopped
        case starting
        case listening
        case failed(String)
    }

    public let port: UInt16
    private let handler: HTTPHandler
    private let queue = DispatchQueue(label: "watershed.http.listener")
    private var listener: NWListener?
    private let onStateChange: @Sendable (State) -> Void

    public init(
        port: UInt16, onStateChange: @escaping @Sendable (State) -> Void = { _ in },
        handler: @escaping HTTPHandler
    ) {
        self.port = port
        self.handler = handler
        self.onStateChange = onStateChange
    }

    public func start() throws {
        guard listener == nil else { return }
        let parameters = NWParameters.tcp
        parameters.allowLocalEndpointReuse = true
        if let tcp = parameters.defaultProtocolStack.transportProtocol as? NWProtocolTCP.Options {
            tcp.noDelay = true  // stream tokens immediately
        }
        guard let nwPort = NWEndpoint.Port(rawValue: port) else {
            throw NWError.posix(.EINVAL)
        }
        let listener = try NWListener(using: parameters, on: nwPort)
        let handler = self.handler
        listener.newConnectionHandler = { connection in
            HTTPConnection(connection: connection).start(handler: handler)
        }
        let onStateChange = self.onStateChange
        listener.stateUpdateHandler = { [weak self] state in
            switch state {
            case .setup, .waiting:
                onStateChange(.starting)
            case .ready:
                onStateChange(.listening)
            case .failed(let error):
                onStateChange(.failed(error.localizedDescription))
                self?.queue.async { [weak self] in self?.listener = nil }
            case .cancelled:
                onStateChange(.stopped)
            @unknown default:
                break
            }
        }
        self.listener = listener
        listener.start(queue: queue)
    }

    public func stop() {
        listener?.cancel()
        listener = nil
    }
}

// MARK: - Connection

final class HTTPConnection: @unchecked Sendable {
    private static let maxHeaderBytes = 64 * 1024
    private static let maxBodyBytes = 64 * 1024 * 1024

    let connection: NWConnection
    private let queue = DispatchQueue(label: "watershed.http.connection")
    private let lock = NSLock()
    private var closed = false
    private var currentTask: Task<Void, Never>?
    private let incoming: AsyncStream<Data>
    private let incomingContinuation: AsyncStream<Data>.Continuation

    init(connection: NWConnection) {
        self.connection = connection
        (incoming, incomingContinuation) = AsyncStream.makeStream(of: Data.self)
    }

    var isClosed: Bool { lock.withLock { closed } }

    var remoteDescription: String {
        if case .hostPort(let host, _) = connection.endpoint { return "\(host)" }
        return "\(connection.endpoint)"
    }

    func start(handler: @escaping HTTPHandler) {
        connection.stateUpdateHandler = { [self] state in
            switch state {
            case .failed, .cancelled: markClosed()
            default: break
            }
        }
        connection.start(queue: queue)
        receiveNext()
        Task { await self.serve(handler) }
    }

    private func receiveNext() {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 256 * 1024) {
            [self] data, _, isComplete, error in
            if let data, !data.isEmpty { incomingContinuation.yield(data) }
            if isComplete || error != nil {
                markClosed()
            } else {
                receiveNext()
            }
        }
    }

    /// Peer went away: stop reading and cancel any in-flight handler so
    /// generation stops instead of running for nobody.
    private func markClosed() {
        let task: Task<Void, Never>? = lock.withLock {
            if closed { return nil }
            closed = true
            return currentTask
        }
        incomingContinuation.finish()
        task?.cancel()
    }

    func close() {
        markClosed()
        connection.cancel()
    }

    func send(_ data: Data) async -> Bool {
        if isClosed { return false }
        return await withCheckedContinuation { continuation in
            connection.send(
                content: data,
                completion: .contentProcessed { error in
                    continuation.resume(returning: error == nil)
                })
        }
    }

    private func serve(_ handler: @escaping HTTPHandler) async {
        var iterator = incoming.makeAsyncIterator()
        var buffer = Data()
        let separator = Data("\r\n\r\n".utf8)

        while true {
            // Read the request head.
            var headEnd: Int?
            while headEnd == nil {
                if let r = buffer.range(of: separator) {
                    headEnd = r.upperBound - buffer.startIndex
                    break
                }
                if buffer.count > Self.maxHeaderBytes {
                    await sendError(431, "Request header too large")
                    close()
                    return
                }
                guard let chunk = await iterator.next() else {
                    close()
                    return
                }
                buffer.append(chunk)
            }
            guard let headEnd,
                let head = String(data: buffer.prefix(headEnd - 4), encoding: .utf8)
            else {
                await sendError(400, "Malformed request")
                close()
                return
            }

            var lines = head.components(separatedBy: "\r\n")
            let requestLine = lines.removeFirst().split(separator: " ")
            guard requestLine.count == 3 else {
                await sendError(400, "Malformed request line")
                close()
                return
            }
            var headers: [String: String] = [:]
            for line in lines {
                guard let colon = line.firstIndex(of: ":") else { continue }
                let name = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
                let value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
                headers[name] = value
            }

            if headers["transfer-encoding"]?.lowercased().contains("chunked") == true {
                await sendError(411, "Chunked request bodies are not supported; send Content-Length")
                close()
                return
            }
            let contentLength = Int(headers["content-length"] ?? "0") ?? -1
            guard contentLength >= 0, contentLength <= Self.maxBodyBytes else {
                await sendError(413, "Invalid or too large Content-Length")
                close()
                return
            }

            // curl (and some other clients) wait for this before sending a
            // large body; without it they stall for a second.
            if headers["expect"]?.lowercased() == "100-continue",
                buffer.count < headEnd + contentLength
            {
                _ = await send(Data("HTTP/1.1 100 Continue\r\n\r\n".utf8))
            }

            // Read the body.
            while buffer.count < headEnd + contentLength {
                guard let chunk = await iterator.next() else {
                    close()
                    return
                }
                buffer.append(chunk)
            }
            let start = buffer.startIndex
            let body = Data(buffer[(start + headEnd)..<(start + headEnd + contentLength)])
            buffer = Data(buffer[(start + headEnd + contentLength)...])

            let target = String(requestLine[1])
            let pathAndQuery = target.split(separator: "?", maxSplits: 1).map(String.init)
            let request = HTTPRequest(
                method: String(requestLine[0]).uppercased(),
                path: pathAndQuery[0],
                query: pathAndQuery.count > 1 ? pathAndQuery[1] : nil,
                headers: headers,
                body: body,
                remote: remoteDescription)

            let writer = HTTPResponseWriter(connection: self)
            let task = Task { await handler(request, writer) }
            let alreadyClosed: Bool = lock.withLock {
                currentTask = task
                return closed
            }
            if alreadyClosed { task.cancel() }
            await task.value
            lock.withLock { currentTask = nil }

            if isClosed || !request.keepAlive || !writer.keepAlive {
                close()
                return
            }
        }
    }

    private func sendError(_ status: Int, _ message: String) async {
        let writer = HTTPResponseWriter(connection: self)
        await writer.respondJSON(
            status: status, APIErrorBody(message: message, type: "invalid_request_error"))
    }
}

// MARK: - Response writer

public final class HTTPResponseWriter: @unchecked Sendable {
    private let connection: HTTPConnection
    private let lock = NSLock()
    private var _keepAlive = true
    private var _headSent = false

    init(connection: HTTPConnection) {
        self.connection = connection
    }

    var keepAlive: Bool { lock.withLock { _keepAlive } }
    public var headSent: Bool { lock.withLock { _headSent } }

    /// True once the client has disconnected.
    public var isClosed: Bool { connection.isClosed }

    static let corsHeaders: [(String, String)] = [
        ("Access-Control-Allow-Origin", "*"),
        ("Access-Control-Allow-Headers", "*"),
        ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
    ]

    private func head(status: Int, headers: [(String, String)]) -> Data {
        var text = "HTTP/1.1 \(status) \(Self.reason(status))\r\n"
        for (name, value) in headers + Self.corsHeaders {
            text += "\(name): \(value)\r\n"
        }
        text += "Server: watershed-next\r\n\r\n"
        return Data(text.utf8)
    }

    @discardableResult
    public func respond(
        status: Int, contentType: String? = nil, body: Data = Data(),
        headers: [(String, String)] = []
    ) async -> Bool {
        lock.withLock { _headSent = true }
        var all = headers
        if let contentType { all.append(("Content-Type", contentType)) }
        all.append(("Content-Length", "\(body.count)"))
        return await connection.send(head(status: status, headers: all) + body)
    }

    @discardableResult
    public func respondJSON<T: Encodable>(status: Int = 200, _ value: T) async -> Bool {
        let body = (try? Self.encoder.encode(value)) ?? Data("{}".utf8)
        return await respond(status: status, contentType: "application/json", body: body)
    }

    /// Begin a Server-Sent Events response. The connection closes when the
    /// handler returns.
    @discardableResult
    public func startEventStream() async -> Bool {
        lock.withLock {
            _keepAlive = false
            _headSent = true
        }
        return await connection.send(
            head(
                status: 200,
                headers: [
                    ("Content-Type", "text/event-stream; charset=utf-8"),
                    ("Cache-Control", "no-cache"),
                    ("Connection", "close"),
                    ("X-Accel-Buffering", "no"),
                ]))
    }

    /// Send one `data:` event. Returns false if the client has gone.
    @discardableResult
    public func sendEvent<T: Encodable>(_ value: T) async -> Bool {
        guard let json = try? Self.encoder.encode(value) else { return false }
        return await connection.send(Data("data: ".utf8) + json + Data("\n\n".utf8))
    }

    @discardableResult
    public func sendRawEvent(_ text: String) async -> Bool {
        await connection.send(Data(text.utf8))
    }

    static let encoder: JSONEncoder = {
        let e = JSONEncoder()
        e.outputFormatting = [.withoutEscapingSlashes, .sortedKeys]
        return e
    }()

    static func reason(_ status: Int) -> String {
        switch status {
        case 200: "OK"
        case 204: "No Content"
        case 400: "Bad Request"
        case 401: "Unauthorized"
        case 404: "Not Found"
        case 405: "Method Not Allowed"
        case 411: "Length Required"
        case 413: "Payload Too Large"
        case 431: "Request Header Fields Too Large"
        case 500: "Internal Server Error"
        case 503: "Service Unavailable"
        default: "Status"
        }
    }
}
