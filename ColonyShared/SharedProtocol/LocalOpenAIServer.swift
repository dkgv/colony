import Foundation
import Network

// Minimal OpenAI-compatible local HTTP server.
// - Binds to 127.0.0.1 by default
// - Accepts all requests (no auth)
// - Implements:
//   - GET /v1/models
//   - GET /v1/models/{model}
//   - POST /v1/chat/completions (supports stream: true via SSE)
//   - POST /v1/completions (legacy compatibility)
//
final class LocalOpenAIServer: @unchecked Sendable {
    typealias TextGenerationHandler = @Sendable (
        _ prompt: String,
        _ historyText: String,
        _ maxTokens: Int?,
        _ modelID: String
    ) -> AsyncThrowingStream<String, Error>

    private let port: UInt16
    private var listener: NWListener?
    private let queue = DispatchQueue(label: "colony.openai.server", qos: .userInitiated)
    private var currentModelID: String = ""
    private let chatAdapter: OpenAIChatModelAdapter
    private let generateText: TextGenerationHandler

    init(
        port: UInt16 = 11435,
        chatAdapter: OpenAIChatModelAdapter = GenericToolCallingAdapter(),
        generateText: @escaping TextGenerationHandler = LocalOpenAIServer.unavailableGenerator
    ) {
        self.port = port
        self.chatAdapter = chatAdapter
        self.generateText = generateText
    }

    func start(modelID: String) async throws {
        currentModelID = modelID
        guard let nwPort = NWEndpoint.Port(rawValue: port) else {
            throw NSError(domain: "LocalOpenAIServer", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid port \(port)"])
        }

        // Bind to loopback only
        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true

        let listener = try NWListener(using: params, on: nwPort)
        listener.newConnectionHandler = { [weak self] conn in
            guard let self else { return }
            Task { @MainActor in
                conn.start(queue: self.queue)
                self.handleConnection(conn, modelID: self.currentModelID)
            }
        }
        listener.stateUpdateHandler = { state in
            if case .failed(let err) = state {
                print("[OpenAI] listener failed: \(err)")
            }
        }
        listener.start(queue: queue)
        self.listener = listener
        print("[OpenAI] Listening on http://127.0.0.1:\(port)")
    }

    func stop() {
        listener?.cancel()
        listener = nil
    }

    func updateModelID(_ modelID: String) {
        currentModelID = modelID
    }

    nonisolated private static func unavailableGenerator(
        prompt: String,
        historyText: String,
        maxTokens: Int?,
        modelID: String
    ) -> AsyncThrowingStream<String, Error> {
        AsyncThrowingStream { continuation in
            continuation.finish(throwing: NSError(
                domain: "LocalOpenAIServer",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "No generation backend configured"]
            ))
        }
    }

    // MARK: - Per-connection

    private func handleConnection(_ conn: NWConnection, modelID: String) {
        var buffer = Data()
        func read() {
            conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { data, _, isComplete, error in
                if let data, !data.isEmpty {
                    buffer.append(data)
                    if let request = HTTPRequestParser.parse(from: &buffer) {
                        Task { await self.dispatch(request, on: conn, modelID: modelID) }
                        return
                    }
                }
                if isComplete || error != nil {
                    conn.cancel()
                    return
                }
                read()
            }
        }
        read()
    }

    // MARK: - Routing

    private func dispatch(_ req: HTTPRequest, on conn: NWConnection, modelID: String) async {
        let path = req.routePath
        switch (req.method, path) {
        case ("OPTIONS", _):
            writeNoContent(conn, status: 204)
        case ("GET", "/v1/models"), ("GET", "/models"):
            await handleModels(on: conn, modelID: modelID)
        case ("GET", "/v1/models/\(modelID)"), ("GET", "/models/\(modelID)"):
            await handleModel(on: conn, modelID: modelID)
        case ("POST", "/v1/chat/completions"), ("POST", "/chat/completions"):
            await handleChatCompletions(req, on: conn, modelID: modelID)
        case ("POST", "/v1/completions"), ("POST", "/completions"):
            await handleCompletions(req, on: conn, modelID: modelID)
        default:
            writeError(conn, status: 404, message: "Not found", type: "invalid_request_error")
        }
    }

    private func handleModels(on conn: NWConnection, modelID: String) async {
        let response: [String: Any] = [
            "object": "list",
            "data": [
                modelObject(modelID)
            ]
        ]
        writeJSON(conn, status: 200, body: response)
    }

    private func handleModel(on conn: NWConnection, modelID: String) async {
        writeJSON(conn, status: 200, body: modelObject(modelID))
    }

    private func modelObject(_ modelID: String) -> [String: Any] {
        [
            "id": modelID,
            "object": "model",
            "created": 0,
            "owned_by": "colony"
        ]
    }

    private struct StreamOptions: Decodable {
        let include_usage: Bool?
    }

    private func handleChatCompletions(_ req: HTTPRequest, on conn: NWConnection, modelID: String) async {
        guard let body = req.body else {
            writeError(conn, status: 400, message: "Missing request body", type: "invalid_request_error")
            return
        }

        let decoder = JSONDecoder()
        let request: OpenAIChatRequest
        do {
            request = try decoder.decode(OpenAIChatRequest.self, from: body)
        } catch {
            writeError(conn, status: 400, message: "Invalid JSON: \(error.localizedDescription)", type: "invalid_request_error")
            return
        }

        let prompt = chatAdapter.prompt(for: request)
        let historyText = request.historyText
        let maxTokens = request.max_completion_tokens ?? request.max_tokens ?? 256
        let wantsStream = request.stream ?? false
        let hasTools = request.tools?.isEmpty == false && request.tool_choice?.stringValue != "none"
        print("[OpenAI] /v1/chat/completions stream=\(wantsStream) model=\(request.model) tools=\(hasTools) maxTokens=\(maxTokens)")

        if wantsStream {
            do {
                try await writeSSEHeaders(conn)
            } catch {
                conn.cancel()
                return
            }
            let id = "chatcmpl-\(UUID().uuidString)"
            let created = Int(Date().timeIntervalSince1970)
            let model = request.model

            var first = true
            var accumulated = ""
            let keepAlive = startSSEKeepAlive(conn)
            defer { keepAlive.cancel() }

            do {
                for try await chunk in generateText(prompt, historyText, maxTokens, modelID) {
                    if first { keepAlive.cancel() }
                    accumulated += chunk
                    if hasTools {
                        continue
                    }
                    var delta: [String: Any] = ["content": chunk]
                    if first {
                        delta["role"] = "assistant"
                        first = false
                    }
                    let event: [String: Any] = [
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [[
                            "index": 0,
                            "delta": delta,
                            "finish_reason": NSNull(),
                            "logprobs": NSNull()
                        ]],
                        "usage": NSNull()
                    ]
                    try await writeSSEEvent(conn, event)
                }
            } catch {
                try? await writeSSEEvent(conn, streamingError(message: "Generation error: \(error.localizedDescription)"))
                try? await writeSSEDone(conn)
                return
            }

            if hasTools, case .toolCalls(let toolCalls) = chatAdapter.output(from: accumulated, request: request) {
                try? await writeStreamingToolCalls(
                    toolCalls,
                    conn: conn,
                    id: id,
                    created: created,
                    model: model
                )
                if request.stream_options?.include_usage == true {
                    try? await writeSSEEvent(conn, [
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": usage(prompt: prompt, completion: accumulated)
                    ])
                }
                try? await writeSSEDone(conn)
                return
            } else if hasTools, !accumulated.isEmpty {
                let delta: [String: Any] = ["role": "assistant", "content": accumulated]
                try? await writeSSEEvent(conn, [
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [[
                        "index": 0,
                        "delta": delta,
                        "finish_reason": NSNull(),
                        "logprobs": NSNull()
                    ]],
                    "usage": NSNull()
                ])
            }

            let final: [String: Any] = [
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [[
                    "index": 0,
                    "delta": [:],
                    "finish_reason": "stop",
                    "logprobs": NSNull()
                ]],
                "usage": NSNull()
            ]
            try? await writeSSEEvent(conn, final)

            if request.stream_options?.include_usage == true {
                try? await writeSSEEvent(conn, [
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [],
                    "usage": usage(prompt: prompt, completion: accumulated)
                ])
            }

            try? await writeSSEDone(conn)
        } else {
            var fullText = ""
            do {
                for try await chunk in generateText(prompt, historyText, maxTokens, modelID) {
                    fullText += chunk
                }
            } catch {
                writeError(conn, status: 500, message: "Generation error: \(error.localizedDescription)", type: "server_error")
                return
            }

            if hasTools, case .toolCalls(let toolCalls) = chatAdapter.output(from: fullText, request: request) {
                let response: [String: Any] = [
                    "id": "chatcmpl-\(UUID().uuidString)",
                    "object": "chat.completion",
                    "created": Int(Date().timeIntervalSince1970),
                    "model": request.model,
                    "choices": [[
                        "index": 0,
                        "message": [
                            "role": "assistant",
                            "content": NSNull(),
                            "refusal": NSNull(),
                            "tool_calls": toolCalls.map(\.responseObject)
                        ],
                        "finish_reason": "tool_calls",
                        "logprobs": NSNull()
                    ]],
                    "usage": usage(prompt: prompt, completion: fullText)
                ]
                writeJSON(conn, status: 200, body: response)
                return
            }

            let response: [String: Any] = [
                "id": "chatcmpl-\(UUID().uuidString)",
                "object": "chat.completion",
                "created": Int(Date().timeIntervalSince1970),
                "model": request.model,
                "choices": [[
                    "index": 0,
                    "message": [
                        "role": "assistant",
                        "content": fullText,
                        "refusal": NSNull(),
                        "tool_calls": NSNull()
                    ],
                    "finish_reason": "stop",
                    "logprobs": NSNull()
                ]],
                "usage": usage(prompt: prompt, completion: fullText)
            ]
            writeJSON(conn, status: 200, body: response)
        }
    }

    private struct CompletionsRequest: Decodable {
        let model: String
        let prompt: CompletionPrompt?
        let max_tokens: Int?
        let stream: Bool?
        let stream_options: StreamOptions?
    }

    private enum CompletionPrompt: Decodable {
        case text(String)
        case texts([String])

        init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            if let text = try? container.decode(String.self) {
                self = .text(text)
            } else if let texts = try? container.decode([String].self) {
                self = .texts(texts)
            } else {
                self = .text("")
            }
        }

        var text: String {
            switch self {
            case .text(let text): return text
            case .texts(let texts): return texts.joined(separator: "\n")
            }
        }
    }

    private func handleCompletions(_ req: HTTPRequest, on conn: NWConnection, modelID: String) async {
        guard let body = req.body else {
            writeError(conn, status: 400, message: "Missing request body", type: "invalid_request_error")
            return
        }

        let request: CompletionsRequest
        do {
            request = try JSONDecoder().decode(CompletionsRequest.self, from: body)
        } catch {
            writeError(conn, status: 400, message: "Invalid JSON: \(error.localizedDescription)", type: "invalid_request_error")
            return
        }

        let prompt = request.prompt?.text ?? ""
        let maxTokens = request.max_tokens ?? 256

        let id = "cmpl-\(UUID().uuidString)"
        let created = Int(Date().timeIntervalSince1970)
        if request.stream == true {
            do {
                try await writeSSEHeaders(conn)
            } catch {
                conn.cancel()
                return
            }
            var accumulated = ""
            let keepAlive = startSSEKeepAlive(conn)
            defer { keepAlive.cancel() }
            var firstChunk = true
            do {
                for try await chunk in generateText(prompt, prompt, maxTokens, modelID) {
                    if firstChunk { keepAlive.cancel(); firstChunk = false }
                    accumulated += chunk
                    try await writeSSEEvent(conn, [
                        "id": id,
                        "object": "text_completion",
                        "created": created,
                        "model": request.model,
                        "choices": [[
                            "text": chunk,
                            "index": 0,
                            "finish_reason": NSNull(),
                            "logprobs": NSNull()
                        ]]
                    ])
                }
            } catch {
                try? await writeSSEEvent(conn, streamingError(message: "Generation error: \(error.localizedDescription)"))
                try? await writeSSEDone(conn)
                return
            }
            try? await writeSSEEvent(conn, [
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": request.model,
                "choices": [[
                    "text": "",
                    "index": 0,
                    "finish_reason": "stop",
                    "logprobs": NSNull()
                ]],
                "usage": request.stream_options?.include_usage == true ? usage(prompt: prompt, completion: accumulated) : NSNull()
            ])
            try? await writeSSEDone(conn)
        } else {
            var fullText = ""
            do {
                for try await chunk in generateText(prompt, prompt, maxTokens, modelID) {
                    fullText += chunk
                }
            } catch {
                writeError(conn, status: 500, message: "Generation error: \(error.localizedDescription)", type: "server_error")
                return
            }
            writeJSON(conn, status: 200, body: [
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": request.model,
                "choices": [[
                    "text": fullText,
                    "index": 0,
                    "finish_reason": "stop",
                    "logprobs": NSNull()
                ]],
                "usage": usage(prompt: prompt, completion: fullText)
            ])
        }
    }

    // MARK: - Write helpers

    private func writeStreamingToolCalls(
        _ toolCalls: [OpenAIToolCall],
        conn: NWConnection,
        id: String,
        created: Int,
        model: String
    ) async throws {
        try await writeSSEEvent(conn, [
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [[
                "index": 0,
                "delta": [
                    "role": "assistant",
                    "tool_calls": toolCalls.enumerated().map { offset, toolCall in
                        toolCall.streamingDeltaObject(index: offset)
                    }
                ],
                "finish_reason": NSNull(),
                "logprobs": NSNull()
            ]],
            "usage": NSNull()
        ])

        try await writeSSEEvent(conn, [
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [[
                "index": 0,
                "delta": [:],
                "finish_reason": "tool_calls",
                "logprobs": NSNull()
            ]],
            "usage": NSNull()
        ])
    }

    private func writeJSON(_ conn: NWConnection, status: Int, body: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: body) else {
            conn.cancel(); return
        }
        let requestID = "req_\(UUID().uuidString)"
        var payload = httpResponseHead(status: status, fields: [
            ("Content-Type", "application/json"),
            ("Content-Length", "\(data.count)"),
            ("Connection", "close"),
            ("Access-Control-Allow-Origin", "*"),
            ("Access-Control-Allow-Headers", "authorization, content-type, openai-organization, openai-project, x-client-request-id"),
            ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
            ("OpenAI-Version", "2020-10-01"),
            ("X-Request-Id", requestID)
        ])
        payload.append(data)
        conn.send(content: payload, completion: .contentProcessed { _ in conn.cancel() })
    }

    private func writeError(
        _ conn: NWConnection,
        status: Int,
        message: String,
        type: String,
        param: String? = nil,
        code: String? = nil
    ) {
        let paramValue: Any = param.map { $0 as Any } ?? NSNull()
        let codeValue: Any = code.map { $0 as Any } ?? NSNull()
        writeJSON(conn, status: status, body: [
            "error": [
                "message": message,
                "type": type,
                "param": paramValue,
                "code": codeValue
            ]
        ])
    }

    private func writeNoContent(_ conn: NWConnection, status: Int) {
        let payload = httpResponseHead(status: status, fields: [
            ("Content-Length", "0"),
            ("Connection", "close"),
            ("Access-Control-Allow-Origin", "*"),
            ("Access-Control-Allow-Headers", "authorization, content-type, openai-organization, openai-project, x-client-request-id"),
            ("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        ])
        conn.send(content: payload, completion: .contentProcessed { _ in conn.cancel() })
    }

    private func writeSSEHeaders(_ conn: NWConnection) async throws {
        let requestID = "req_\(UUID().uuidString)"
        let payload = httpResponseHead(status: 200, fields: [
            ("Content-Type", "text/event-stream"),
            ("Cache-Control", "no-cache"),
            ("Connection", "keep-alive"),
            ("Access-Control-Allow-Origin", "*"),
            ("OpenAI-Version", "2020-10-01"),
            ("X-Request-Id", requestID)
        ])
        try await send(payload, on: conn)
    }

    private func writeSSEEvent(_ conn: NWConnection, _ obj: [String: Any]) async throws {
        guard let data = try? JSONSerialization.data(withJSONObject: obj),
              let line = String(data: data, encoding: .utf8) else { return }
        let payload = "data: \(line)\r\n\r\n"
        try await send(Data(payload.utf8), on: conn)
    }

    private func writeSSEDone(_ conn: NWConnection) async throws {
        try await send(Data("data: [DONE]\r\n\r\n".utf8), on: conn)
        conn.cancel()
    }

    private func writeSSEKeepAlive(_ conn: NWConnection) async throws {
        try await send(Data(": keep-alive\r\n\r\n".utf8), on: conn)
    }

    private func startSSEKeepAlive(_ conn: NWConnection, intervalSeconds: UInt64 = 2) -> Task<Void, Never> {
        Task { [weak self] in
            guard let self else { return }
            try? await self.writeSSEKeepAlive(conn)
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: intervalSeconds * 1_000_000_000)
                if Task.isCancelled { return }
                try? await self.writeSSEKeepAlive(conn)
            }
        }
    }

    private func httpResponseHead(status: Int, fields: [(String, String)]) -> Data {
        var lines = ["HTTP/1.1 \(status) \(statusText(status))"]
        lines.append(contentsOf: fields.map { "\($0.0): \($0.1)" })
        return Data((lines.joined(separator: "\r\n") + "\r\n\r\n").utf8)
    }

    private func send(_ payload: Data, on conn: NWConnection) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            conn.send(content: payload, completion: .contentProcessed { error in
                if let error {
                    continuation.resume(throwing: error)
                } else {
                    continuation.resume()
                }
            })
        }
    }

    private func statusText(_ status: Int) -> String {
        switch status {
        case 200: return "OK"
        case 204: return "No Content"
        case 400: return "Bad Request"
        case 401: return "Unauthorized"
        case 404: return "Not Found"
        case 500: return "Internal Server Error"
        default: return "OK"
        }
    }

    private func usage(prompt: String, completion: String) -> [String: Any] {
        let promptTokens = approximateTokenCount(prompt)
        let completionTokens = approximateTokenCount(completion)
        return [
            "prompt_tokens": promptTokens,
            "completion_tokens": completionTokens,
            "total_tokens": promptTokens + completionTokens
        ]
    }

    private func approximateTokenCount(_ text: String) -> Int {
        max(0, Int((Double(text.count) / 4.0).rounded(.up)))
    }

    private func streamingError(message: String) -> [String: Any] {
        [
            "error": [
                "message": message,
                "type": "server_error",
                "param": NSNull(),
                "code": NSNull()
            ]
        ]
    }
}

// MARK: - Tiny HTTP parser

struct HTTPRequest {
    let method: String
    let path: String
    let headers: [String: String]
    let body: Data?

    var routePath: String {
        path.split(separator: "?", maxSplits: 1).first.map(String.init) ?? path
    }
}

enum HTTPRequestParser {
    static func parse(from buffer: inout Data) -> HTTPRequest? {
        guard let range = buffer.range(of: Data("\r\n\r\n".utf8)) else { return nil }
        let headerData = buffer.subdata(in: 0..<range.lowerBound)
        let remainderData = buffer.subdata(in: range.upperBound..<buffer.count)

        guard let headerString = String(data: headerData, encoding: .utf8) else { return nil }
        var lines = headerString.components(separatedBy: "\r\n")
        guard let requestLine = lines.first else { return nil }
        lines.removeFirst()

        let parts = requestLine.split(separator: " ")
        guard parts.count >= 2 else { return nil }
        let method = String(parts[0])
        let path = String(parts[1])

        var headers: [String: String] = [:]
        for line in lines where !line.isEmpty {
            if let idx = line.firstIndex(of: ":") {
                let key = String(line[..<idx]).lowercased()
                let value = line[line.index(after: idx)...].trimmingCharacters(in: .whitespaces)
                headers[key] = value
            }
        }

        var body: Data? = nil
        if let cl = headers["content-length"], let length = Int(cl) {
            // If we don't have the full body yet, wait for more data
            if remainderData.count < length {
                return nil
            }
            let bodySlice = remainderData.prefix(length)
            body = Data(bodySlice)
            let newRemainder = remainderData.dropFirst(length)
            buffer = Data(newRemainder)
        } else {
            // No body; consume headers only
            buffer = Data(remainderData)
        }

        return HTTPRequest(method: method, path: path, headers: headers, body: body)
    }
}
