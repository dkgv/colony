import Foundation
import Network

// Pulls a single file from a peer's PeerFileServer over a fresh TCP connection.
// Writes the received bytes directly to `destination`, reports progress in
// bytes, and verifies the response length matches the expected payload size.
//
// Each fetch opens a dedicated connection: simple, lets us run several fetches
// in parallel against the same peer, and matches the one-request-per-connection
// server contract.
enum PeerFileClient {

    struct FetchResult: Equatable {
        var bytesWritten: Int64
        var totalSize: Int64
    }

    static func fetch(
        host: String,
        port: UInt16,
        request: PeerFileRequest,
        destination: URL,
        progress: ((Int64) -> Void)? = nil,
        queue: DispatchQueue = DispatchQueue(label: "colony.peerfile.client", qos: .userInitiated)
    ) async throws -> FetchResult {
        guard let nwPort = NWEndpoint.Port(rawValue: port) else {
            throw PeerFileError.invalidPort(port)
        }
        let connection = NWConnection(host: NWEndpoint.Host(host), port: nwPort, using: .tcp(to: host))
        defer { connection.cancel() }
        try await connect(connection, queue: queue)

        var requestLine = try JSONEncoder().encode(request)
        requestLine.append(UInt8(ascii: "\n"))
        try await sendData(connection, requestLine)

        var buffer = Data()
        let header = try await readResponseHeader(connection, buffer: &buffer)
        switch header.status {
        case .ok:
            break
        case .notFound:
            throw PeerFileError.fileNotFound(request.name)
        case .badRequest, .error:
            throw PeerFileError.remote(header.status, header.message)
        }

        try FileManager.default.createDirectory(
            at: destination.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let existingBytes = fileSizeIfExists(at: destination)
        let shouldAppend = request.offset > 0 && existingBytes == request.offset
        if !shouldAppend {
            FileManager.default.createFile(atPath: destination.path, contents: nil)
        }
        let handle = try FileHandle(forWritingTo: destination)
        defer { try? handle.close() }
        if shouldAppend {
            try handle.seekToEnd()
        }

        var received: Int64 = shouldAppend ? request.offset : 0
        let targetReceived = received + header.length
        if shouldAppend {
            progress?(received)
        }
        if !buffer.isEmpty {
            let chunk = buffer.prefix(Int(min(Int64(buffer.count), header.length)))
            try handle.write(contentsOf: chunk)
            received += Int64(chunk.count)
            progress?(received)
        }

        while received < targetReceived {
            guard let data = try await receive(connection: connection) else {
                throw PeerFileError.truncated(expected: targetReceived, received: received)
            }
            try handle.write(contentsOf: data)
            received += Int64(data.count)
            progress?(received)
        }

        if received != targetReceived {
            throw PeerFileError.truncated(expected: targetReceived, received: received)
        }

        return FetchResult(bytesWritten: received, totalSize: header.totalSize)
    }

    // MARK: - Connection helpers

    private static func connect(_ connection: NWConnection, queue: DispatchQueue) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            actor ResumeOnce {
                private var didResume = false
                func tryResume(_ block: () -> Void) {
                    guard !didResume else { return }
                    didResume = true
                    block()
                }
            }
            let resumeOnce = ResumeOnce()

            connection.stateUpdateHandler = { state in
                switch state {
                case .ready:
                    Task { await resumeOnce.tryResume { continuation.resume() } }
                case .failed(let error):
                    Task { await resumeOnce.tryResume { continuation.resume(throwing: error) } }
                case .cancelled:
                    Task { await resumeOnce.tryResume { continuation.resume(throwing: PeerFileError.connectionFailed) } }
                default:
                    break
                }
            }
            connection.start(queue: queue)
        }
    }

    private static func sendData(_ connection: NWConnection, _ data: Data) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            connection.send(content: data, completion: .contentProcessed { error in
                if let error {
                    continuation.resume(throwing: error)
                } else {
                    continuation.resume()
                }
            })
        }
    }

    private static func receive(connection: NWConnection) async throws -> Data? {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Data?, Error>) in
            connection.receive(minimumIncompleteLength: 1, maximumLength: 64 * 1024) { data, _, isComplete, error in
                if let error {
                    continuation.resume(throwing: error)
                    return
                }
                if isComplete && (data?.isEmpty ?? true) {
                    continuation.resume(returning: nil)
                    return
                }
                continuation.resume(returning: data)
            }
        }
    }

    private static func readResponseHeader(
        _ connection: NWConnection,
        buffer: inout Data
    ) async throws -> PeerFileResponse {
        while true {
            if let nl = buffer.firstIndex(of: UInt8(ascii: "\n")) {
                let line = buffer[buffer.startIndex..<nl]
                let rest = buffer[(nl + 1)...]
                buffer = Data(rest)
                guard !line.isEmpty else {
                    throw PeerFileError.invalidRequest("empty response header")
                }
                return try JSONDecoder().decode(PeerFileResponse.self, from: Data(line))
            }
            if buffer.count > 64 * 1024 {
                throw PeerFileError.invalidRequest("response header too large")
            }
            guard let data = try await receive(connection: connection), !data.isEmpty else {
                throw PeerFileError.invalidRequest("connection closed before response header")
            }
            buffer.append(data)
        }
    }
}

private func fileSizeIfExists(at url: URL) -> Int64 {
    guard let values = try? url.resourceValues(forKeys: [.fileSizeKey]),
          let fileSize = values.fileSize
    else {
        return 0
    }
    return Int64(fileSize)
}
