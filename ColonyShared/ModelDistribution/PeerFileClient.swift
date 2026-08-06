import Foundation
import Network
import CryptoKit

// Pulls a single file from a peer's PeerFileServer over a fresh TCP connection.
// Writes the received bytes directly to `destination`, reports progress in
// bytes, and verifies the response length matches the expected payload size.
//
// Each fetch opens a dedicated connection: simple, lets us run several fetches
// in parallel against the same peer, and matches the one-request-per-connection
// server contract.
nonisolated enum PeerFileClient {

    struct FetchResult: Equatable {
        var bytesWritten: Int64
        var totalSize: Int64
        var sha256: String?
    }

    static func fetch(
        host: String,
        port: UInt16,
        request: PeerFileRequest,
        destination: URL,
        destinationOffset: Int64? = nil,
        destinationLogicalSize: Int64? = nil,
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
        let shouldAppend = destinationOffset == nil
            && request.offset > 0
            && existingBytes == request.offset
        let preserveExisting = destinationOffset != nil || shouldAppend
        if !preserveExisting {
            FileManager.default.createFile(atPath: destination.path, contents: nil)
        } else if !FileManager.default.fileExists(atPath: destination.path) {
            FileManager.default.createFile(atPath: destination.path, contents: nil)
        }
        let handle = try FileHandle(forWritingTo: destination)
        defer { try? handle.close() }
        if let destinationLogicalSize {
            guard destinationLogicalSize >= 0 else {
                throw PeerFileError.ioError("Destination logical size cannot be negative")
            }
            try handle.truncate(atOffset: UInt64(destinationLogicalSize))
        }
        let writeOffset = destinationOffset ?? (shouldAppend ? request.offset : 0)
        guard writeOffset >= 0 else {
            throw PeerFileError.ioError("Destination offset cannot be negative")
        }
        try handle.seek(toOffset: UInt64(writeOffset))

        var payloadReceived: Int64 = 0
        let progressBase = shouldAppend ? request.offset : 0
        var hasher = SHA256()
        if shouldAppend {
            progress?(progressBase)
        }
        if !buffer.isEmpty {
            let chunk = buffer.prefix(Int(min(Int64(buffer.count), header.length)))
            try handle.write(contentsOf: chunk)
            hasher.update(data: chunk)
            payloadReceived += Int64(chunk.count)
            progress?(progressBase + payloadReceived)
        }

        while payloadReceived < header.length {
            guard let data = try await receive(connection: connection) else {
                throw PeerFileError.truncated(
                    expected: header.length,
                    received: payloadReceived
                )
            }
            let remaining = header.length - payloadReceived
            let chunk = data.prefix(Int(min(Int64(data.count), remaining)))
            try handle.write(contentsOf: chunk)
            hasher.update(data: chunk)
            payloadReceived += Int64(chunk.count)
            progress?(progressBase + payloadReceived)
        }

        if payloadReceived != header.length {
            throw PeerFileError.truncated(expected: header.length, received: payloadReceived)
        }
        try handle.synchronize()

        let actualChecksum = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        if let expectedChecksum = header.sha256,
           expectedChecksum.caseInsensitiveCompare(actualChecksum) != .orderedSame {
            throw PeerFileError.checksumMismatch(
                expected: expectedChecksum,
                actual: actualChecksum
            )
        }

        return FetchResult(
            bytesWritten: progressBase + payloadReceived,
            totalSize: header.totalSize,
            sha256: actualChecksum
        )
    }

    // MARK: - Connection helpers

    private static func connect(_ connection: NWConnection, queue: DispatchQueue) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            let gate = PeerConnectionGate()

            connection.stateUpdateHandler = { state in
                switch state {
                case .ready:
                    gate.resumeOnce { continuation.resume() }
                case .failed(let error):
                    gate.resumeOnce { continuation.resume(throwing: error) }
                case .cancelled:
                    gate.resumeOnce {
                        continuation.resume(throwing: PeerFileError.connectionFailed)
                    }
                default:
                    break
                }
            }
            connection.start(queue: queue)
            queue.asyncAfter(deadline: .now() + 5) {
                gate.resumeOnce {
                    connection.cancel()
                    continuation.resume(throwing: PeerFileError.connectionFailed)
                }
            }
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

nonisolated private final class PeerConnectionGate: @unchecked Sendable {
    private let lock = NSLock()
    private var resumed = false

    nonisolated func resumeOnce(_ body: () -> Void) {
        lock.lock()
        guard !resumed else {
            lock.unlock()
            return
        }
        resumed = true
        lock.unlock()
        body()
    }
}

nonisolated private func fileSizeIfExists(at url: URL) -> Int64 {
    guard let values = try? url.resourceValues(forKeys: [.fileSizeKey]),
          let fileSize = values.fileSize
    else {
        return 0
    }
    return Int64(fileSize)
}
