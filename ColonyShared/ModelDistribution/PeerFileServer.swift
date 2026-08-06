import Foundation
import Network
import CryptoKit

// Serves snapshot files to peers over a dedicated TCP port. One PeerFileRequest
// per connection; the server reads the request, writes the response header,
// streams the requested byte range, and closes the connection. Bytes are
// chunked rather than loaded into memory at once so large safetensors files
// don't pin memory.
nonisolated final class PeerFileServer: @unchecked Sendable {
    typealias SnapshotResolver = @Sendable (_ repo: String, _ revision: String) async -> URL

    private let port: UInt16
    private let queue: DispatchQueue
    private let chunkSize: Int
    private let resolve: SnapshotResolver
    private var listener: NWListener?

    init(
        port: UInt16,
        queue: DispatchQueue = DispatchQueue(label: "colony.peerfile.server", qos: .userInitiated),
        chunkSize: Int = 1 << 20,
        snapshotDirectoryFor: @escaping SnapshotResolver = { repo, revision in
            await MainActor.run {
                SnapshotCache.snapshotDirectory(repo: repo, revision: revision)
            }
        }
    ) {
        self.port = port
        self.queue = queue
        self.chunkSize = chunkSize
        self.resolve = snapshotDirectoryFor
    }

    // Returns the port the listener is actually bound on. Useful in tests that
    // pass `0` to let the kernel pick a free port.
    var boundPort: UInt16 {
        listener?.port?.rawValue ?? port
    }

    func start() throws {
        let nwPort: NWEndpoint.Port
        if port == 0 {
            nwPort = .any
        } else {
            guard let p = NWEndpoint.Port(rawValue: port) else {
                throw PeerFileError.invalidPort(port)
            }
            nwPort = p
        }
        let l = try NWListener(using: .tcp, on: nwPort)
        let ready = DispatchSemaphore(value: 0)
        l.newConnectionHandler = { [weak self] connection in
            guard let self else { return }
            connection.start(queue: self.queue)
            Task { await self.serve(connection) }
        }
        l.stateUpdateHandler = { state in
            switch state {
            case .ready:
                ready.signal()
            case .failed(let err):
                print("[PeerFileServer] listener failed: \(err)")
                ready.signal()
            default:
                break
            }
        }
        l.start(queue: queue)
        listener = l
        guard ready.wait(timeout: .now() + 2) == .success else {
            l.cancel()
            listener = nil
            throw PeerFileError.connectionFailed
        }
        if case .failed = l.state {
            l.cancel()
            listener = nil
            throw PeerFileError.connectionFailed
        }
        print("[PeerFileServer] listening on port \(l.port?.rawValue ?? port)")
    }

    func stop() {
        listener?.cancel()
        listener = nil
    }

    // MARK: - Request handling

    private func serve(_ connection: NWConnection) async {
        defer { connection.cancel() }

        let request: PeerFileRequest
        do {
            request = try await readRequest(connection)
        } catch {
            await send(connection, response: .badRequest(error.localizedDescription))
            return
        }

        do {
            let snapshotDirectory = await resolve(request.repo, request.revision)
            let fileURL = try PeerFilePathValidator.resolveSafePath(
                name: request.name,
                in: snapshotDirectory
            )

            guard let attributes = try? FileManager.default.attributesOfItem(atPath: fileURL.path),
                  let totalSize = (attributes[.size] as? NSNumber)?.int64Value
            else {
                await send(connection, response: .notFound(request.name))
                return
            }

            let (offset, length) = try resolveRange(request: request, totalSize: totalSize)
            if request.requiresVerifiedSparseRange == true {
                try validateSparseRange(
                    fileURL: fileURL,
                    request: request,
                    offset: offset,
                    length: length
                )
            }
            let checksum = try checksum(file: fileURL, offset: offset, length: length)
            await send(
                connection,
                response: .ok(length: length, totalSize: totalSize, sha256: checksum)
            )
            try await streamBody(connection, file: fileURL, offset: offset, length: length)
        } catch let error as PeerFileError {
            switch error {
            case .unsafePath:
                await send(connection, response: .badRequest(error.localizedDescription))
            case .rangeOutOfBounds:
                await send(connection, response: .badRequest(error.localizedDescription))
            default:
                await send(connection, response: .error(error.localizedDescription))
            }
        } catch {
            await send(connection, response: .error(error.localizedDescription))
        }
    }

    private func resolveRange(request: PeerFileRequest, totalSize: Int64) throws -> (Int64, Int64) {
        guard request.offset >= 0, request.offset <= totalSize else {
            throw PeerFileError.rangeOutOfBounds(
                offset: request.offset,
                length: request.length,
                fileSize: totalSize
            )
        }
        let remaining = totalSize - request.offset
        let length: Int64
        if request.length < 0 {
            length = remaining
        } else if request.length <= remaining {
            length = request.length
        } else {
            throw PeerFileError.rangeOutOfBounds(
                offset: request.offset,
                length: request.length,
                fileSize: totalSize
            )
        }
        return (request.offset, length)
    }

    private func readRequest(_ connection: NWConnection) async throws -> PeerFileRequest {
        var buffer = Data()
        while true {
            let chunk = try await receive(connection: connection)
            if let chunk, !chunk.isEmpty {
                buffer.append(chunk)
                if let nl = buffer.firstIndex(of: UInt8(ascii: "\n")) {
                    let line = buffer[buffer.startIndex..<nl]
                    if line.isEmpty {
                        throw PeerFileError.invalidRequest("empty header")
                    }
                    return try JSONDecoder().decode(PeerFileRequest.self, from: Data(line))
                }
                if buffer.count > 64 * 1024 {
                    throw PeerFileError.invalidRequest("header too large")
                }
            } else {
                throw PeerFileError.invalidRequest("connection closed before request")
            }
        }
    }

    private func receive(connection: NWConnection) async throws -> Data? {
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

    private func send(_ connection: NWConnection, response: PeerFileResponse) async {
        do {
            var payload = try JSONEncoder().encode(response)
            payload.append(UInt8(ascii: "\n"))
            try await sendData(connection, payload)
        } catch {
            print("[PeerFileServer] failed to send response: \(error)")
        }
    }

    private func streamBody(
        _ connection: NWConnection,
        file fileURL: URL,
        offset: Int64,
        length: Int64
    ) async throws {
        guard length > 0 else { return }
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        try handle.seek(toOffset: UInt64(offset))

        var remaining = length
        while remaining > 0 {
            let want = Int(min(Int64(chunkSize), remaining))
            let data = try handle.read(upToCount: want) ?? Data()
            if data.isEmpty {
                throw PeerFileError.ioError("unexpected EOF reading \(fileURL.lastPathComponent)")
            }
            try await sendData(connection, data)
            remaining -= Int64(data.count)
        }
    }

    private func checksum(file fileURL: URL, offset: Int64, length: Int64) throws -> String {
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        try handle.seek(toOffset: UInt64(offset))

        var hasher = SHA256()
        var remaining = length
        while remaining > 0 {
            let want = Int(min(Int64(chunkSize), remaining))
            let data = try handle.read(upToCount: want) ?? Data()
            guard !data.isEmpty else {
                throw PeerFileError.ioError(
                    "unexpected EOF checksumming \(fileURL.lastPathComponent)"
                )
            }
            hasher.update(data: data)
            remaining -= Int64(data.count)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private func validateSparseRange(
        fileURL: URL,
        request: PeerFileRequest,
        offset: Int64,
        length: Int64
    ) throws {
        let sidecar = fileURL.appendingPathExtension("colony-ranges.json")
        guard FileManager.default.fileExists(atPath: sidecar.path) else {
            return
        }
        let manifest = try JSONDecoder().decode(
            SparseRangeManifest.self,
            from: Data(contentsOf: sidecar)
        )
        guard manifest.repository == request.repo,
              manifest.revision == request.revision,
              manifest.sourceFile == request.name else {
            throw PeerFileError.unverifiedSparseRange(request.name)
        }
        let requestedStart = UInt64(offset)
        let requestedEnd = requestedStart + UInt64(length)
        var coveredUntil = requestedStart
        for interval in manifest.intervals.sorted(by: { $0.offset < $1.offset }) {
            if interval.endOffset <= coveredUntil {
                continue
            }
            guard interval.offset <= coveredUntil else {
                break
            }
            coveredUntil = interval.endOffset
            if coveredUntil >= requestedEnd {
                return
            }
        }
        throw PeerFileError.unverifiedSparseRange(request.name)
    }

    private func sendData(_ connection: NWConnection, _ data: Data) async throws {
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
}
