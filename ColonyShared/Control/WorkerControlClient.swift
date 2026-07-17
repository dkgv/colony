import Foundation
import Network

// Coordinator-side client that connects to a discovered worker's controlPort
// and sends ControlCommands, receiving ControlReplies.

final class WorkerControlClient: @unchecked Sendable {
    private let host: String
    private let port: UInt16
    private let queue = DispatchQueue(label: "colony.control.client", qos: .userInitiated)

    private var connection: NWConnection?
    private var buffer = Data()
    private var replyBuffer: [ControlReply] = []
    private var replyContinuations: [CheckedContinuation<ControlReply, Error>] = []
    private var connectDidResume = false

    nonisolated init(host: String, port: UInt16) {
        self.host = host
        self.port = port
    }

    func connect() async throws {
        guard let nwPort = NWEndpoint.Port(rawValue: port) else {
            throw ControlError.invalidPort(port)
        }
        let conn = NWConnection(host: NWEndpoint.Host(host), port: nwPort, using: .tcp(to: host))
        connection = conn

        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            let resumeOnce: (Result<Void, Error>) -> Void = { [weak self] result in
                guard let self else { return }
                self.queue.async { [weak self] in
                    guard let self else { return }
                    if self.connectDidResume { return }
                    self.connectDidResume = true
                    switch result {
                    case .success:
                        cont.resume()
                    case .failure(let error):
                        cont.resume(throwing: error)
                    }
                }
            }
            conn.stateUpdateHandler = { [weak self] state in
                switch state {
                case .ready:
                    resumeOnce(.success(()))
                    Task { @MainActor [weak self] in
                        self?.beginReading()
                    }
                case .failed(let err):
                    resumeOnce(.failure(err))
                case .cancelled:
                    resumeOnce(.failure(ControlError.connectionFailed))
                default:
                    break
                }
            }
            conn.start(queue: queue)
        }
    }

    func disconnect() {
        connection?.cancel()
        connection = nil
    }

    // Fire-and-forget: send a command and wait for the matching reply.
    func send(_ command: ControlCommand) async throws -> ControlReply {
        try await sendCommand(command)
        return try await nextReply()
    }

    // Asks the remote device which files it has cached for (repo, revision).
    // Used by the peer cache to decide whether to fetch from this peer instead
    // of falling back to HuggingFace.
    func listCachedFiles(repo: String, revision: String) async throws -> ModelManifest {
        let reply = try await send(.listCachedFiles(.init(repo: repo, revision: revision)))
        switch reply {
        case .cachedFiles(let manifest):
            return manifest
        case .error(let message):
            throw ControlError.remoteError(message)
        default:
            throw ControlError.unknownMessageType(String(describing: reply))
        }
    }

    func loadShard(
        _ payload: ControlCommand.LoadShardPayload,
        onProgress: @escaping @Sendable (ModelLoadProgress) -> Void
    ) async throws -> ControlReply {
        try await sendCommand(.loadShard(payload))

        while true {
            let reply = try await nextReply()
            switch reply {
            case .progress(let value):
                onProgress(value)
            case .shardLoaded:
                return reply
            case .error(let message):
                throw ControlError.remoteError(message)
            case .pong, .cachedFiles:
                continue
            }
        }
    }

    private func sendCommand(_ command: ControlCommand) async throws {
        guard let conn = connection else { throw ControlError.connectionFailed }
        let data = try command.toLine()
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            conn.send(content: data, completion: .contentProcessed { err in
                if let err { cont.resume(throwing: err) } else { cont.resume() }
            })
        }
    }

    private func nextReply() async throws -> ControlReply {
        try await withCheckedThrowingContinuation { cont in
            queue.async { [self] in
                if !self.replyBuffer.isEmpty {
                    cont.resume(returning: self.replyBuffer.removeFirst())
                } else {
                    self.replyContinuations.append(cont)
                }
            }
        }
    }

    // MARK: - Reading loop

    private func beginReading() {
        connection?.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, isComplete, error in
            guard let self else { return }
            if let data, !data.isEmpty {
                self.buffer.append(data)
                self.flushLines()
            }
            if !isComplete && error == nil {
                self.beginReading()
            }
        }
    }

    private func flushLines() {
        while let nl = buffer.firstIndex(of: UInt8(ascii: "\n")) {
            let line = buffer[buffer.startIndex..<nl]
            buffer = buffer[(nl + 1)...]
            guard !line.isEmpty else { continue }
            if let reply = try? ControlReply.from(line: Data(line)) {
                if let cont = replyContinuations.first {
                    replyContinuations.removeFirst()
                    cont.resume(returning: reply)
                } else {
                    replyBuffer.append(reply)
                }
            }
        }
    }
}
