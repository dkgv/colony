import Foundation
import Network

// Listens on the device's controlPort and dispatches ControlCommands to a handler.

final class WorkerControlServer: @unchecked Sendable {
    typealias CommandHandler = @Sendable (ControlCommand, WorkerControlConnection) async -> Void

    private let port: UInt16
    private let handler: CommandHandler
    private let queue = DispatchQueue(label: "colony.control.server", qos: .userInitiated)
    private var listener: NWListener?

    init(port: UInt16, handler: @escaping CommandHandler) {
        self.port = port
        self.handler = handler
    }

    func start() throws {
        guard let nwPort = NWEndpoint.Port(rawValue: port) else {
            throw ControlError.invalidPort(port)
        }
        let l = try NWListener(using: .lowLatencyTCP, on: nwPort)
        l.newConnectionHandler = { [weak self] conn in
            guard let self else { return }
            let wcc = WorkerControlConnection(connection: conn, queue: self.queue)
            conn.start(queue: self.queue)
            Task { await self.serve(wcc) }
        }
        l.stateUpdateHandler = { state in
            if case .failed(let err) = state {
                print("[WorkerControlServer] listener failed: \(err)")
            }
        }
        l.start(queue: queue)
        listener = l
        print("[WorkerControlServer] listening on port \(port)")
    }

    func stop() {
        listener?.cancel()
        listener = nil
    }

    private func serve(_ conn: WorkerControlConnection) async {
        do {
            for await command in conn.commands() {
                await handler(command, conn)
            }
        } catch {
            print("[WorkerControlServer] connection error: \(error)")
        }
    }
}

// MARK: - Per-connection

final class WorkerControlConnection: @unchecked Sendable {
    private let connection: NWConnection
    private let queue: DispatchQueue
    private var buffer = Data()

    init(connection: NWConnection, queue: DispatchQueue) {
        self.connection = connection
        self.queue = queue
    }

    func commands() -> AsyncStream<ControlCommand> {
        AsyncStream { continuation in
            self.readLoop(continuation: continuation)
        }
    }

    func send(_ data: Data) {
        connection.send(content: data, completion: .contentProcessed { _ in })
    }

    func close() {
        connection.cancel()
    }

    // Reads bytes and splits on newlines, then decodes each line as a ControlCommand.
    private func readLoop(continuation: AsyncStream<ControlCommand>.Continuation) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, isComplete, error in
            guard let self else { return }
            if let data, !data.isEmpty {
                self.buffer.append(data)
                self.flushLines(to: continuation)
            }
            if isComplete || error != nil {
                continuation.finish()
                return
            }
            self.readLoop(continuation: continuation)
        }
    }

    private func flushLines(to continuation: AsyncStream<ControlCommand>.Continuation) {
        while let newline = buffer.firstIndex(of: UInt8(ascii: "\n")) {
            let lineData = buffer[buffer.startIndex..<newline]
            buffer = buffer[(newline + 1)...]

            guard !lineData.isEmpty else { continue }
            if let cmd = try? decode(lineData) {
                continuation.yield(cmd)
            } else {
                print("[WorkerControlServer] undecodable line: \(String(data: lineData, encoding: .utf8) ?? "<binary>")")
            }
        }
    }

    private func decode(_ data: Data) throws -> ControlCommand {
        try JSONDecoder().decode(ControlCommand.self, from: data)
    }
}

enum ControlError: Error {
    case invalidPort(UInt16)
    case unknownMessageType(String)
    case connectionFailed
    case remoteError(String)
}

extension ControlError: LocalizedError {
    var errorDescription: String? {
        switch self {
        case .invalidPort(let port):
            "Invalid control port \(port)"
        case .unknownMessageType(let type):
            "Unknown control message type \(type)"
        case .connectionFailed:
            "Control connection failed"
        case .remoteError(let message):
            message
        }
    }
}
