import Foundation
import Network

final class TCPActivationListener: @unchecked Sendable {
    private let listener: NWListener
    private let queue: DispatchQueue
    private let codec: LengthPrefixedActivationCodec
    private let recorder: (any BenchmarkRecording)?
    private let deviceID: DeviceID
    private var acceptedContinuation: AsyncStream<TCPActivationConnection>.Continuation?

    var port: UInt16 {
        listener.port?.rawValue ?? 0
    }

    init(
        port: UInt16,
        codec: LengthPrefixedActivationCodec = LengthPrefixedActivationCodec(),
        queue: DispatchQueue = DispatchQueue(label: "colony.tcp.activation.listener"),
        recorder: (any BenchmarkRecording)? = nil,
        deviceID: DeviceID = DeviceID("local")
    ) throws {
        guard let nwPort = NWEndpoint.Port(rawValue: port) else {
            throw ActivationTransportError.invalidEndpoint
        }

        self.listener = try NWListener(using: .lowLatencyTCP, on: nwPort)
        self.queue = queue
        self.codec = codec
        self.recorder = recorder
        self.deviceID = deviceID
    }

    func start() async throws -> AsyncStream<TCPActivationConnection> {
        let stream = AsyncStream<TCPActivationConnection> { continuation in
            acceptedContinuation = continuation
        }

        listener.newConnectionHandler = { [weak self, codec, queue, recorder, deviceID] connection in
            let activationConnection = TCPActivationConnection(
                connection: connection,
                codec: codec,
                queue: queue,
                recorder: recorder,
                deviceID: deviceID
            )
            connection.start(queue: queue)
            self?.acceptedContinuation?.yield(activationConnection)
        }

        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            let lock = NSLock()
            var resumed = false

            listener.stateUpdateHandler = { [weak self] state in
                lock.lock()
                defer { lock.unlock() }
                guard !resumed else { return }

                switch state {
                case .ready:
                    resumed = true
                    continuation.resume()
                case .failed(let error):
                    resumed = true
                    self?.acceptedContinuation?.finish()
                    continuation.resume(throwing: ActivationTransportError.listenerFailed(error.localizedDescription))
                case .cancelled:
                    resumed = true
                    self?.acceptedContinuation?.finish()
                    continuation.resume(throwing: ActivationTransportError.connectionClosed)
                default:
                    break
                }
            }

            listener.start(queue: queue)
        }

        return stream
    }

    func stop() {
        listener.cancel()
        acceptedContinuation?.finish()
        acceptedContinuation = nil
    }
}
