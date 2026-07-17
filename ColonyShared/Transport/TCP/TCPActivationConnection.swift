import Foundation
import Network
import Atomics

final class TCPActivationConnection: @unchecked Sendable, ActivationTransportStream {
    private let connection: NWConnection
    private let codec: LengthPrefixedActivationCodec
    private let queue: DispatchQueue
    private let recorder: (any BenchmarkRecording)?
    private let deviceID: DeviceID

    init(
        connection: NWConnection,
        codec: LengthPrefixedActivationCodec = LengthPrefixedActivationCodec(),
        queue: DispatchQueue = DispatchQueue(label: "colony.tcp.activation.connection"),
        recorder: (any BenchmarkRecording)? = nil,
        deviceID: DeviceID = DeviceID("local")
    ) {
        self.connection = connection
        self.codec = codec
        self.queue = queue
        self.recorder = recorder
        self.deviceID = deviceID
    }

    func start() async throws {
        connection.start(queue: queue)
        try await waitUntilReady()
    }

    func send(_ frame: ActivationFrame) async throws {
        let data = try await BenchmarkSpan(
            recorder: recorder,
            sessionID: frame.sessionID,
            deviceID: deviceID,
            startedKind: .serializationStarted,
            finishedKind: .serializationFinished,
            payloadBytes: frame.tensor.payload.count,
            metadata: transportMetadata(for: frame)
        ).measure {
            try codec.encode(frame)
        }

        try await BenchmarkSpan(
            recorder: recorder,
            sessionID: frame.sessionID,
            deviceID: deviceID,
            startedKind: .transportSendStarted,
            finishedKind: .transportSendFinished,
            payloadBytes: data.count,
            metadata: transportMetadata(for: frame, frameBytes: data.count)
        ).measure {
            try await sendData(data)
        }
    }

    func receive() async throws -> ActivationFrame {
        let body = try await BenchmarkSpan(
            recorder: recorder,
            sessionID: SessionID("unknown"),
            deviceID: deviceID,
            startedKind: .transportReceiveStarted,
            finishedKind: .transportReceiveFinished
        ).measure {
            let lengthData = try await receiveExactly(byteCount: 8)
            let bodyLength = lengthData.withUnsafeBytes { buffer in
                buffer.load(as: UInt64.self).bigEndian
            }
            guard bodyLength <= UInt64(Int.max) else {
                throw ActivationTransportError.frameTooLarge(Int.max)
            }

            return try await receiveExactly(byteCount: Int(bodyLength))
        }

        await BenchmarkSpan(
            recorder: recorder,
            sessionID: SessionID("unknown"),
            deviceID: deviceID,
            startedKind: .deserializationStarted,
            finishedKind: .deserializationFinished,
            payloadBytes: body.count
        ).start()
        let frame: ActivationFrame
        do {
            frame = try codec.decode(body)
        } catch {
            await BenchmarkSpan(
                recorder: recorder,
                sessionID: SessionID("unknown"),
                deviceID: deviceID,
                startedKind: .deserializationStarted,
                finishedKind: .deserializationFinished,
                payloadBytes: body.count
            ).finish()
            throw error
        }
        await recordDeserializedFrame(frame, frameBytes: body.count)
        return frame
    }

    func close() async {
        connection.cancel()
    }

    private func waitUntilReady() async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            // Use an atomic flag to ensure we only resume the continuation once without
            // capturing a mutable var in a concurrently-executing closure.
            let didResume = ManagedAtomic(false)

            @Sendable func resumeOnce(_ result: Result<Void, Error>) {
                if didResume.compareExchange(expected: false, desired: true, ordering: .acquiringAndReleasing).exchanged {
                    // Clear the handler to avoid further callbacks after resuming
                    connection.stateUpdateHandler = nil
                    switch result {
                    case .success:
                        continuation.resume()
                    case .failure(let error):
                        continuation.resume(throwing: error)
                    }
                }
            }

            connection.stateUpdateHandler = { state in
                switch state {
                case .ready:
                    resumeOnce(.success(()))
                case .failed(let error):
                    resumeOnce(.failure(error))
                case .cancelled:
                    resumeOnce(.failure(ActivationTransportError.connectionClosed))
                default:
                    break
                }
            }
        }
    }

    private func sendData(_ data: Data) async throws {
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

    private func receiveExactly(byteCount: Int) async throws -> Data {
        try await withCheckedThrowingContinuation { continuation in
            connection.receive(minimumIncompleteLength: byteCount, maximumLength: byteCount) { data, _, isComplete, error in
                if let error {
                    continuation.resume(throwing: error)
                    return
                }

                guard let data, data.count == byteCount else {
                    continuation.resume(throwing: isComplete ? ActivationTransportError.connectionClosed : ActivationTransportError.connectionClosed)
                    return
                }

                continuation.resume(returning: data)
            }
        }
    }

    private func recordDeserializedFrame(_ frame: ActivationFrame, frameBytes: Int) async {
        guard let recorder else { return }
        await recorder.record(BenchmarkEvent(
            sessionID: frame.sessionID,
            kind: .deserializationFinished,
            timestampNanoseconds: BenchmarkClock.nowNanoseconds(),
            deviceID: deviceID,
            payloadBytes: frameBytes,
            layerRange: nil,
            metadata: transportMetadata(for: frame, frameBytes: frameBytes)
        ))
    }

    private func transportMetadata(for frame: ActivationFrame, frameBytes: Int? = nil) -> [String: String] {
        var metadata = [
            "kind": frame.kind.rawValue.description,
            "sequenceID": frame.sequenceID.description,
            "sourceRank": frame.sourceRank.description,
            "targetRank": frame.targetRank.description,
            "layerBoundary": frame.layerBoundary.description,
            "dtype": frame.tensor.dtype.rawValue.description,
            "shape": frame.tensor.shape.map(String.init).joined(separator: "x")
        ]
        if let frameBytes {
            metadata["frameBytes"] = frameBytes.description
        }
        return metadata
    }
}
