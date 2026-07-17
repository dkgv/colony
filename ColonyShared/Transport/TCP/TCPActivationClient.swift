import Foundation
import Network

struct TCPActivationClient: Sendable {
    private let codec: LengthPrefixedActivationCodec
    private let recorder: (any BenchmarkRecording)?
    private let deviceID: DeviceID

    init(
        codec: LengthPrefixedActivationCodec = LengthPrefixedActivationCodec(),
        recorder: (any BenchmarkRecording)? = nil,
        deviceID: DeviceID = DeviceID("local")
    ) {
        self.codec = codec
        self.recorder = recorder
        self.deviceID = deviceID
    }

    func connect(host: String, port: UInt16) async throws -> TCPActivationConnection {
        guard let nwPort = NWEndpoint.Port(rawValue: port) else {
            throw ActivationTransportError.invalidEndpoint
        }

        let connection = NWConnection(
            host: NWEndpoint.Host(host),
            port: nwPort,
            using: .tcp(to: host)
        )
        let activationConnection = TCPActivationConnection(
            connection: connection,
            codec: codec,
            recorder: recorder,
            deviceID: deviceID
        )
        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask {
                try await activationConnection.start()
            }
            group.addTask {
                try await Task.sleep(nanoseconds: 5_000_000_000)
                throw ActivationTransportError.connectTimedOut(host: host, port: port)
            }

            do {
                try await group.next()
                group.cancelAll()
            } catch {
                await activationConnection.close()
                group.cancelAll()
                throw error
            }
        }
        return activationConnection
    }
}
