import Combine
import Foundation

@MainActor
final class LoopbackTransportBenchmark: ObservableObject {
    @Published private(set) var isRunning = false
    @Published private(set) var lastResult: LoopbackTransportBenchmarkResult?
    @Published private(set) var lastError: String?

    func run() {
        guard !isRunning else { return }
        isRunning = true
        lastError = nil

        Task {
            do {
                let result = try await Self.runOnce()
                await MainActor.run {
                    lastResult = result
                    isRunning = false
                }
            } catch {
                await MainActor.run {
                    lastError = error.localizedDescription
                    isRunning = false
                }
            }
        }
    }

    private static func runOnce() async throws -> LoopbackTransportBenchmarkResult {
        let listener = try TCPActivationListener(port: 0)
        let acceptedConnections = try await listener.start()
        let port = listener.port

        async let acceptedConnectionTask = acceptedConnections.first(where: { _ in true })
        let client = TCPActivationClient()
        let sender = try await client.connect(host: "127.0.0.1", port: port)
        guard let receiver = await acceptedConnectionTask else {
            throw ActivationTransportError.connectionClosed
        }

        let payload = Data(repeating: 7, count: 256 * 1024)
        let frame = ActivationFrame(
            kind: .activation,
            sessionID: SessionID("loopback"),
            sequenceID: 1,
            sourceRank: 0,
            targetRank: 1,
            layerBoundary: 12,
            tensor: TensorEnvelope(dtype: .float16, shape: [payload.count / 2], payload: payload)
        )

        let started = BenchmarkClock.nowNanoseconds()
        async let receivedFrameTask = receiver.receive()
        try await sender.send(frame)
        let receivedFrame = try await receivedFrameTask
        let finished = BenchmarkClock.nowNanoseconds()

        await sender.close()
        await receiver.close()
        listener.stop()

        guard receivedFrame == frame else {
            throw TensorProtocolError.truncatedFrame
        }

        let elapsed = Double(finished - started) / 1_000_000
        return LoopbackTransportBenchmarkResult(
            payloadBytes: payload.count,
            elapsedMilliseconds: elapsed
        )
    }
}

struct LoopbackTransportBenchmarkResult: Equatable {
    var payloadBytes: Int
    var elapsedMilliseconds: Double

    var megabytesPerSecond: Double {
        let seconds = elapsedMilliseconds / 1_000
        guard seconds > 0 else { return 0 }
        return (Double(payloadBytes) / 1_000_000) / seconds
    }
}
