import Foundation

struct BenchmarkEvent: Codable, Equatable, Sendable {
    var sessionID: SessionID
    var kind: BenchmarkEventKind
    var timestampNanoseconds: UInt64
    var deviceID: DeviceID
    var payloadBytes: Int?
    var layerRange: LayerRange?
    var metadata: [String: String]
}

enum BenchmarkEventKind: String, Codable, CaseIterable, Identifiable, Sendable {
    case planningStarted
    case planningFinished
    case transportSendStarted
    case transportSendFinished
    case transportReceiveStarted
    case transportReceiveFinished
    case serializationStarted
    case serializationFinished
    case deserializationStarted
    case deserializationFinished
    case mlxComputeStarted
    case mlxComputeFinished

    var id: String { rawValue }
}

protocol BenchmarkRecording: Sendable {
    func record(_ event: BenchmarkEvent) async
}

struct BenchmarkSpan: Sendable {
    var recorder: (any BenchmarkRecording)?
    var sessionID: SessionID
    var deviceID: DeviceID
    var startedKind: BenchmarkEventKind
    var finishedKind: BenchmarkEventKind
    var payloadBytes: Int?
    var layerRange: LayerRange?
    var metadata: [String: String]

    init(
        recorder: (any BenchmarkRecording)?,
        sessionID: SessionID,
        deviceID: DeviceID,
        startedKind: BenchmarkEventKind,
        finishedKind: BenchmarkEventKind,
        payloadBytes: Int? = nil,
        layerRange: LayerRange? = nil,
        metadata: [String: String] = [:]
    ) {
        self.recorder = recorder
        self.sessionID = sessionID
        self.deviceID = deviceID
        self.startedKind = startedKind
        self.finishedKind = finishedKind
        self.payloadBytes = payloadBytes
        self.layerRange = layerRange
        self.metadata = metadata
    }

    func start() async {
        await record(startedKind)
    }

    func finish() async {
        await record(finishedKind)
    }

    func measure<T>(_ operation: () async throws -> T) async throws -> T {
        await start()
        do {
            let value = try await operation()
            await finish()
            return value
        } catch {
            await finish()
            throw error
        }
    }

    private func record(_ kind: BenchmarkEventKind) async {
        guard let recorder else { return }
        await recorder.record(BenchmarkEvent(
            sessionID: sessionID,
            kind: kind,
            timestampNanoseconds: BenchmarkClock.nowNanoseconds(),
            deviceID: deviceID,
            payloadBytes: payloadBytes,
            layerRange: layerRange,
            metadata: metadata
        ))
    }
}

actor InMemoryBenchmarkRecorder: BenchmarkRecording {
    private var events: [BenchmarkEvent] = []

    func record(_ event: BenchmarkEvent) {
        events.append(event)
    }

    func snapshot() -> [BenchmarkEvent] {
        events
    }

    func reset() {
        events.removeAll()
    }
}

enum BenchmarkClock {
    static func nowNanoseconds() -> UInt64 {
        var time = timespec()
        clock_gettime(CLOCK_MONOTONIC_RAW, &time)
        return UInt64(time.tv_sec) * 1_000_000_000 + UInt64(time.tv_nsec)
    }
}
