//
//  ColonyTests.swift
//  ColonyTests
//
//  Created by Gustav Valentin Yde on 08/05/2026.
//

import Testing
@testable import ColonyMac

struct ColonyTests {
    @Test func benchmarkSpanRecordsStartAndFinish() async throws {
        let recorder = InMemoryBenchmarkRecorder()
        let span = BenchmarkSpan(
            recorder: recorder,
            sessionID: SessionID("span-test"),
            deviceID: DeviceID("test-device"),
            startedKind: .mlxComputeStarted,
            finishedKind: .mlxComputeFinished,
            payloadBytes: 128,
            layerRange: LayerRange(start: 2, endExclusive: 4),
            metadata: ["phase": "decode"]
        )

        try await span.measure {}

        let events = await recorder.snapshot()
        #expect(events.count == 2)
        #expect(events[0].kind == .mlxComputeStarted)
        #expect(events[1].kind == .mlxComputeFinished)
        #expect(events[0].sessionID == SessionID("span-test"))
        #expect(events[0].payloadBytes == 128)
        #expect(events[0].layerRange == LayerRange(start: 2, endExclusive: 4))
        #expect(events[0].metadata["phase"] == "decode")
    }

    @Test func generationThroughputComputesTokensPerSecond() {
        let throughput = GenerationThroughput(
            tokenCount: 25,
            elapsedSeconds: 6,
            participantCount: 3,
            isActive: false
        )

        #expect(throughput.tokensPerSecond == 4)
        #expect(throughput.participantCount == 3)
    }

    @Test func generationThroughputIgnoresFirstTokenInterval() {
        let throughput = GenerationThroughput(
            tokenCount: 1,
            elapsedSeconds: 0.25,
            participantCount: 1,
            isActive: true
        )

        #expect(throughput.tokensPerSecond == 0)
    }

    @Test func generationThroughputHandlesZeroElapsedTime() {
        let throughput = GenerationThroughput(
            tokenCount: 24,
            elapsedSeconds: 0,
            participantCount: 1,
            isActive: true
        )

        #expect(throughput.tokensPerSecond == 0)
    }

    @Test func batterySystemImageReflectsBatteryLevel() {
        #expect(BatterySystemImage.name(for: nil) == "battery.0")
        #expect(BatterySystemImage.name(for: 0) == "battery.0")
        #expect(BatterySystemImage.name(for: 0.2) == "battery.25")
        #expect(BatterySystemImage.name(for: 0.5) == "battery.50")
        #expect(BatterySystemImage.name(for: 0.8) == "battery.75")
        #expect(BatterySystemImage.name(for: 0.95) == "battery.100")
    }
}
