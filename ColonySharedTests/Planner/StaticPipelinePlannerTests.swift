import Foundation
import Testing
@testable import ColonyMac

struct StaticPipelinePlannerTests {
    @Test func makesSingleDevicePlanWhenOnlyOneDeviceIsEligible() throws {
        let planner = StaticPipelinePlanner()
        let plan = try planner.makePlan(
            model: ModelProfile(id: "test-model", layerCount: 32, estimatedWeightBytes: 1, hiddenSize: 128),
            devices: [
                device("mac-a", computeScore: 10, mlxAvailable: true),
                device("phone-a", computeScore: 5, mlxAvailable: false)
            ]
        )

        #expect(plan.mode == .singleDevice)
        #expect(plan.shards.count == 1)
        #expect(plan.shards[0].layers == LayerRange(start: 0, endExclusive: 32))
    }

    @Test func splitsLayersAcrossEligibleDevicesByComputeScore() throws {
        let planner = StaticPipelinePlanner(maxPipelineStages: 2)
        let plan = try planner.makePlan(
            model: ModelProfile(id: "test-model", layerCount: 30, estimatedWeightBytes: 1, hiddenSize: 128),
            devices: [
                device("mac-a", computeScore: 2),
                device("mac-b", computeScore: 1)
            ]
        )

        #expect(plan.mode == .pipeline)
        #expect(plan.shards.count == 2)
        #expect(plan.shards[0].layers == LayerRange(start: 0, endExclusive: 20))
        #expect(plan.shards[1].layers == LayerRange(start: 20, endExclusive: 30))
    }

    private func device(
        _ id: String,
        computeScore: Double,
        mlxAvailable: Bool = true
    ) -> DeviceProfile {
        DeviceProfile(
            id: DeviceID(id),
            displayName: id,
            platform: .macOS,
            role: .worker,
            host: "127.0.0.1",
            controlPort: 9000,
            dataPort: 9001,
            fileServerPort: 8789,
            mlxAvailable: mlxAvailable,
            usableMemoryBytes: 16 * 1024 * 1024 * 1024,
            computeScore: computeScore,
            thermalScore: 1,
            batteryScore: 1
        )
    }
}
