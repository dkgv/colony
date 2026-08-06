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

    @Test func streamingPlanHonorsStorageMemoryAndCheckpointIdentity() throws {
        let layer = LayerStorageProfile(
            residentBytes: 100,
            expertBytes: 900,
            minimumCacheBytes: 100,
            stateBytes: 50,
            computeUnits: 1
        )
        let streaming = StreamingModelPlanningProfile(
            identity: CheckpointIdentity(repository: "owner/model", revision: "pinned"),
            protocolVersion: 1,
            contextLength: 4096,
            prefillChunkSize: 32,
            rankZeroResidentBytes: 100,
            tailResidentBytes: 100,
            activationBytesPerToken: 256,
            safetyReserveBytes: 100,
            layers: Array(repeating: layer, count: 4),
            requiredFirstStageEndLayer: 0,
            expertCount: 8,
            expertsPerToken: 2
        )

        let planner = StaticPipelinePlanner(maxPipelineStages: 2)
        let plan = try planner.makePlan(
            model: ModelProfile(
                id: "owner/model",
                layerCount: 4,
                estimatedWeightBytes: 4_200,
                hiddenSize: 128,
                streaming: streaming
            ),
            devices: [
                streamingDevice("mac", computeScore: 2, storage: 2_500),
                streamingDevice("ipad", computeScore: 1, storage: 2_500),
            ]
        )

        #expect(plan.mode == .pipeline)
        #expect(plan.shards.count == 2)
        #expect(plan.shards[0].layers.endExclusive == plan.shards[1].layers.start)
        #expect(plan.shards.allSatisfy { ($0.stagedWeightBytes ?? .max) <= 2_500 })
        #expect(plan.checkpointRevision == "pinned")
        #expect(plan.streamingProtocolVersion == 1)
    }

    @Test func streamingPlanRejectsDevicesWithoutRangeCapabilities() {
        let layer = LayerStorageProfile(
            residentBytes: 100,
            expertBytes: 100,
            minimumCacheBytes: 100,
            stateBytes: 50,
            computeUnits: 1
        )
        let streaming = StreamingModelPlanningProfile(
            identity: CheckpointIdentity(repository: "owner/model", revision: "pinned"),
            protocolVersion: 1,
            contextLength: 4096,
            prefillChunkSize: 32,
            rankZeroResidentBytes: 0,
            tailResidentBytes: 0,
            activationBytesPerToken: 256,
            safetyReserveBytes: 100,
            layers: [layer],
            requiredFirstStageEndLayer: 0,
            expertCount: 8,
            expertsPerToken: 2
        )

        #expect(throws: PlannerError.noExpertStreamingDevices) {
            _ = try StaticPipelinePlanner().makePlan(
                model: ModelProfile(
                    id: "owner/model",
                    layerCount: 1,
                    estimatedWeightBytes: 200,
                    hiddenSize: 128,
                    streaming: streaming
                ),
                devices: [device("legacy", computeScore: 1)]
            )
        }
    }

    /// A prefill chunk assembles most of a layer's experts into one gather
    /// operand. Budgeting only the per-token top-k lets a device accept a shard
    /// whose first prefill is what kills it, which is exactly how an iPad was
    /// handed twenty-one layers it could not run.
    @Test func streamingPlanRejectsDevicesThatFitTopKButNotAPrefillChunk() {
        let layer = LayerStorageProfile(
            residentBytes: 100,
            expertBytes: 8_000,
            // Two of eight experts per token: a thirty-second of the stack.
            minimumCacheBytes: 2_000,
            stateBytes: 50,
            computeUnits: 1
        )
        let streaming = StreamingModelPlanningProfile(
            identity: CheckpointIdentity(repository: "owner/model", revision: "pinned"),
            protocolVersion: 1,
            contextLength: 4096,
            // Sixteen tokens at two experts each routes to every expert, so the
            // gather needs the whole 8_000, not the 2_000 top-k figure.
            prefillChunkSize: 16,
            rankZeroResidentBytes: 0,
            tailResidentBytes: 0,
            activationBytesPerToken: 256,
            safetyReserveBytes: 100,
            layers: [layer],
            requiredFirstStageEndLayer: 0,
            expertCount: 8,
            expertsPerToken: 2
        )
        let model = ModelProfile(
            id: "owner/model",
            layerCount: 1,
            estimatedWeightBytes: 8_100,
            hiddenSize: 128,
            streaming: streaming
        )

        // Room for resident + state + top-k + reserve (2_250), but not for the
        // full-layer gather the chunk forces (8_150).
        var tooSmall = streamingDevice("ipad", computeScore: 1, storage: 100_000)
        tooSmall.usableMemoryBytes = 4_000
        #expect(throws: PlannerError.insufficientStreamingResources) {
            _ = try StaticPipelinePlanner(maxPipelineStages: 1)
                .makePlan(model: model, devices: [tooSmall])
        }

        var largeEnough = tooSmall
        largeEnough.usableMemoryBytes = 12_000
        let plan = try? StaticPipelinePlanner(maxPipelineStages: 1)
            .makePlan(model: model, devices: [largeEnough])
        #expect(plan?.shards.count == 1)
        // What is left after the peak gather, not after the top-k slice.
        #expect(plan?.shards[0].expertCacheBudgetBytes == 12_000 - 100 - 50 - 8_000 - 100)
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

    private func streamingDevice(
        _ id: String,
        computeScore: Double,
        storage: UInt64
    ) -> DeviceProfile {
        var profile = device(id, computeScore: computeScore)
        profile.availableStorageBytes = storage
        profile.localReadBytesPerSecond = 1_000
        profile.expertStreamingProtocolVersion = 1
        profile.supportsSparseFiles = true
        return profile
    }
}
