import Foundation

protocol ExecutionPlanning: Sendable {
    func makePlan(
        model: ModelProfile,
        devices: [DeviceProfile],
        links: [NetworkLinkProfile]
    ) throws -> ExecutionPlan
}

enum PlannerError: Error, Equatable {
    case noEligibleDevices
    case invalidModelLayerCount
}

struct StaticPipelinePlanner: ExecutionPlanning {
    var maxPipelineStages: Int

    init(maxPipelineStages: Int = 2) {
        self.maxPipelineStages = max(1, maxPipelineStages)
    }

    func makePlan(
        model: ModelProfile,
        devices: [DeviceProfile],
        links: [NetworkLinkProfile] = []
    ) throws -> ExecutionPlan {
        guard model.layerCount > 0 else {
            throw PlannerError.invalidModelLayerCount
        }

        let eligibleDevices = devices
            .filter(\.isEligibleForInference)
            .sorted { lhs, rhs in
                if lhs.computeScore == rhs.computeScore {
                    return lhs.usableMemoryBytes > rhs.usableMemoryBytes
                }
                return lhs.computeScore > rhs.computeScore
            }

        guard let firstDevice = eligibleDevices.first else {
            throw PlannerError.noEligibleDevices
        }

        let selectedDevices = Array(eligibleDevices.prefix(min(maxPipelineStages, eligibleDevices.count)))
        if selectedDevices.count == 1 {
            return ExecutionPlan(
                modelID: model.id,
                mode: .singleDevice,
                shards: [
                    ShardPlan(
                        rank: 0,
                        deviceID: firstDevice.id,
                        layers: LayerRange(start: 0, endExclusive: model.layerCount)
                    )
                ],
                prefillShardRanks: [0],
                decodeShardRanks: [0]
            )
        }

        let totalScore = selectedDevices.reduce(0) { partial, device in
            partial + max(0.1, device.computeScore)
        }

        var nextLayer = 0
        var shards: [ShardPlan] = []
        shards.reserveCapacity(selectedDevices.count)

        for (index, device) in selectedDevices.enumerated() {
            let remainingDevices = selectedDevices.count - index
            let remainingLayers = model.layerCount - nextLayer
            let layerCount: Int

            if index == selectedDevices.count - 1 {
                layerCount = remainingLayers
            } else {
                let proportional = Int((Double(model.layerCount) * max(0.1, device.computeScore) / totalScore).rounded())
                layerCount = min(
                    max(1, proportional),
                    max(1, remainingLayers - (remainingDevices - 1))
                )
            }

            let end = nextLayer + layerCount
            shards.append(
                ShardPlan(
                    rank: index,
                    deviceID: device.id,
                    layers: LayerRange(start: nextLayer, endExclusive: end)
                )
            )
            nextLayer = end
        }

        let ranks = shards.map(\.rank)
        return ExecutionPlan(
            modelID: model.id,
            mode: .pipeline,
            shards: shards,
            prefillShardRanks: ranks,
            decodeShardRanks: ranks
        )
    }
}
