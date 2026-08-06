import Foundation

protocol ExecutionPlanning: Sendable {
    func makePlan(
        model: ModelProfile,
        devices: [DeviceProfile],
        links: [NetworkLinkProfile]
    ) throws -> ExecutionPlan
}

nonisolated enum PlannerError: Error, LocalizedError, Equatable {
    case noEligibleDevices
    case invalidModelLayerCount
    case streamingProfileLayerCountMismatch
    case noExpertStreamingDevices
    case insufficientStreamingResources

    var errorDescription: String? {
        switch self {
        case .noEligibleDevices:
            "No selected device is eligible for MLX inference."
        case .invalidModelLayerCount:
            "The model does not declare a valid transformer layer count."
        case .streamingProfileLayerCountMismatch:
            "The checkpoint profile does not match the model layer count."
        case .noExpertStreamingDevices:
            "Selected devices do not advertise sparse expert-streaming support and local storage throughput."
        case .insufficientStreamingResources:
            "No contiguous layer placement fits the selected devices' available memory and storage."
        }
    }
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
        if let streaming = model.streaming {
            return try makeStreamingPlan(
                model: model,
                streaming: streaming,
                devices: devices,
                links: links
            )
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

    private func makeStreamingPlan(
        model: ModelProfile,
        streaming: StreamingModelPlanningProfile,
        devices: [DeviceProfile],
        links: [NetworkLinkProfile]
    ) throws -> ExecutionPlan {
        guard streaming.layers.count == model.layerCount else {
            throw PlannerError.streamingProfileLayerCountMismatch
        }

        let eligible = devices
            .filter {
                $0.isEligibleForInference
                    && $0.supportsSparseFiles == true
                    && ($0.expertStreamingProtocolVersion ?? 0) >= streaming.protocolVersion
                    && $0.availableStorageBytes != nil
                    && $0.localReadBytesPerSecond != nil
            }

        guard !eligible.isEmpty else {
            throw PlannerError.noExpertStreamingDevices
        }

        let selected = Array(eligible.prefix(min(maxPipelineStages, eligible.count)))
        var best: StreamingCandidate?
        for stageCount in stride(from: selected.count, through: 1, by: -1) {
            let stageDevices = Array(selected.prefix(stageCount))
            var bestForStageCount: StreamingCandidate?
            enumerateBoundaries(
                layerCount: model.layerCount,
                stageCount: stageCount,
                minimumFirstEnd: streaming.requiredFirstStageEndLayer
            ) { ranges in
                guard let candidate = streamingCandidate(
                    model: model,
                    profile: streaming,
                    devices: stageDevices,
                    links: links,
                    ranges: ranges
                ) else {
                    return
                }
                if bestForStageCount == nil || candidate.score < bestForStageCount!.score {
                    bestForStageCount = candidate
                }
            }
            if let bestForStageCount {
                best = bestForStageCount
                break
            }
        }

        guard let best else {
            throw PlannerError.insufficientStreamingResources
        }
        let ranks = best.shards.map(\.rank)
        return ExecutionPlan(
            modelID: model.id,
            mode: best.shards.count == 1 ? .singleDevice : .pipeline,
            shards: best.shards,
            prefillShardRanks: ranks,
            decodeShardRanks: ranks,
            checkpointRevision: streaming.identity.revision,
            streamingProtocolVersion: streaming.protocolVersion
        )
    }

    private struct StreamingCandidate {
        var shards: [ShardPlan]
        var score: Double
    }

    private func streamingCandidate(
        model: ModelProfile,
        profile: StreamingModelPlanningProfile,
        devices: [DeviceProfile],
        links: [NetworkLinkProfile],
        ranges: [LayerRange]
    ) -> StreamingCandidate? {
        var shards: [ShardPlan] = []
        var bottleneck = 0.0

        for (rank, pair) in zip(devices.indices, zip(devices, ranges)) {
            let (device, range) = pair
            let layerProfiles = profile.layers[range.start..<range.endExclusive]
            let layerResident = layerProfiles.reduce(UInt64(0)) { $0 + $1.residentBytes }
            let expertBytes = layerProfiles.reduce(UInt64(0)) { $0 + $1.expertBytes }
            let stateBytes = layerProfiles.reduce(UInt64(0)) { $0 + $1.stateBytes }
            let minimumCache = layerProfiles.reduce(UInt64(0)) { $0 + $1.minimumCacheBytes }
            let fixedResident = (rank == 0 ? profile.rankZeroResidentBytes : 0)
                + (rank == devices.count - 1 ? profile.tailResidentBytes : 0)
            let residentBytes = layerResident + fixedResident
            let stagedBytes = residentBytes + expertBytes
            // A prefill chunk assembles most of a layer's experts into one
            // gather operand, and that operand has to fit alongside everything
            // the device is already holding. Requiring only the per-token top-k
            // (`minimumCache`) understates the peak by the chunk size and lets
            // a device accept a shard it cannot prefill.
            let peakGather = max(minimumCache, profile.peakGatherBytes(layers: range.asRange))
            let requiredMemory = residentBytes
                + stateBytes
                + peakGather
                + profile.safetyReserveBytes

            guard requiredMemory <= device.usableMemoryBytes,
                  stagedBytes <= (device.availableStorageBytes ?? 0),
                  let readRate = device.localReadBytesPerSecond,
                  readRate > 0 else {
                return nil
            }

            // The cache holds slices between passes; the gather operand is
            // built on top of it, so the budget is what is left after both the
            // resident weights and that peak.
            let cacheBudget = device.usableMemoryBytes
                - residentBytes
                - stateBytes
                - peakGather
                - profile.safetyReserveBytes
            let computeUnits = layerProfiles.reduce(0.0) { $0 + $1.computeUnits }
            let computeSeconds = computeUnits / max(0.1, device.computeScore)
            let ioSeconds = Double(expertBytes) / Double(readRate)
            let networkSeconds = predictedNetworkSeconds(
                rank: rank,
                devices: devices,
                links: links,
                activationBytes: profile.activationBytesPerToken
            )
            bottleneck = max(bottleneck, computeSeconds + ioSeconds + networkSeconds)

            shards.append(
                ShardPlan(
                    rank: rank,
                    deviceID: device.id,
                    layers: range,
                    stagedWeightBytes: stagedBytes,
                    residentMemoryBytes: residentBytes + stateBytes,
                    expertCacheBudgetBytes: cacheBudget
                )
            )
        }
        return StreamingCandidate(shards: shards, score: bottleneck)
    }

    private func predictedNetworkSeconds(
        rank: Int,
        devices: [DeviceProfile],
        links: [NetworkLinkProfile],
        activationBytes: UInt64
    ) -> Double {
        guard rank < devices.count - 1 else { return 0 }
        let source = devices[rank].id
        let target = devices[rank + 1].id
        guard let link = links.first(where: {
            $0.source == source && $0.target == target
        }), link.bandwidthMegabytesPerSecond > 0 else {
            return 0
        }
        return Double(activationBytes) / (link.bandwidthMegabytesPerSecond * 1_000_000)
            + link.latencyMilliseconds / 1_000
    }

    private func enumerateBoundaries(
        layerCount: Int,
        stageCount: Int,
        minimumFirstEnd: Int,
        visit: ([LayerRange]) -> Void
    ) {
        guard stageCount > 0, stageCount <= layerCount else { return }
        var ranges: [LayerRange] = []

        func recurse(start: Int, remainingStages: Int) {
            if remainingStages == 1 {
                guard start < layerCount else { return }
                ranges.append(LayerRange(start: start, endExclusive: layerCount))
                visit(ranges)
                ranges.removeLast()
                return
            }

            let lastEnd = layerCount - (remainingStages - 1)
            let firstEnd = max(start + 1, ranges.isEmpty ? minimumFirstEnd : start + 1)
            guard firstEnd <= lastEnd else { return }
            for end in firstEnd...lastEnd {
                ranges.append(LayerRange(start: start, endExclusive: end))
                recurse(start: end, remainingStages: remainingStages - 1)
                ranges.removeLast()
            }
        }

        recurse(start: 0, remainingStages: stageCount)
    }
}
