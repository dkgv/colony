import Foundation

nonisolated struct CheckpointIdentity: Codable, Hashable, Sendable {
    var repository: String
    var revision: String
}

nonisolated enum ExpertComponent: String, Codable, Hashable, Sendable, CaseIterable {
    case gateWeight
    case gateScales
    case gateBiases
    case upWeight
    case upScales
    case upBiases
    case downWeight
    case downScales
    case downBiases
}

nonisolated struct ExpertKey: Codable, Hashable, Sendable {
    var modelRevision: String
    var layer: Int
    var expert: Int
}

nonisolated enum TensorRole: Hashable, Sendable {
    case layerResident(layer: Int)
    case stackedExperts(layer: Int, component: ExpertComponent)
    case rankZeroResident
    case tailResident
    case ignored
}

nonisolated enum TensorResidency: Hashable, Sendable {
    case resident(stage: Int)
    case streamedExpert(stage: Int, key: ExpertKey, component: ExpertComponent)
    case ignored
}

nonisolated struct LayerStorageProfile: Codable, Hashable, Sendable {
    var residentBytes: UInt64
    var expertBytes: UInt64
    var minimumCacheBytes: UInt64
    var stateBytes: UInt64
    var computeUnits: Double

    var stagedBytes: UInt64 {
        residentBytes + expertBytes
    }
}

nonisolated struct StreamingModelPlanningProfile: Codable, Hashable, Sendable {
    var identity: CheckpointIdentity
    var protocolVersion: Int
    var contextLength: Int
    var prefillChunkSize: Int
    var rankZeroResidentBytes: UInt64
    var tailResidentBytes: UInt64
    var activationBytesPerToken: UInt64
    var safetyReserveBytes: UInt64
    var layers: [LayerStorageProfile]
    var requiredFirstStageEndLayer: Int
    var expertCount: Int
    var expertsPerToken: Int

    var layerCount: Int {
        layers.count
    }

    /// Bytes of expert weights one layer's gather has to hold at once while
    /// prefilling a chunk.
    ///
    /// The cache budget covers what a shard keeps *between* passes; this is
    /// what it must find room for *during* one. A chunk of `prefillChunkSize`
    /// tokens routes up to `prefillChunkSize * expertsPerToken` slots, and the
    /// gather's operand is assembled from every distinct expert among them —
    /// which for a wide chunk is most of the layer. Budgeting only for the
    /// per-token top-k understates this by the chunk size.
    func peakGatherBytes(layers range: Range<Int>) -> UInt64 {
        guard expertCount > 0 else { return 0 }
        let routed = min(expertCount, max(1, prefillChunkSize * expertsPerToken))
        return layers[range].reduce(UInt64(0)) {
            max($0, $1.expertBytes * UInt64(routed) / UInt64(expertCount))
        }
    }
}

nonisolated struct StreamingExecutionProfile: Codable, Hashable, Sendable {
    var planning: StreamingModelPlanningProfile
    var expertCount: Int
    var topK: Int
    var quantizationBits: Int
    var quantizationGroupSize: Int
    var maximumConcurrentReads: Int
}

nonisolated protocol ExpertLayoutAdapter: Sendable {
    var executionProfile: StreamingExecutionProfile { get }
    func classify(tensorName: String) -> TensorRole
}

nonisolated struct StagedTensorRange: Codable, Hashable, Sendable {
    var tensorName: String
    var range: TensorByteRange
}

nonisolated struct StageWeightRequirements: Codable, Hashable, Sendable {
    var stage: Int
    var resident: [StagedTensorRange]
    var experts: [ExpertKey: [ExpertComponent: TensorByteRange]]

    var requiredBytes: UInt64 {
        resident.reduce(0) { $0 + $1.range.length }
            + experts.values.reduce(0) { total, components in
                total + components.values.reduce(0) { $0 + $1.length }
            }
    }

    var files: Set<String> {
        Set(resident.map(\.range.sourceFile))
            .union(experts.values.flatMap { $0.values.map(\.sourceFile) })
    }
}

nonisolated enum WeightResidencyPlanError: Error, LocalizedError, Equatable {
    case missingStageForLayer(Int)
    case invalidExpertDimension(tensor: String, expected: Int, actual: UInt64?)
    case duplicateExpertComponent(ExpertKey, ExpertComponent)

    var errorDescription: String? {
        switch self {
        case .missingStageForLayer(let layer):
            "No pipeline stage owns layer \(layer)."
        case .invalidExpertDimension(let tensor, let expected, let actual):
            "Tensor \(tensor) has \(actual.map(String.init) ?? "no") experts; expected \(expected)."
        case .duplicateExpertComponent(let key, let component):
            "Expert \(key.layer):\(key.expert) has duplicate \(component.rawValue) tensors."
        }
    }
}

nonisolated enum WeightResidencyPlanner {
    static func makePlan(
        catalogs: [SafeTensorCatalog],
        shards: [ShardPlan],
        adapter: any ExpertLayoutAdapter
    ) throws -> [StageWeightRequirements] {
        let profile = adapter.executionProfile
        var result = Dictionary(
            uniqueKeysWithValues: shards.map {
                ($0.rank, StageWeightRequirements(stage: $0.rank, resident: [], experts: [:]))
            }
        )

        for catalog in catalogs {
            for record in catalog.tensors.values {
                let role = adapter.classify(tensorName: record.name)
                switch role {
                case .ignored:
                    continue
                case .rankZeroResident:
                    guard let rank = shards.min(by: { $0.rank < $1.rank })?.rank else { continue }
                    result[rank]?.resident.append(
                        StagedTensorRange(
                            tensorName: record.name,
                            range: TensorByteRange(
                                sourceFile: record.sourceFile,
                                offset: record.absoluteOffset,
                                length: record.byteCount
                            )
                        )
                    )
                case .tailResident:
                    guard let rank = shards.max(by: { $0.rank < $1.rank })?.rank else { continue }
                    result[rank]?.resident.append(
                        StagedTensorRange(
                            tensorName: record.name,
                            range: TensorByteRange(
                                sourceFile: record.sourceFile,
                                offset: record.absoluteOffset,
                                length: record.byteCount
                            )
                        )
                    )
                case .layerResident(let layer):
                    let rank = try stage(for: layer, shards: shards)
                    result[rank]?.resident.append(
                        StagedTensorRange(
                            tensorName: record.name,
                            range: TensorByteRange(
                                sourceFile: record.sourceFile,
                                offset: record.absoluteOffset,
                                length: record.byteCount
                            )
                        )
                    )
                case .stackedExperts(let layer, let component):
                    guard record.shape.first == UInt64(profile.expertCount) else {
                        throw WeightResidencyPlanError.invalidExpertDimension(
                            tensor: record.name,
                            expected: profile.expertCount,
                            actual: record.shape.first
                        )
                    }
                    let rank = try stage(for: layer, shards: shards)
                    for expert in 0..<profile.expertCount {
                        let key = ExpertKey(
                            modelRevision: profile.planning.identity.revision,
                            layer: layer,
                            expert: expert
                        )
                        let range = try record.sliceAlongFirstDimension(index: expert)
                        if result[rank]?.experts[key]?[component] != nil {
                            throw WeightResidencyPlanError.duplicateExpertComponent(key, component)
                        }
                        result[rank]?.experts[key, default: [:]][component] = range
                    }
                }
            }
        }

        return result.values.sorted { $0.stage < $1.stage }
    }

    private static func stage(for layer: Int, shards: [ShardPlan]) throws -> Int {
        guard let shard = shards.first(where: {
            $0.layers.start <= layer && layer < $0.layers.endExclusive
        }) else {
            throw WeightResidencyPlanError.missingStageForLayer(layer)
        }
        return shard.rank
    }
}
