import Foundation

nonisolated struct Qwen36StreamingPreflight: Sendable {
    var catalogs: [SafeTensorCatalog]
    var adapter: Qwen36ExpertLayoutAdapter
    var executionPlan: ExecutionPlan
    var manifest: ModelManifest
}

struct Qwen36StreamingCoordinator {
    func preflight(
        devices: [DeviceProfile],
        links: [NetworkLinkProfile] = [],
        peers: [PeerCacheEndpoint] = []
    ) async throws -> Qwen36StreamingPreflight {
        let identity = CheckpointIdentity(
            repository: Qwen36ExpertLayoutAdapter.repository,
            revision: Qwen36ExpertLayoutAdapter.revision
        )
        let manifest = try await HuggingFaceDownloader().fetchManifest(
            id: identity.repository,
            revision: identity.revision,
            matching: ["*.safetensors"]
        )
        let fetcher = PeerFirstCheckpointRangeFetcher(peers: peers)
        let preparation = CheckpointPreparationService(fetcher: fetcher)
        let catalogs = try await preparation.fetchCatalogs(
            identity: identity,
            manifest: manifest
        )
        let adapter = try Qwen36ExpertLayoutAdapter.profiled(catalogs: catalogs)
        let model = ModelProfile(
            id: identity.repository,
            layerCount: adapter.executionProfile.planning.layerCount,
            estimatedWeightBytes: catalogs.reduce(0) { $0 + $1.fileSize },
            hiddenSize: 2048,
            streaming: adapter.executionProfile.planning
        )
        let plan = try StaticPipelinePlanner(
            maxPipelineStages: devices.count
        ).makePlan(model: model, devices: devices, links: links)
        return Qwen36StreamingPreflight(
            catalogs: catalogs,
            adapter: adapter,
            executionPlan: plan,
            manifest: manifest
        )
    }

    func prepare(
        preflight: Qwen36StreamingPreflight,
        shard: ShardPlan,
        peers: [PeerCacheEndpoint] = [],
        progress: @escaping @Sendable (CheckpointPreparationProgress) -> Void = { _ in }
    ) async throws {
        let identity = preflight.adapter.executionProfile.planning.identity
        guard preflight.executionPlan.checkpointRevision == identity.revision else {
            throw CheckpointPreparationError.manifestIdentityMismatch
        }
        let requirements = try WeightResidencyPlanner.makePlan(
            catalogs: preflight.catalogs,
            shards: preflight.executionPlan.shards,
            adapter: preflight.adapter
        )
        guard let stage = requirements.first(where: { $0.stage == shard.rank }) else {
            throw WeightResidencyPlanError.missingStageForLayer(shard.layers.start)
        }

        let root = SnapshotCache.snapshotDirectory(
            repo: identity.repository,
            revision: identity.revision
        )
        _ = try await HuggingFaceDownloader().download(
            id: identity.repository,
            revision: identity.revision,
            matching: ["*.json", "*.jinja"],
            useLatest: false,
            progressHandler: { _ in }
        )
        _ = try await CheckpointPreparationService(
            fetcher: PeerFirstCheckpointRangeFetcher(peers: peers)
        ).prepareStage(
            identity: identity,
            catalogs: preflight.catalogs,
            requirements: stage,
            root: root,
            progress: progress
        )
    }

    func prepare(
        executionPlan: ExecutionPlan,
        shard: ShardPlan,
        peers: [PeerCacheEndpoint] = [],
        progress: @escaping @Sendable (CheckpointPreparationProgress) -> Void = { _ in }
    ) async throws {
        guard executionPlan.modelID == Qwen36ExpertLayoutAdapter.repository,
              executionPlan.checkpointRevision == Qwen36ExpertLayoutAdapter.revision,
              executionPlan.streamingProtocolVersion == 1 else {
            throw CheckpointPreparationError.manifestIdentityMismatch
        }
        let identity = CheckpointIdentity(
            repository: Qwen36ExpertLayoutAdapter.repository,
            revision: Qwen36ExpertLayoutAdapter.revision
        )
        let manifest = try await HuggingFaceDownloader().fetchManifest(
            id: identity.repository,
            revision: identity.revision,
            matching: ["*.safetensors"]
        )
        let preparation = CheckpointPreparationService(
            fetcher: PeerFirstCheckpointRangeFetcher(peers: peers)
        )
        let catalogs = try await preparation.fetchCatalogs(
            identity: identity,
            manifest: manifest
        )
        let adapter = try Qwen36ExpertLayoutAdapter.profiled(catalogs: catalogs)
        try await prepare(
            preflight: Qwen36StreamingPreflight(
                catalogs: catalogs,
                adapter: adapter,
                executionPlan: executionPlan,
                manifest: manifest
            ),
            shard: shard,
            peers: peers,
            progress: progress
        )
    }
}
