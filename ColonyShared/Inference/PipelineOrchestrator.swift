import Combine
import Foundation
import MLXLMCommon

// Runs on the coordinator device.
// Selects workers from discovered devices, loads shards on all ends in parallel,
// then opens data connections and runs the generation loop — streaming tokens to the UI.

@MainActor
final class PipelineOrchestrator: ObservableObject {

    // MARK: - Published state

    @Published private(set) var phase: OrchestratorPhase = .idle
    @Published private(set) var generatedText = ""
    @Published private(set) var lastError: String?
    @Published private(set) var statusNote: String?
    @Published private(set) var shardLoadProgress: Double?
    @Published private(set) var loadStatusText: String?
    @Published private(set) var loadDetailText: String?
    @Published private(set) var lastBenchmarkEvents: [BenchmarkEvent] = []
    @Published private(set) var generationMetrics: GenerationThroughput?
    /// `nil` means unlimited (generate until EOS).
    @Published var maxTokens: Int? = nil
    private var layerCount = 16

    // MARK: - Internal

    private let runtime = MLXPipelineRuntime()
    private let benchmarkRecorder = InMemoryBenchmarkRecorder()
    private var dataConnections: [TCPActivationConnection] = []
    private var generationTask: Task<Void, Never>?
    private var loadMonitorTask: Task<Void, Never>?
    private var localShardProgress: ModelLoadProgress = .zero
    private var workerShardProgresses: [ModelLoadProgress] = []
    private var aggregateLoadProgress: ModelLoadProgress = .zero
    private var lastLoadProgressBytes: Int64 = 0
    private var lastLoadProgressChange = Date()
    private var generationFirstTokenAtNanoseconds: UInt64?
    private var generatedTokenCount = 0
    private var generationParticipantCount = 1

    var distributedCompatibilityIssue: String? {
        ModelDistributedCompatibilityResolver.adaptersAvailable ? nil : ModelDistributedCompatibilityResolver.adapterStatus
    }

    var canStartGeneration: Bool {
        generationTask == nil && (phase == .idle || phase == .error)
    }

    var hasActiveGenerationTask: Bool { generationTask != nil }

    init() {
        runtime.setBenchmarkRecorder(benchmarkRecorder)
    }

    // MARK: - Entry point

    func run(prompt: String, workers: [DeviceProfile], localProfile: DeviceProfile, modelID: String) {
        guard canStartGeneration else { return }
        generationTask?.cancel()
        for conn in dataConnections { Task { await conn.close() } }
        dataConnections = []
        generatedText = ""
        lastError = nil
        statusNote = nil
        lastBenchmarkEvents = []
        resetGenerationMetrics()
        resetShardLoadProgress()
        loadStatusText = nil
        loadDetailText = nil

        generationTask = Task {
            await benchmarkRecorder.reset()
            _ = await runPipeline(
                prompt: prompt,
                workers: workers,
                local: localProfile,
                modelID: modelID,
                maxTokens: maxTokens
            ) { [weak self] text in
                self?.generatedText += text
            }
            generationTask = nil
        }
    }

    func generate(
        prompt: String,
        workers: [DeviceProfile],
        localProfile: DeviceProfile,
        modelID: String,
        maxTokens: Int?
    ) -> AsyncThrowingStream<String, Error> {
        let genID = "gen_\(String(UUID().uuidString.prefix(8)))"
        print("[Orchestrator:\(genID)] generate() called modelID=\(modelID) workers=\(workers.count) maxTokens=\(maxTokens.map(String.init) ?? "unlimited")")

        // Reset state and cancel any prior task BEFORE creating the new one. Doing this
        // inside the new task's body would cancel the new task itself (we're @MainActor;
        // `generationTask = task` is committed synchronously before the body runs).
        guard phase == .idle || phase == .error else {
            print("[Orchestrator:\(genID)] generate(): rejecting — phase=\(phase.rawValue)")
            return AsyncThrowingStream { continuation in
                continuation.finish(throwing: OrchestratorError.generationError("Generation already in progress"))
            }
        }
        generationTask?.cancel()
        for conn in dataConnections { Task { await conn.close() } }
        dataConnections = []
        generatedText = ""
        lastError = nil
        statusNote = nil
        lastBenchmarkEvents = []
        resetGenerationMetrics()
        resetShardLoadProgress()
        loadStatusText = nil
        loadDetailText = nil

        return AsyncThrowingStream { continuation in
            let task = Task { @MainActor [weak self] in
                guard let self else {
                    print("[Orchestrator:\(genID)] generate task: self deallocated")
                    continuation.finish()
                    return
                }
                print("[Orchestrator:\(genID)] generate task body running (phase=\(self.phase.rawValue), cancelled=\(Task.isCancelled))")
                await self.benchmarkRecorder.reset()
                var yieldedChunks = 0
                let error = await self.runPipeline(
                    prompt: prompt,
                    workers: workers,
                    local: localProfile,
                    modelID: modelID,
                    maxTokens: maxTokens
                ) { text in
                    yieldedChunks += 1
                    if yieldedChunks == 1 {
                        print("[Orchestrator:\(genID)] first token yielded to continuation")
                    }
                    continuation.yield(text)
                }

                print("[Orchestrator:\(genID)] runPipeline returned error=\(error?.localizedDescription ?? "nil") chunks=\(yieldedChunks) cancelled=\(Task.isCancelled)")
                if let error, !Task.isCancelled {
                    continuation.finish(throwing: error)
                } else {
                    continuation.finish()
                }
                self.generationTask = nil
                print("[Orchestrator:\(genID)] generate task: cleared generationTask")
            }

            generationTask = task
            print("[Orchestrator:\(genID)] generate task scheduled; generationTask assigned")
            // Intentionally do NOT cancel `task` if the HTTP client terminates the stream
            // early. Cancelling here interrupts MLX shard loading mid-flight and leaves
            // the orchestrator stuck busy; future requests would see "already in progress"
            // until the half-loaded state unwinds. Letting the load finish means the next
            // request finds the model ready.
            continuation.onTermination = { @Sendable _ in
                print("[Orchestrator:\(genID)] stream consumer terminated (not cancelling orchestrator task)")
            }
        }
    }

    func cancel() {
        generationTask?.cancel()
        generationTask = nil
        for conn in dataConnections { Task { await conn.close() } }
        dataConnections = []
        statusNote = nil
        resetShardLoadProgress()
        loadStatusText = nil
        stopLoadMonitor()
        finishGenerationMetrics()
        phase = .idle
    }

    // MARK: - Pipeline execution

    @discardableResult
    private func runPipeline(
        prompt: String,
        workers: [DeviceProfile],
        local: DeviceProfile,
        modelID: String,
        maxTokens: Int?,
        onToken: @escaping @MainActor (String) -> Void
    ) async -> Error? {
        let pipeStart = Date()
        func plog(_ msg: String) {
            print("[runPipeline t=\(String(format: "%.2f", Date().timeIntervalSince(pipeStart)))s] \(msg)")
        }
        plog("ENTER modelID=\(modelID) workers=\(workers.count)")
        do {
            plog("evaluating distributed compatibility")
            let compatibility = await ModelDistributedCompatibilityResolver.evaluate(modelID: modelID)
            plog("compatibility evaluated: canRunDistributed=\(compatibility.canRunDistributed) issue=\(compatibility.issue ?? "none")")
            if let l = compatibility.metadata?.hiddenLayers { self.layerCount = l }
            if modelID == Qwen36ExpertLayoutAdapter.repository, workers.isEmpty {
                throw OrchestratorError.generationError(
                    "Qwen3.6 expert streaming requires at least one selected worker."
                )
            }

            // Local-only paths: no workers selected, or model can't run distributed.
            let goLocal = workers.isEmpty || !compatibility.canRunDistributed
            plog("decision: goLocal=\(goLocal) (workers.isEmpty=\(workers.isEmpty))")
            if goLocal {
                if !compatibility.canRunDistributed {
                    let issue = compatibility.issue ?? "Distributed inference is not available for this model."
                    statusNote = compatibilityStatusNote(compatibility, issue: issue, modelID: modelID)
                    print("[PipelineOrchestrator] \(issue) \(ModelDistributedCompatibilityResolver.adapterStatus) Running locally.")
                }
                phase = .loadingShard
                resetShardLoadProgress()
                startLoadMonitor()
                let shard = ShardMetadata(
                    startLayer: 0,
                    endLayer: compatibility.metadata?.hiddenLayers ?? layerCount,
                    deviceRank: 0,
                    worldSize: 1,
                    useTensorParallel: false,
                    supportsTensor: false
                )
                // Peer cache phase: only when the snapshot is incomplete. Warm
                // runs (same model already on disk, or already loaded in RAM)
                // skip Hugging Face / peer sync entirely.
                let localRevision = "main"
                let localAlreadyLoaded = runtime.isModelLoaded(modelID: modelID, shard: shard)
                if !localAlreadyLoaded, !SnapshotCache.hasCompleteSnapshot(repo: modelID, revision: localRevision) {
                    if let manifest = try? await modelManifestForCacheFill(modelID: modelID, revision: localRevision) {
                        let snapshotDir = SnapshotCache.snapshotDirectory(repo: modelID, revision: localRevision)
                        phase = .syncingCache
                        _ = try? await PeerCacheCoordinator.ensureFilesPresent(
                            manifest: manifest,
                            snapshotDirectory: snapshotDir,
                            peers: [],
                            transport: .live,
                            huggingFaceFallback: .live(),
                            progress: { [weak self] cacheProgress in
                                guard cacheProgress.bytesTotal > 0 else { return }
                                Task { @MainActor [weak self] in
                                    guard let self else { return }
                                    self.localShardProgress = ModelLoadProgress(
                                        fraction: Double(cacheProgress.bytesCompleted) / Double(cacheProgress.bytesTotal),
                                        completedBytes: cacheProgress.bytesCompleted,
                                        totalBytes: cacheProgress.bytesTotal
                                    )
                                    self.recordLoadProgress(self.localShardProgress.fraction)
                                    self.updateShardLoadProgress()
                                }
                            }
                        )
                    }
                } else {
                    plog("skipping cache sync (loaded=\(localAlreadyLoaded) diskComplete=\(SnapshotCache.hasCompleteSnapshot(repo: modelID, revision: localRevision)))")
                }
                phase = .loadingShard
                resetShardLoadProgress()
                try await runtime.loadModel(modelID: modelID, shard: shard) { [weak self] progress in
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        self.localShardProgress = progress
                        self.recordLoadProgress(progress.fraction)
                        self.updateShardLoadProgress()
                    }
                }
                phase = .generating
                shardLoadProgress = nil
                loadStatusText = "Generating"
                stopLoadMonitor()
                startGenerationMetrics(participantCount: 1)
                for try await tokenID in runtime.generateLocalTokens(prompt: prompt, maxTokens: maxTokens) {
                    if Task.isCancelled { break }
                    if runtime.isStopToken(tokenID) { break }
                    if let text = runtime.tokenizer?.decode(tokenIds: [tokenID], skipSpecialTokens: true) {
                        onToken(text)
                    } else {
                        onToken("[\(tokenID)]")
                    }
                    recordGeneratedToken()
                }
                finishGenerationMetrics()
                loadStatusText = nil
                phase = .idle
                await publishBenchmarkSnapshot()
                return nil
            }

            // Distributed path: N workers, N+1 stages total.
            let N = workers.count
            let workerDescriptions = workers.map {
                "\($0.displayName) (\($0.platform.rawValue), \($0.host):\($0.controlPort))"
            }.joined(separator: "; ")
            statusNote = "Workers: \(workerDescriptions)"
            print("[PipelineOrchestrator] selected workers: \(workerDescriptions)")
            plog("entering DISTRIBUTED path with N=\(N) workers")

            // Plan memory-proportional layer boundaries.
            phase = .planning
            loadStatusText = "Planning shards"
            let L = compatibility.metadata?.hiddenLayers ?? layerCount
            let stages = N + 1
            let usesStreamingExperts = modelID == Qwen36ExpertLayoutAdapter.repository
            let planningSpan = BenchmarkSpan(
                recorder: benchmarkRecorder,
                sessionID: SessionID("orchestrator"),
                deviceID: local.id,
                startedKind: .planningStarted,
                finishedKind: .planningFinished,
                metadata: [
                    "modelID": modelID,
                    "workers": N.description,
                    "layers": L.description
                ]
            )
            await planningSpan.start()
            let streamingPreflight: Qwen36StreamingPreflight?
            let boundaries: [Int]
            if usesStreamingExperts {
                let preflight = try await Qwen36StreamingCoordinator().preflight(
                    devices: [local] + workers,
                    peers: workers.map(\.peerCacheEndpoint)
                )
                guard preflight.executionPlan.shards.count == stages else {
                    throw OrchestratorError.generationError(
                        "The selected devices cannot satisfy Qwen3.6 storage and memory requirements."
                    )
                }
                streamingPreflight = preflight
                boundaries = [0] + preflight.executionPlan.shards.map {
                    $0.layers.endExclusive
                }
            } else {
                streamingPreflight = nil
                let memoryWeights = [local.usableMemoryBytes] + workers.map(\.usableMemoryBytes)
                boundaries = memoryWeightedBoundaries(
                    layerCount: L,
                    memoryWeights: memoryWeights
                )
            }
            let boundaryDesc = zip([local] + workers, zip(boundaries, boundaries.dropFirst()))
                .map { device, range in "\(device.displayName) [\(range.0)..\(range.1))" }
                .joined(separator: ", ")
            print("[PipelineOrchestrator] shard plan: \(boundaryDesc)")
            await planningSpan.finish()

            phase = .loadingShard
            resetShardLoadProgress()
            startLoadMonitor()
            workerShardProgresses = Array(repeating: .zero, count: N)
            let localShardMeta = ShardMetadata(
                startLayer: boundaries[0],
                endLayer: boundaries[1],
                deviceRank: 0,
                worldSize: stages,
                useTensorParallel: false,
                supportsTensor: false
            )
            let localShardWasCached = runtime.isModelLoaded(modelID: modelID, shard: localShardMeta)
            plog("local shard [\(localShardMeta.startLayer)..\(localShardMeta.endLayer)) wasCached=\(localShardWasCached)")
            struct WorkerLoadResult: Sendable { let index: Int; let cached: Bool }

            // Build peer endpoint lists for the coordinator and each worker. Each device queries
            // all others so the one that already has files serves them to the rest.
            let coordinatorEndpoint = local.peerCacheEndpoint
            let allWorkerEndpoints = workers.map(\.peerCacheEndpoint)
            plog("fetching manifest")
            let revision = usesStreamingExperts
                ? Qwen36ExpertLayoutAdapter.revision
                : "main"
            let manifest: ModelManifest?

            // Seed the coordinator cache before worker loads — but only when the
            // local snapshot is incomplete / not already loaded. Warm runs reuse
            // the on-disk expected manifest and skip Hugging Face entirely.
            let diskComplete = SnapshotCache.hasCompleteSnapshot(repo: modelID, revision: revision)
            if let streamingPreflight {
                if localShardWasCached {
                    manifest = nil
                    plog("skipping streaming cache prepare — local shard already loaded")
                } else {
                    phase = .syncingCache
                    manifest = nil
                    let localPlan = streamingPreflight.executionPlan.shards[0]
                    try await Qwen36StreamingCoordinator().prepare(
                        preflight: streamingPreflight,
                        shard: localPlan,
                        peers: allWorkerEndpoints
                    ) { [weak self] preparationProgress in
                        guard preparationProgress.totalBytes > 0 else { return }
                        Task { @MainActor [weak self] in
                            guard let self else { return }
                            self.localShardProgress = ModelLoadProgress(
                                fraction: Double(preparationProgress.completedBytes)
                                    / Double(preparationProgress.totalBytes),
                                completedBytes: Int64(preparationProgress.completedBytes),
                                totalBytes: Int64(preparationProgress.totalBytes)
                            )
                            self.loadDetailText = preparationProgress.currentFile
                            self.recordLoadProgress(self.localShardProgress.fraction)
                            self.updateShardLoadProgress()
                        }
                    }
                    statusNote = "Qwen3.6 expert ranges are staged locally."
                }
            } else if localShardWasCached || diskComplete {
                // Still hand workers a manifest when available so they can peer-fill
                // without each hitting Hugging Face, but skip local sync work.
                let warm = SnapshotCache.loadExpectedManifest(repo: modelID, revision: revision)
                    ?? SnapshotCache.presentManifest(repo: modelID, revision: revision)
                manifest = warm.isEmpty ? nil : warm
                plog("skipping cache sync (loaded=\(localShardWasCached) diskComplete=\(diskComplete)) files=\(manifest?.files.count ?? 0)")
            } else {
                phase = .syncingCache
                let fullManifest = try await modelManifestForCacheFill(
                    modelID: modelID,
                    revision: revision
                )
                manifest = fullManifest
                plog("manifest acquired files=\(fullManifest.files.count)")
                let snapshotDir = SnapshotCache.snapshotDirectory(
                    repo: modelID,
                    revision: revision
                )
                plog("PeerCacheCoordinator.ensureFilesPresent START (peers=\(allWorkerEndpoints.count))")
                let peerCacheReport = try await PeerCacheCoordinator.ensureFilesPresent(
                    manifest: fullManifest,
                    snapshotDirectory: snapshotDir,
                    peers: allWorkerEndpoints,
                    transport: .live,
                    huggingFaceFallback: .live(),
                    progress: { [weak self] cacheProgress in
                        guard cacheProgress.bytesTotal > 0 else { return }
                        Task { @MainActor [weak self] in
                            guard let self else { return }
                            self.localShardProgress = ModelLoadProgress(
                                fraction: Double(cacheProgress.bytesCompleted) / Double(cacheProgress.bytesTotal),
                                completedBytes: cacheProgress.bytesCompleted,
                                totalBytes: cacheProgress.bytesTotal
                            )
                            self.recordLoadProgress(self.localShardProgress.fraction)
                            self.updateShardLoadProgress()
                        }
                    }
                )
                plog("PeerCacheCoordinator.ensureFilesPresent DONE fromPeers=\(peerCacheReport.fromPeers.count) fromHF=\(peerCacheReport.fromHuggingFace.count)")
                if !peerCacheReport.fromPeers.isEmpty {
                    let names = Set(peerCacheReport.fromPeers.values).sorted().joined(separator: ", ")
                    statusNote = "Got files from \(names)"
                } else if !peerCacheReport.fromHuggingFace.isEmpty {
                    statusNote = "Downloaded model on this device; workers will fetch it peer-to-peer."
                }
            }

            phase = .loadingShard
            resetShardLoadProgress()
            workerShardProgresses = Array(repeating: .zero, count: N)
            plog("runtime.loadModel START [\(localShardMeta.startLayer)..\(localShardMeta.endLayer))")
            try await runtime.loadModel(
                modelID: modelID,
                shard: localShardMeta,
                revision: revision,
                memoryLimitBytes: usesStreamingExperts ? local.usableMemoryBytes : nil,
                expertCacheBudgetBytes:
                    streamingPreflight?.executionPlan.shards[0].expertCacheBudgetBytes
            ) { [weak self] progress in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.localShardProgress = progress
                    self.recordLoadProgress(progress.fraction)
                    self.updateShardLoadProgress()
                }
            }
            plog("runtime.loadModel DONE")
            localShardProgress = .complete
            updateShardLoadProgress()
            print("[PipelineOrchestrator] local shard [\(localShardMeta.startLayer)..\(localShardMeta.endLayer)) \(localShardWasCached ? "reused" : "loaded")")

            guard runtime.canRunAsCoordinator() else {
                plog("FAIL: runtime.canRunAsCoordinator() == false")
                throw OrchestratorError.generationError("This MLXLLM build does not expose model internals for pipeline splitting.")
            }
            plog("dispatching to \(workers.count) worker(s)")

            let workerResults = try await withThrowingTaskGroup(of: WorkerLoadResult.self) { group in
                for (i, worker) in workers.enumerated() {
                    let rank = i + 1
                    let layerStart = boundaries[rank]
                    let layerEnd = boundaries[rank + 1]
                    // Each worker gets the coordinator + all other workers as peers.
                    let workerPeers = [coordinatorEndpoint] + allWorkerEndpoints.indices.filter { $0 != i }.map { allWorkerEndpoints[$0] }
                    group.addTask {
                        let workerLabel = "\(worker.displayName) [\(layerStart)..\(layerEnd)) rank \(rank)"
                        print("[Orchestrator] \(workerLabel): connecting to \(worker.host):\(worker.controlPort)")
                        let ctrl = WorkerControlClient(host: worker.host, port: worker.controlPort)
                        do {
                            try await withTimeout(
                                seconds: 5,
                                description: "Timed out connecting to \(worker.displayName) control channel"
                            ) { try await ctrl.connect() }
                            print("[Orchestrator] \(workerLabel): connected, sending loadShard")
                            let reply = try await withStallTimeout(
                                stallSeconds: 60,
                                description: "No progress from \(worker.displayName) for 60s"
                            ) { beat in
                                try await ctrl.loadShard(.init(
                                    modelID: modelID,
                                    layerStart: layerStart,
                                    layerEnd: layerEnd,
                                    rank: rank,
                                    worldSize: stages,
                                    revision: revision,
                                    peers: workerPeers,
                                    manifest: manifest,
                                    allowHuggingFaceFallback: usesStreamingExperts,
                                    expertStreaming: usesStreamingExperts,
                                    executionPlan: streamingPreflight?.executionPlan
                                )) { progress in
                                    beat()
                                    Task { @MainActor [weak self] in
                                        guard let self, i < self.workerShardProgresses.count else { return }
                                        self.workerShardProgresses[i] = progress
                                        self.recordLoadProgress(progress.fraction)
                                        self.updateShardLoadProgress()
                                    }
                                }
                            }
                            print("[Orchestrator] \(workerLabel): shard loaded")
                            await ctrl.disconnect()
                            let cached: Bool
                            if case .shardLoaded(_, let c) = reply { cached = c } else { cached = false }
                            return WorkerLoadResult(index: i, cached: cached)
                        } catch {
                            print("[Orchestrator] \(workerLabel): failed — \(error.localizedDescription)")
                            await ctrl.disconnect()
                            throw OrchestratorError.generationError("\(worker.displayName): \(error.localizedDescription)")
                        }
                    }
                }

                var results: [WorkerLoadResult] = []
                for try await result in group { results.append(result) }
                return results
            }

            plog("all worker shards loaded")
            for i in workers.indices { workerShardProgresses[i] = .complete }
            updateShardLoadProgress()

            let workerNotes = workers.enumerated().map { i, w in
                let cached = workerResults.first { $0.index == i }?.cached ?? false
                return "\(w.displayName) (\(w.platform.rawValue)) \(cached ? "reused" : "loaded")"
            }.joined(separator: "; ")
            statusNote = "Local shard \(localShardWasCached ? "reused" : "loaded"). Workers: \(workerNotes)."

            // Open N data connections in rank order.
            phase = .connecting
            loadStatusText = "Connecting workers"
            stopLoadMonitor()
            var dataConns: [TCPActivationConnection] = []
            for worker in workers {
                plog("opening activation channel to \(worker.displayName) at \(worker.host):\(worker.dataPort)")
                let conn = try await withTimeout(
                    seconds: 8,
                    description: "Timed out connecting to \(worker.displayName) activation channel"
                ) { [self] in
                    try await TCPActivationClient(
                        recorder: benchmarkRecorder,
                        deviceID: local.id
                    ).connect(host: worker.host, port: worker.dataPort)
                }
                plog("activation channel to \(worker.displayName) open")
                dataConns.append(conn)
            }
            dataConnections = dataConns

            // Run generation — coordinator drives the loop, yielding tokens.
            phase = .generating
            shardLoadProgress = nil
            loadStatusText = "Generating"
            startGenerationMetrics(participantCount: stages)
            plog("starting generateAsCoordinator")
            var tokensYielded = 0
            for await tokenID in runtime.generateAsCoordinator(
                prompt: prompt,
                maxTokens: maxTokens,
                dataConnections: dataConns
            ) {
                if Task.isCancelled { plog("generation loop cancelled at token \(tokensYielded)"); break }
                if runtime.isStopToken(tokenID) { plog("stop token at \(tokensYielded)"); break }
                if let text = runtime.tokenizer?.decode(tokenIds: [tokenID], skipSpecialTokens: true) {
                    onToken(text)
                } else {
                    onToken("[\(tokenID)]")
                }
                tokensYielded += 1
                recordGeneratedToken()
            }
            plog("generation loop exited tokensYielded=\(tokensYielded)")
            finishGenerationMetrics()
            for conn in dataConns { await conn.close() }
            dataConnections = []
            loadStatusText = nil
            phase = .idle
            await publishBenchmarkSnapshot()
            plog("EXIT clean")
            return nil

        } catch {
            if !Task.isCancelled {
                lastError = error.localizedDescription
                phase = .error
                print("[PipelineOrchestrator] runPipeline failed: \(error.localizedDescription) (\(type(of: error)))")
                plog("EXIT FAILED: \(error.localizedDescription) (\(type(of: error)))")
            } else {
                phase = .idle
                print("[PipelineOrchestrator] runPipeline cancelled")
                plog("EXIT cancelled")
            }
            shardLoadProgress = nil
            loadStatusText = nil
            stopLoadMonitor()
            finishGenerationMetrics()
            for conn in dataConnections { Task { await conn.close() } }
            dataConnections = []
            await publishBenchmarkSnapshot()
            return Task.isCancelled ? nil : error
        }
    }

    private func resetShardLoadProgress() {
        localShardProgress = .zero
        workerShardProgresses = []
        aggregateLoadProgress = .zero
        shardLoadProgress = nil
        loadStatusText = nil
        loadDetailText = nil
        lastLoadProgressBytes = 0
        lastLoadProgressChange = Date()
    }

    private func updateShardLoadProgress() {
        let all = [localShardProgress] + workerShardProgresses
        let totalBytes = all.reduce(Int64(0)) { $0 + $1.totalBytes }
        let completedBytes = all.reduce(Int64(0)) { $0 + $1.completedBytes }
        if totalBytes > 0 {
            aggregateLoadProgress = ModelLoadProgress(
                fraction: Double(completedBytes) / Double(totalBytes),
                completedBytes: completedBytes,
                totalBytes: totalBytes
            )
        } else {
            aggregateLoadProgress = ModelLoadProgress(
                fraction: all.reduce(0) { $0 + $1.fraction } / Double(max(1, all.count)),
                completedBytes: 0,
                totalBytes: 0
            )
        }
        shardLoadProgress = aggregateLoadProgress.fraction
    }

    private func recordLoadProgress(_ progress: Double) {
        let scaledBytes = Int64((progress * 1_000_000_000).rounded())
        guard scaledBytes > lastLoadProgressBytes else { return }
        lastLoadProgressBytes = scaledBytes
        lastLoadProgressChange = Date()
    }

    private func startLoadMonitor() {
        stopLoadMonitor()
        let startedAt = Date()
        loadMonitorTask = Task { [weak self] in
            while !Task.isCancelled {
                let elapsed = Int(Date().timeIntervalSince(startedAt))
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.loadDetailText = Self.estimatedRemainingText(
                        progress: self.aggregateLoadProgress,
                        elapsed: elapsed
                    )
                }
                try? await Task.sleep(nanoseconds: 2_000_000_000)
            }
        }
    }

    private func stopLoadMonitor() {
        loadMonitorTask?.cancel()
        loadMonitorTask = nil
        loadDetailText = nil
    }

    private func publishBenchmarkSnapshot() async {
        lastBenchmarkEvents = await benchmarkRecorder.snapshot()
    }

    private func resetGenerationMetrics() {
        generationFirstTokenAtNanoseconds = nil
        generatedTokenCount = 0
        generationParticipantCount = 1
        generationMetrics = nil
    }

    private func startGenerationMetrics(participantCount: Int) {
        generationFirstTokenAtNanoseconds = nil
        generatedTokenCount = 0
        generationParticipantCount = max(1, participantCount)
    }

    private func recordGeneratedToken() {
        let now = BenchmarkClock.nowNanoseconds()
        if generationFirstTokenAtNanoseconds == nil {
            generationFirstTokenAtNanoseconds = now
        }
        generatedTokenCount += 1
        publishGenerationMetrics(isActive: true, nowNanoseconds: now)
    }

    private func finishGenerationMetrics() {
        guard generationFirstTokenAtNanoseconds != nil else {
            return
        }
        publishGenerationMetrics(isActive: false, nowNanoseconds: BenchmarkClock.nowNanoseconds())
        generationFirstTokenAtNanoseconds = nil
    }

    private func publishGenerationMetrics(
        isActive: Bool,
        nowNanoseconds: UInt64
    ) {
        guard let started = generationFirstTokenAtNanoseconds else {
            return
        }
        let elapsed = Double(nowNanoseconds - started) / 1_000_000_000
        generationMetrics = GenerationThroughput(
            tokenCount: generatedTokenCount,
            elapsedSeconds: elapsed,
            participantCount: generationParticipantCount,
            isActive: isActive
        )
    }

    private func compatibilityStatusNote(
        _ compatibility: ModelDistributedCompatibility,
        issue: String,
        modelID: String
    ) -> String {
        let family = compatibility.metadata?.modelType ?? compatibility.metadata?.architectures?.first ?? modelID
        return "\(family): \(issue)"
    }

    private static func estimatedRemainingText(progress: ModelLoadProgress, elapsed: Int) -> String? {
        var parts: [String] = []
        if let bytes = ProgressFormatting.gigabyteProgress(
            completed: progress.completedBytes,
            total: progress.totalBytes
        ) {
            parts.append(bytes)
        }
        if progress.fraction >= 0.005, progress.fraction < 1, elapsed >= 2 {
            let remaining = Int((Double(elapsed) * (1 - progress.fraction) / progress.fraction).rounded())
            if remaining > 0, remaining < 24 * 60 * 60 {
                parts.append(formatRemaining(remaining))
            }
        }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    private static func formatRemaining(_ remaining: Int) -> String {
        if remaining < 60 { return "~\(remaining)s left" }
        if remaining < 60 * 60 { return "~\(Int(ceil(Double(remaining) / 60)))m left" }
        let hours = remaining / 3600
        let minutes = Int(ceil(Double(remaining % 3600) / 60))
        return "~\(hours)h \(minutes)m left"
    }
}

// MARK: - Layer boundary calculation

// Returns stages+1 boundary values in [0..layerCount], splitting layerCount layers
// Splits `layerCount` layers proportionally to each stage's usable memory.
// Each stage is guaranteed at least 1 layer. Falls back to even split when all
// weights are zero. boundaries[0] == 0, boundaries[N] == layerCount always.
func memoryWeightedBoundaries(layerCount: Int, memoryWeights: [UInt64]) -> [Int] {
    let stages = memoryWeights.count
    guard stages > 0, layerCount >= 0 else { return [0] }
    let total = Double(memoryWeights.reduce(0, +))
    guard total > 0 else { return evenSplitBoundaries(layerCount: layerCount, stages: stages) }

    var boundaries = [0]
    var cumulative: Double = 0
    for i in 0..<(stages - 1) {
        cumulative += Double(memoryWeights[i])
        let ideal = Int(round(cumulative / total * Double(layerCount)))
        let minB = boundaries.last! + 1
        let maxB = layerCount - (stages - 1 - i)
        boundaries.append(max(minB, min(maxB, ideal)))
    }
    boundaries.append(layerCount)
    return boundaries
}

func evenSplitBoundaries(layerCount: Int, stages: Int) -> [Int] {
    guard stages > 0, layerCount >= 0 else { return [0] }
    return (0...stages).map { i in
        i == stages ? layerCount : max(0, min(layerCount, Int(round(Double(i) * Double(layerCount) / Double(stages)))))
    }
}

// MARK: - Module-level timeout helper (usable from task group children, off MainActor)

private func withTimeout<T: Sendable>(
    seconds: UInt64,
    description: String,
    operation: @escaping @Sendable () async throws -> T
) async throws -> T {
    try await withThrowingTaskGroup(of: T.self) { group in
        group.addTask { try await operation() }
        group.addTask {
            try await Task.sleep(nanoseconds: seconds * 1_000_000_000)
            throw OrchestratorError.generationError(description)
        }
        guard let value = try await group.next() else {
            throw OrchestratorError.generationError(description)
        }
        group.cancelAll()
        return value
    }
}

private actor StallWatchdog {
    private var lastBeat: Date = Date()
    func tick() { lastBeat = Date() }
    func secondsSinceLastBeat() -> TimeInterval { Date().timeIntervalSince(lastBeat) }
}

// Runs `operation`, which receives a `beat` closure to call whenever progress is observed.
// If `beat` isn't called for `stallSeconds`, the operation is cancelled and a stall error is thrown.
// Unlike `withTimeout`, there's no wall-clock cap — long-but-progressing operations succeed.
private func withStallTimeout<T: Sendable>(
    stallSeconds: TimeInterval,
    description: String,
    operation: @escaping @Sendable (@Sendable @escaping () -> Void) async throws -> T
) async throws -> T {
    let watchdog = StallWatchdog()
    return try await withThrowingTaskGroup(of: T.self) { group in
        group.addTask {
            try await operation({
                Task { await watchdog.tick() }
            })
        }
        group.addTask {
            while true {
                try await Task.sleep(nanoseconds: 5_000_000_000)
                let idle = await watchdog.secondsSinceLastBeat()
                if idle >= stallSeconds {
                    throw OrchestratorError.generationError("\(description) (idle \(Int(idle))s)")
                }
            }
        }
        guard let value = try await group.next() else {
            throw OrchestratorError.generationError(description)
        }
        group.cancelAll()
        return value
    }
}

private func modelManifestForCacheFill(modelID: String, revision: String) async throws -> ModelManifest {
    // Prefer a previously persisted expected manifest when the snapshot is
    // already complete — avoids a Hugging Face round-trip on every message /
    // app launch for a model that was already downloaded.
    if let expected = SnapshotCache.loadExpectedManifest(repo: modelID, revision: revision),
       expected.missingFiles(in: SnapshotCache.snapshotDirectory(repo: modelID, revision: revision)).isEmpty {
        print("[PipelineOrchestrator] using complete local expected manifest for \(modelID) (\(expected.files.count) files)")
        return expected
    }

    do {
        let full = try await HuggingFaceDownloader().fetchManifest(id: modelID, revision: revision)
        let filtered = full.filtered(matching: ["*.safetensors", "*.json", "*.jinja"])
        if filtered.missingFiles(in: SnapshotCache.snapshotDirectory(repo: modelID, revision: revision)).isEmpty {
            try? SnapshotCache.saveExpectedManifest(filtered)
        }
        return filtered
    } catch {
        if let expected = SnapshotCache.loadExpectedManifest(repo: modelID, revision: revision) {
            print("[PipelineOrchestrator] using local expected manifest for \(modelID) after manifest fetch failed: \(error.localizedDescription)")
            return expected
        }
        let cached = SnapshotCache.presentManifest(repo: modelID, revision: revision)
        if !cached.files.isEmpty {
            print("[PipelineOrchestrator] using local cached manifest for \(modelID) after manifest fetch failed: \(error.localizedDescription)")
            return cached
        }
        throw error
    }
}

enum OrchestratorPhase: String, Sendable {
    case idle         = "Idle"
    case planning     = "Planning…"
    case syncingCache = "Syncing cache…"
    case loadingShard = "Loading shard…"
    case connecting   = "Connecting…"
    case generating   = "Generating…"
    case error        = "Error"
}

struct GenerationThroughput: Equatable, Sendable {
    var tokenCount: Int
    var elapsedSeconds: TimeInterval
    var participantCount: Int
    var isActive: Bool

    var tokensPerSecond: Double {
        guard elapsedSeconds > 0, tokenCount > 1 else { return 0 }
        return Double(tokenCount - 1) / elapsedSeconds
    }
}

enum OrchestratorError: Error, LocalizedError {
    case planFailed
    case generationError(String)

    var errorDescription: String? {
        switch self {
        case .planFailed:               "Planner could not produce a pipeline plan"
        case .generationError(let msg): msg
        }
    }
}
