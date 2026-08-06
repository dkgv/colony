import Combine
import Foundation

// Runs on every device (coordinator and workers).
// Handles ControlCommands on the control channel:
//   - ping       → pong
//   - loadShard  → load model weights for this device's layer range,
//                  then start listening on dataPort for the coordinator's
//                  activation connection and run the worker inference loop.

@MainActor
final class WorkerInferenceService: ObservableObject {

    @Published private(set) var status: WorkerStatus = .idle
    @Published private(set) var lastError: String?
    @Published private(set) var shardLoadProgress: Double?
    @Published private(set) var loadStatusText: String?
    @Published private(set) var loadDetailText: String?

    private let runtime = MLXPipelineRuntime()
    private let benchmarkRecorder = InMemoryBenchmarkRecorder()
    private let controlPort: UInt16
    private let dataPort: UInt16
    private let fileServerPort: UInt16
    private lazy var controlServer: WorkerControlServer = WorkerControlServer(port: controlPort) { [weak self] command, conn in
        await self?.handle(command, on: conn)
    }
    private lazy var fileServer: PeerFileServer = PeerFileServer(port: fileServerPort)
    private var dataListener: TCPActivationListener?
    private var workerTask: Task<Void, Never>?
    private var loadMonitorTask: Task<Void, Never>?
    private var loadProgress: ModelLoadProgress = .zero
    private var lastLoadProgressBytes: Int64 = 0
    private var lastLoadProgressChange = Date()

    init(controlPort: UInt16, dataPort: UInt16 = 8788, fileServerPort: UInt16 = 8789) {
        self.controlPort = controlPort
        self.dataPort = dataPort
        self.fileServerPort = fileServerPort == 0 ? 8789 : fileServerPort
        runtime.setBenchmarkRecorder(benchmarkRecorder)
    }

    func startListening() {
        guard status == .idle || status == .error else { return }
        do {
            print("[WorkerInferenceService] starting control=\(controlPort) data=\(dataPort) file=\(fileServerPort)")
            try controlServer.start()
            try fileServer.start()
            status = .listening
        } catch {
            lastError = error.localizedDescription
            status = .error
        }
    }

    func stopListening() {
        controlServer.stop()
        fileServer.stop()
        dataListener?.stop()
        dataListener = nil
        workerTask?.cancel()
        workerTask = nil
        status = .idle
        shardLoadProgress = nil
        loadStatusText = nil
        stopLoadMonitor()
    }

    // MARK: - Command dispatch

    private func handle(_ command: ControlCommand, on conn: WorkerControlConnection) async {
        switch command {
        case .ping:
            conn.send(ControlReplyEncoder.pong())
        case .loadShard(let p):
            await handleLoadShard(p, conn: conn)
        case .listCachedFiles(let p):
            let manifest = SnapshotCache.presentManifest(repo: p.repo, revision: p.revision)
            conn.send(ControlReplyEncoder.cachedFiles(manifest))
        }
    }

    private func handleLoadShard(_ p: ControlCommand.LoadShardPayload, conn: WorkerControlConnection) async {
        print("[WorkerInferenceService] loadShard model=\(p.modelID) rank=\(p.rank)/\(p.worldSize) layers=[\(p.layerStart)..\(p.layerEnd)) peers=\(p.peers?.count ?? 0) peerOnly=\(p.allowHuggingFaceFallback == false)")
        let shard = ShardMetadata(
            startLayer: p.layerStart,
            endLayer: p.layerEnd,
            deviceRank: p.rank,
            worldSize: p.worldSize,
            useTensorParallel: false,
            supportsTensor: false
        )

        if runtime.isModelLoaded(modelID: p.modelID, shard: shard) {
            do {
                if dataListener == nil {
                    try await startWorkerLoop()
                }
                status = .shardLoaded
                shardLoadProgress = 1
                loadProgress = .complete
                loadStatusText = "Using cached shard"
                print("[WorkerInferenceService] reusing shard [\(shard.startLayer)..\(shard.endLayer)) for rank \(shard.deviceRank)")
                conn.send(ControlReplyEncoder.progress(.complete))
                conn.send(ControlReplyEncoder.shardLoaded(shard.endLayer - shard.startLayer, cached: true))
            } catch {
                lastError = error.localizedDescription
                status = .error
                conn.send(ControlReplyEncoder.error(error.localizedDescription))
            }
            return
        }

        workerTask?.cancel()
        workerTask = nil
        dataListener?.stop()
        dataListener = nil
        shardLoadProgress = 0
        loadProgress = .zero
        lastLoadProgressBytes = 0
        lastLoadProgressChange = Date()
        startLoadMonitor()
        lastError = nil

        do {
            // Peer cache phase: fill snapshot directory from peers before MLX loads the model.
            let revision = p.revision ?? "main"
            let peers = p.peers ?? []
            if p.expertStreaming == true {
                guard let executionPlan = p.executionPlan,
                      let shardPlan = executionPlan.shards.first(where: { $0.rank == p.rank })
                else {
                    throw WorkerInferenceError.missingStreamingPlan(p.modelID)
                }
                status = .syncingCache
                try await Qwen36StreamingCoordinator().prepare(
                    executionPlan: executionPlan,
                    shard: shardPlan,
                    peers: peers
                ) { [weak self] progress in
                    guard progress.totalBytes > 0 else { return }
                    let fraction = Double(progress.completedBytes) / Double(progress.totalBytes)
                    Task { @MainActor [weak self] in
                        self?.conn(conn, sendProgress: ModelLoadProgress(
                            fraction: fraction,
                            completedBytes: Int64(progress.completedBytes),
                            totalBytes: Int64(progress.totalBytes)
                        ))
                    }
                }
            } else if SnapshotCache.hasCompleteSnapshot(repo: p.modelID, revision: revision) {
                print("[WorkerInferenceService] skipping cache sync — snapshot already complete for \(p.modelID)")
            } else if let manifest = try await loadManifest(from: p, revision: revision) {
                let snapshotDir = SnapshotCache.snapshotDirectory(repo: p.modelID, revision: revision)
                let fallback = p.allowHuggingFaceFallback == false
                    ? HuggingFaceFallback.peerOnly()
                    : HuggingFaceFallback.live()
                status = .syncingCache
                print("[WorkerInferenceService] cache sync starting; peers=\(peers.count) peerOnly=\(p.allowHuggingFaceFallback == false) files=\(manifest.files.count)")
                let report = try await PeerCacheCoordinator.ensureFilesPresent(
                    manifest: manifest,
                    snapshotDirectory: snapshotDir,
                    peers: peers,
                    transport: .live,
                    huggingFaceFallback: fallback,
                    progress: { [weak self] cacheProgress in
                        guard cacheProgress.bytesTotal > 0 else { return }
                        Task { @MainActor [weak self] in
                            guard let self else { return }
                            let fraction = Double(cacheProgress.bytesCompleted) / Double(cacheProgress.bytesTotal)
                            self.conn(conn, sendProgress: ModelLoadProgress(
                                fraction: fraction,
                                completedBytes: cacheProgress.bytesCompleted,
                                totalBytes: cacheProgress.bytesTotal
                            ))
                        }
                    }
                )
                let fromPeerNames = Set(report.fromPeers.values).sorted().joined(separator: ", ")
                print("[WorkerInferenceService] cache sync done; fromPeers=[\(fromPeerNames)] fromHF=\(report.fromHuggingFace.count) cached=\(report.skippedAlreadyCached.count)")
                if !report.fromPeers.isEmpty {
                    loadStatusText = "Got files from \(fromPeerNames)"
                }
            } else {
                print("[WorkerInferenceService] no manifest — skipping cache sync (peerOnly=\(p.allowHuggingFaceFallback == false))")
            }

            status = .loadingShard
            shardLoadProgress = 0
            loadProgress = .zero
            print("[WorkerInferenceService] starting shard load rank=\(shard.deviceRank)/\(shard.worldSize) layers=[\(shard.startLayer)..\(shard.endLayer))")
            try await runtime.loadModel(
                modelID: p.modelID,
                shard: shard,
                revision: revision,
                memoryLimitBytes: p.executionPlan?.shards
                    .first(where: { $0.rank == p.rank })
                    .flatMap { plan in
                        guard let resident = plan.residentMemoryBytes,
                              let cache = plan.expertCacheBudgetBytes else {
                            return nil
                        }
                        return resident + cache + 512 * 1024 * 1024
                    },
                expertCacheBudgetBytes: p.executionPlan?.shards
                    .first(where: { $0.rank == p.rank })?
                    .expertCacheBudgetBytes
            ) { [weak self] progress in
                Task { @MainActor [weak self] in
                    self?.conn(conn, sendProgress: progress)
                }
            }
            status = .shardLoaded
            shardLoadProgress = 1
            loadProgress = .complete
            loadStatusText = nil
            stopLoadMonitor()
            try await startWorkerLoop()
            conn.send(ControlReplyEncoder.shardLoaded(shard.endLayer - shard.startLayer, cached: false))
        } catch {
            print("[WorkerInferenceService] loadShard failed: \(error)")
            lastError = error.localizedDescription
            status = .error
            shardLoadProgress = nil
            loadStatusText = nil
            stopLoadMonitor()
            conn.send(ControlReplyEncoder.error(error.localizedDescription))
        }
    }

    // MARK: - Data-plane worker loop

    private func startWorkerLoop() async throws {
        let listener: TCPActivationListener
        do {
            listener = try TCPActivationListener(
                port: dataPort,
                recorder: benchmarkRecorder,
                deviceID: DeviceID("worker")
            )
        } catch {
            throw WorkerInferenceError.dataListenerBindFailed(dataPort, error)
        }
        dataListener = listener
        status = .waitingForCoordinator
        loadStatusText = nil
        let connections = try await listener.start()

        workerTask = Task {
            for await conn in connections {
                if Task.isCancelled { break }
                await runWorker(on: conn)
                // Reset — ready for the next generation request
                await MainActor.run { self.status = .shardLoaded }
            }
        }
    }

    private func runWorker(on conn: TCPActivationConnection) async {
        await MainActor.run { self.status = .generating }
        defer {
            Task { await conn.close() }
        }
        do {
            try await runtime.runAsWorker(dataConnection: conn)
        } catch {
            await MainActor.run {
                self.lastError = error.localizedDescription
                self.status = .error
            }
        }
    }

    // MARK: - Helpers

    private func conn(_ conn: WorkerControlConnection, sendProgress progress: ModelLoadProgress) {
        loadProgress = progress
        shardLoadProgress = progress.fraction
        recordLoadProgress(progress.fraction)
        conn.send(ControlReplyEncoder.progress(progress))
    }

    private func loadManifest(
        from payload: ControlCommand.LoadShardPayload,
        revision: String
    ) async throws -> ModelManifest? {
        if let manifest = payload.manifest {
            return manifest
        }
        if payload.allowHuggingFaceFallback == false {
            throw WorkerInferenceError.missingPeerManifest(payload.modelID)
        }
        return try? await HuggingFaceDownloader().fetchManifest(id: payload.modelID, revision: revision)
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
                        progress: self.loadProgress,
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

enum WorkerStatus: String, Sendable {
    case idle                  = "Idle"
    case listening             = "Listening"
    case syncingCache          = "Syncing cache…"
    case loadingShard          = "Loading shard…"
    case shardLoaded           = "Shard loaded"
    case waitingForCoordinator = "Waiting…"
    case generating            = "Generating…"
    case error                 = "Error"
}

enum WorkerInferenceError: Error, LocalizedError {
    case dataListenerBindFailed(UInt16, Error)
    case missingPeerManifest(String)
    case peerOnlyModelCacheMiss([String])
    case missingStreamingPlan(String)

    var errorDescription: String? {
        switch self {
        case .dataListenerBindFailed(let port, let error):
            "Cannot bind data port \(port): \(error.localizedDescription)"
        case .missingPeerManifest(let modelID):
            "Worker was asked to load \(modelID) from peers only, but the coordinator did not provide a model manifest."
        case .peerOnlyModelCacheMiss(let names):
            "Model files were not available from peers: \(names.joined(separator: ", "))"
        case .missingStreamingPlan(let modelID):
            "Worker was asked to stream experts for \(modelID) without a pinned execution plan."
        }
    }
}

private extension HuggingFaceFallback {
    static func peerOnly() -> HuggingFaceFallback {
        HuggingFaceFallback(fetch: { _, _, files, _, _ in
            throw WorkerInferenceError.peerOnlyModelCacheMiss(files.map(\.name))
        })
    }
}
