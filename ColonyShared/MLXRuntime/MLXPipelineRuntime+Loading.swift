import Foundation
import HuggingFace
import MLX
import MLXLMCommon
import MLXLLM
import MLXNN
import Tokenizers

extension MLXPipelineRuntime {
    // MARK: - Loading

    func loadModel(
        modelID: String,
        shard: ShardMetadata,
        revision: String = "main",
        memoryLimitBytes: UInt64? = nil,
        expertCacheBudgetBytes: UInt64? = nil,
        onProgress: @escaping @Sendable (ModelLoadProgress) -> Void
    ) async throws {
        if isModelLoaded(modelID: modelID, shard: shard) {
            onProgress(.complete)
            print("[MLXPipelineRuntime] reusing shard [\(shard.startLayer)..\(shard.endLayer)) for rank \(shard.deviceRank)")
            return
        }

        print("[MLXPipelineRuntime] loading \(modelID) shard [\(shard.startLayer)..\(shard.endLayer)) rank \(shard.deviceRank); HF cache \(ModelCacheUtilities.cacheDirectory.path)")
        let progressReporter = ProgressReporter()
        let shardSpec = ShardSpec(
            startLayer: shard.startLayer,
            endLayer: shard.endLayer,
            deviceRank: shard.deviceRank,
            worldSize: shard.worldSize
        )
        let usesSparseExperts = modelID == Qwen36ExpertLayoutAdapter.repository
            && revision == Qwen36ExpertLayoutAdapter.revision
        if usesSparseExperts {
            if let memoryLimitBytes, memoryLimitBytes <= UInt64(Int.max) {
                Memory.memoryLimit = Int(memoryLimitBytes)
            }
            // A slice of the budget, not all of it: the expert cache already
            // spends that budget on slices it is holding deliberately, and
            // MLX's free-buffer cache spending the same number again on
            // buffers it merely has not returned yet is how a shard planned to
            // fit ends up at twice its planned footprint.
            if let expertCacheBudgetBytes, expertCacheBudgetBytes <= UInt64(Int.max) {
                Memory.cacheLimit = Int(expertCacheBudgetBytes / 4)
            }
        }
        let ctx: ModelContext
        if usesSparseExperts {
            let directory = SnapshotCache.snapshotDirectory(repo: modelID, revision: revision)
            ctx = try await SparseCheckpointModelLoader().loadQwen36(
                directory: directory,
                shard: shardSpec,
                expertCacheBudgetBytes: expertCacheBudgetBytes
            )
            onProgress(.complete)
        } else {
            ctx = try await LLMModelFactory.shared.load(
                from: HuggingFaceDownloader(),
                using: HuggingFaceTokenizerLoader(),
                configuration: ModelConfiguration(id: modelID, revision: revision),
                shard: shardSpec,
                progressHandler: { progress in
                    if progressReporter.shouldReport(progress) {
                        print("[MLXPipelineRuntime] load progress \(ProgressFormatting.percent(progress.fractionCompleted)) (\(ProgressFormatting.byteProgress(completed: progress.completedUnitCount, total: progress.totalUnitCount)))")
                        onProgress(ModelLoadProgress(progress))
                    }
                }
            )
        }

        // Checkpoint 1: after loadWeights but before any eval.
        // active should be near-zero if MLX laziness held (no weights materialised yet).
        let preEval = Memory.snapshot()
        print("[MLXPipelineRuntime] memory pre-eval  — active: \(memGB(preEval.activeMemory))  peak: \(memGB(preEval.peakMemory))")

        // Materialise only this shard's weights. The factory skipped eval(model) so these
        // eval() calls are the first — and only — time shard tensors are pulled into RAM.
        if usesSparseExperts {
            let components: [Module]
            if shard.deviceRank == 0 {
                components = makeCoordinatorComponents(
                    model: ctx.model,
                    start: shard.startLayer,
                    end: shard.endLayer
                )?.modulesToEval ?? []
            } else if shard.deviceRank == shard.worldSize - 1 {
                components = makeWorkerComponents(
                    model: ctx.model,
                    start: shard.startLayer,
                    end: shard.endLayer
                )?.modulesToEval ?? []
            } else {
                components = makeMiddleWorkerComponents(
                    model: ctx.model,
                    start: shard.startLayer,
                    end: shard.endLayer
                )?.modulesToEval ?? []
            }
            let residentParameters = components.flatMap {
                $0.parameters().flattened().compactMap { name, array in
                    name.contains(".switch_mlp.") || name.hasPrefix("switch_mlp.")
                        ? nil
                        : array
                }
            }
            eval(residentParameters)
        } else if shard.deviceRank == 0 {
            if let c = makeCoordinatorComponents(model: ctx.model, start: shard.startLayer, end: shard.endLayer) {
                c.modulesToEval.forEach { eval($0) }
            }
        } else if shard.deviceRank == shard.worldSize - 1 {
            if let w = makeWorkerComponents(model: ctx.model, start: shard.startLayer, end: shard.endLayer) {
                w.modulesToEval.forEach { eval($0) }
            }
        } else {
            if let m = makeMiddleWorkerComponents(model: ctx.model, start: shard.startLayer, end: shard.endLayer) {
                m.modulesToEval.forEach { eval($0) }
            }
        }

        // Checkpoint 2: shard weights are now resident; cache may still hold temp buffers.
        let postEval = Memory.snapshot()
        print("[MLXPipelineRuntime] memory post-eval — active: \(memGB(postEval.activeMemory))  cache: \(memGB(postEval.cacheMemory))  peak: \(memGB(postEval.peakMemory))")

        // Drop temporary MLX buffers from model construction/download before this
        // runtime keeps the sharded context alive.
        Memory.clearCache()

        // Checkpoint 3: steady-state. This is what the shard actually costs at runtime.
        let steadyState = Memory.snapshot()
        print("[MLXPipelineRuntime] memory steady    — active: \(memGB(steadyState.activeMemory))  (rank \(shard.deviceRank)/\(shard.worldSize) layers [\(shard.startLayer)..\(shard.endLayer)))")
        self.context = ctx
        self.loadedModelID = modelID
        self.shard = shard
        print("[MLXPipelineRuntime] shard [\(shard.startLayer)..\(shard.endLayer)) loaded for rank \(shard.deviceRank)")
    }
}

private func memGB(_ bytes: Int) -> String {
    String(format: "%.2f GB", Double(bytes) / 1_073_741_824)
}
