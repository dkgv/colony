import Foundation
import MLX
import MLXLMCommon

// Manages the loaded model shard and runs the pipeline forward pass for one device.
//
// Pipeline protocol (over the existing TCP activation transport):
//   Coordinator (rank 0)
//     embed(inputIDs) -> hidden
//     run blocks[0..N/2]  -> hidden
//     serialise hidden -> TensorEnvelope -> TCP send
//     TCP receive <- token TensorEnvelope <- Worker
//     repeat for each decode step
//
//   Worker (rank 1)
//     TCP receive <- hidden TensorEnvelope <- Coordinator
//     run blocks[N/2..N] -> hidden
//     norm + lm_head -> logits
//     argmax -> nextToken
//     serialise nextToken -> TCP send
//     repeat

final class MLXPipelineRuntime: @unchecked Sendable {

    var context: ModelContext?
    var loadedModelID: String?
    var shard: ShardMetadata?
    var benchmarkRecorder: (any BenchmarkRecording)?
    private let memoryPressureController = RuntimeMemoryPressureController()

    init() {
        memoryPressureController.start()
    }

    deinit {
        memoryPressureController.stop()
    }

    func setBenchmarkRecorder(_ recorder: (any BenchmarkRecording)?) {
        benchmarkRecorder = recorder
    }

    var isShardLoaded: Bool { context != nil }
    var tokenizer: (any MLXLMCommon.Tokenizer)? { context?.tokenizer }

    func isModelLoaded(modelID: String, shard: ShardMetadata) -> Bool {
        context != nil && loadedModelID == modelID && self.shard == shard
    }

    func isStopToken(_ token: Int) -> Bool {
        guard let tokenizer else { return false }
        return isEOS(token: token, tokenizer: tokenizer)
    }

    func reset() {
        context = nil
        loadedModelID = nil
        shard = nil
        Memory.clearCache()
    }

    func computeSpan(
        session: SessionID,
        shard: ShardMetadata,
        phase: String,
        sequenceID: UInt64,
        tokenCount: Int
    ) -> BenchmarkSpan {
        BenchmarkSpan(
            recorder: benchmarkRecorder,
            sessionID: session,
            deviceID: DeviceID("rank-\(shard.deviceRank)"),
            startedKind: .mlxComputeStarted,
            finishedKind: .mlxComputeFinished,
            layerRange: LayerRange(start: shard.startLayer, endExclusive: shard.endLayer),
            metadata: [
                "phase": phase,
                "rank": shard.deviceRank.description,
                "worldSize": shard.worldSize.description,
                "sequenceID": sequenceID.description,
                "tokenCount": tokenCount.description
            ]
        )
    }
}
