import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXLLM

enum DistributedModelAdapterRegistry {
    static let availableModelTypes: Set<String> = [
        "llama",
        "qwen2",
        "qwen3",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_5_text",
        "qwen3_next",
    ]

    // reference/infer-ring uses N1k1tung/mlx-swift-lm ios-distrib-0.3.0,
    // where these model families expose `model.layers` as `TransformerLayer`.
    static let referenceForkModelTypes: Set<String> = [
        "deepseek_v3",
        "glm4_moe",
        "gpt_oss",
        "lfm2",
        "llama",
        "qwen3",
        "qwen3_moe",
    ]

    static var knownModelTypes: Set<String> {
        availableModelTypes.union(referenceForkModelTypes)
    }

    static func hasAdapter(for normalizedModelType: String?) -> Bool {
        guard let normalizedModelType else { return false }
        return availableModelTypes.contains(normalizedModelType)
    }

    static func referenceForkHasAdapter(for normalizedModelType: String?) -> Bool {
        guard let normalizedModelType else { return false }
        return referenceForkModelTypes.contains(normalizedModelType)
    }

    static let missingAdapterReason =
        "This build has distributed adapters for Llama, standard Qwen decoders, and Qwen hybrid MLXLLM models exposed through the local mlx-swift-lm fork."
}

// Callable wrapper for a single transformer block, used by pipeline stages.
// The MLXLLM models keep their layer arrays private, so Block is populated by
// model-specific subclasses or a future fork that exposes those arrays publicly.
struct Block {
    let module: Module
    private let _call: (
        MLXArray,
        MLXFast.ScaledDotProductAttentionMaskMode,
        (any KVCache)?
    ) async throws -> MLXArray

    init(
        module: Module,
        _ call: @escaping (
            MLXArray,
            MLXFast.ScaledDotProductAttentionMaskMode,
            (any KVCache)?
        ) async throws -> MLXArray
    ) {
        self.module = module
        self._call = call
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: (any KVCache)?
    ) async throws -> MLXArray {
        try await _call(x, mask, cache)
    }
}

struct CoordinatorComponents {
    var embed: (MLXArray) -> MLXArray
    var blocks: [Block]
    var modulesToEval: [Module]
}

struct WorkerComponents {
    var blocks: [Block]
    var norm: (MLXArray) -> MLXArray
    var lmHead: (MLXArray) -> MLXArray
    var modulesToEval: [Module]
}

struct MiddleWorkerComponents {
    var blocks: [Block]
    var modulesToEval: [Module]
}

// MARK: - Extraction

func makeCoordinatorComponents(
    model: any LanguageModel,
    start: Int,
    end: Int
) -> CoordinatorComponents? {
    guard let adapter = ReflectedCausalDecoderAdapter(model: model),
          let slice = adapter.blocksSlice(start: start, end: end)
    else {
        return nil
    }

    return CoordinatorComponents(
        embed: adapter.embed,
        blocks: slice,
        modulesToEval: [adapter.embedModule] + slice.map(\.module)
    )
}

func makeWorkerComponents(
    model: any LanguageModel,
    start: Int,
    end: Int
) -> WorkerComponents? {
    guard let adapter = ReflectedCausalDecoderAdapter(model: model),
          let slice = adapter.blocksSlice(start: start, end: end)
    else {
        return nil
    }

    var modules: [Module] = slice.map(\.module)
    modules.append(adapter.normModule)
    if let lmHeadModule = adapter.lmHeadModule {
        modules.append(lmHeadModule)
    } else {
        modules.append(adapter.embedModule)
    }

    return WorkerComponents(
        blocks: slice,
        norm: adapter.norm,
        lmHead: adapter.lmHead,
        modulesToEval: modules
    )
}

func makeMiddleWorkerComponents(
    model: any LanguageModel,
    start: Int,
    end: Int
) -> MiddleWorkerComponents? {
    guard let adapter = ReflectedCausalDecoderAdapter(model: model),
          let slice = adapter.blocksSlice(start: start, end: end)
    else {
        return nil
    }
    return MiddleWorkerComponents(
        blocks: slice,
        modulesToEval: slice.map(\.module)
    )
}

// MARK: - Cache creation

func makeLayerCaches(
    for model: any LanguageModel,
    start: Int,
    end: Int
) -> [(any KVCache)?] {
    let all = model.newCache(parameters: nil)
    guard start < all.count else { return Array(repeating: nil, count: max(0, end - start)) }
    let slice = all[start..<min(end, all.count)]
    return slice.map { Optional($0) }
}

// MARK: - Reflected Causal Decoders

private struct ReflectedCausalDecoderAdapter {
    let embedModule: Embedding
    let normModule: RMSNorm
    let lmHeadModule: Linear?
    let blocks: [Block]

    init?(model: any LanguageModel) {
        if let pipelineModel = model as? any PipelineShardableLanguageModel {
            self.embedModule = pipelineModel.pipelineShardEmbedTokens
            self.normModule = pipelineModel.pipelineShardNorm
            self.lmHeadModule = pipelineModel.pipelineShardLMHead
            self.blocks = pipelineModel.pipelineShardLayers.map { layer in
                Block(module: layer.module) { x, mask, cache in
                    let ssmMask: MLXArray? =
                        layer.cacheKind == .mamba
                        ? pipelineModel.pipelineShardSSMMask(hiddenStates: x, cache: cache)
                        : nil
                    return layer(
                        x,
                        attentionMask: mask,
                        ssmMask: ssmMask,
                        cache: cache
                    )
                }
            }
            return
        }

        let inner: Module
        let lmHead: Linear?
        let kvHeads: Int?

        switch model {
        case let llama as LlamaModel:
            inner = llama.model
            lmHead = llama.childModule("lm_head") as? Linear
            kvHeads = llama.kvHeads.first
        case let qwen2 as Qwen2Model:
            inner = qwen2.model
            lmHead = qwen2.childModule("lm_head") as? Linear
            kvHeads = qwen2.kvHeads.first
        case let qwen3 as Qwen3Model:
            inner = qwen3.model
            lmHead = qwen3.childModule("lm_head") as? Linear
            kvHeads = qwen3.kvHeads.first
        default:
            return nil
        }

        guard let embed = inner.childModule("embed_tokens") as? Embedding,
              let norm = inner.childModule("norm") as? RMSNorm,
              let layerModules = inner.childModuleArray("layers")
        else {
            return nil
        }

        let reflectedBlocks = layerModules.compactMap { reflectedModule -> Block? in
            guard let reflected = ReflectedDecoderBlock(module: reflectedModule, kvHeads: kvHeads) else {
                return nil
            }
            return Block(module: reflected.module, reflected.callAsFunction)
        }
        guard reflectedBlocks.count == layerModules.count else { return nil }

        self.embedModule = embed
        self.normModule = norm
        self.lmHeadModule = lmHead
        self.blocks = reflectedBlocks
    }

    func blocksSlice(start: Int, end: Int) -> [Block]? {
        guard start >= 0, end >= start, end <= blocks.count else { return nil }
        return Array(blocks[start..<end])
    }

    func embed(_ inputIDs: MLXArray) -> MLXArray {
        embedModule(inputIDs)
    }

    func norm(_ hidden: MLXArray) -> MLXArray {
        normModule(hidden)
    }

    func lmHead(_ hidden: MLXArray) -> MLXArray {
        if let lmHeadModule {
            return lmHeadModule(hidden)
        }
        return embedModule.asLinear(hidden)
    }
}

private struct ReflectedDecoderBlock {
    let module: Module
    private let attention: ReflectedAttention
    private let mlp: UnaryLayer
    private let inputLayerNorm: RMSNorm
    private let postAttentionLayerNorm: RMSNorm

    init?(module: Module, kvHeads: Int?) {
        guard let attentionModule = module.childModule("self_attn"),
              let attention = ReflectedAttention(module: attentionModule, kvHeads: kvHeads),
              let mlp = module.childModule("mlp") as? UnaryLayer,
              let inputLayerNorm = module.childModule("input_layernorm") as? RMSNorm,
              let postAttentionLayerNorm = module.childModule("post_attention_layernorm") as? RMSNorm
        else {
            return nil
        }

        self.module = module
        self.attention = attention
        self.mlp = mlp
        self.inputLayerNorm = inputLayerNorm
        self.postAttentionLayerNorm = postAttentionLayerNorm
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: (any KVCache)?
    ) -> MLXArray {
        var residual = attention(inputLayerNorm(x), mask: mask, cache: cache)
        let hidden = x + residual
        residual = mlp(postAttentionLayerNorm(hidden))
        return hidden + residual
    }
}

private struct ReflectedAttention {
    private let wq: Linear
    private let wk: Linear
    private let wv: Linear
    private let wo: Linear
    private let qNorm: RMSNorm?
    private let kNorm: RMSNorm?
    private let rope: any RoPELayer
    private let attentionHeads: Int
    private let kvHeads: Int
    private let scale: Float

    init?(module: Module, kvHeads explicitKVHeads: Int?) {
        guard let wq = module.childModule("q_proj") as? Linear,
              let wk = module.childModule("k_proj") as? Linear,
              let wv = module.childModule("v_proj") as? Linear,
              let wo = module.childModule("o_proj") as? Linear,
              let rope = module.childModule("rope") as? any RoPELayer
        else {
            return nil
        }

        guard let kvHeads = explicitKVHeads ?? Self.inferredKVHeads(qProjection: wq, kProjection: wk) else {
            return nil
        }
        guard kvHeads > 0 else { return nil }

        let keyOutputDimensions = wk.shape.0
        guard keyOutputDimensions % kvHeads == 0 else { return nil }
        let headDimensions = keyOutputDimensions / kvHeads
        guard headDimensions > 0, wq.shape.0 % headDimensions == 0 else { return nil }

        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
        self.qNorm = module.childModule("q_norm") as? RMSNorm
        self.kNorm = module.childModule("k_norm") as? RMSNorm
        self.rope = rope
        self.kvHeads = kvHeads
        self.attentionHeads = wq.shape.0 / headDimensions
        self.scale = pow(Float(headDimensions), -0.5)
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: (any KVCache)?
    ) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)

        var queries = wq(x)
        var keys = wk(x)
        var values = wv(x)

        queries = queries.reshaped(batch, length, attentionHeads, -1)
        keys = keys.reshaped(batch, length, kvHeads, -1)
        if let qNorm {
            queries = qNorm(queries)
        }
        if let kNorm {
            keys = kNorm(keys)
        }
        queries = queries.transposed(0, 2, 1, 3)
        keys = keys.transposed(0, 2, 1, 3)
        values = values.reshaped(batch, length, kvHeads, -1).transposed(0, 2, 1, 3)

        queries = applyReflectedRotary(rope, to: queries, cache: cache)
        keys = applyReflectedRotary(rope, to: keys, cache: cache)

        let output = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(batch, length, -1)

        return wo(output)
    }

    private static func inferredKVHeads(qProjection: Linear, kProjection: Linear) -> Int? {
        let queryOutputDimensions = qProjection.shape.0
        let keyOutputDimensions = kProjection.shape.0
        guard queryOutputDimensions > 0, keyOutputDimensions > 0 else { return nil }

        let ratio = max(1, queryOutputDimensions / keyOutputDimensions)
        let commonHeadCounts = [1, 2, 4, 8, 16, 32, 64, 128]
        return commonHeadCounts.first { candidate in
            keyOutputDimensions % candidate == 0
                && queryOutputDimensions % (candidate * ratio) == 0
        }
    }
}

private func applyReflectedRotary(
    _ rope: any RoPELayer,
    to x: MLXArray,
    cache: (any KVCache)?
) -> MLXArray {
    if let batchCache = cache as? BatchPositionedKVCache {
        return rope(x, offset: batchCache.batchOffset)
    }
    return rope(x, offset: cache?.offset ?? 0)
}

private extension Module {
    func childModule(_ key: String) -> Module? {
        children()[unwrapping: key]
    }

    func childModuleArray(_ key: String) -> [Module]? {
        guard let item = children()[key] else { return nil }
        switch item {
        case .array(let values):
            return values.compactMap { value in
                if case .value(let module) = value {
                    return module
                }
                return nil
            }
        default:
            return nil
        }
    }
}
