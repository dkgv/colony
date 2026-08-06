import Foundation
import MLX
import MLXLMCommon
import MLXLLM
import MLXNN
import Tokenizers

struct SparseCheckpointModelLoader {
    /// Loads a Qwen3.6 shard with its experts streamed rather than resident.
    ///
    /// - Parameter expertCacheBudgetBytes: Bytes of expert slices the shard may
    ///   retain between forward passes. Nil keeps the experts resident, which
    ///   only fits when the shard's whole stack does.
    func loadQwen36(
        directory: URL,
        shard: ShardSpec,
        expertCacheBudgetBytes: UInt64? = nil
    ) async throws -> ModelContext {
        let configURL = directory.appendingPathComponent("config.json")
        let configData = try Data(contentsOf: configURL)
        let baseConfig = try JSONDecoder().decode(BaseConfiguration.self, from: configData)
        guard baseConfig.modelType == "qwen3_5_moe" else {
            throw SparseCheckpointModelLoaderError.unsupportedModelType(baseConfig.modelType)
        }

        let model = try await LLMModelFactory.shared.typeRegistry.createModel(
            configuration: configData,
            modelType: baseConfig.modelType
        )
        try loadWeights(
            modelDirectory: directory,
            model: model,
            perLayerQuantization: baseConfig.perLayerQuantization,
            keyFilter: Self.keyFilter(
                shard: shard,
                tieWordEmbeddings: baseConfig.tieWordEmbeddings ?? false
            ),
            skipEval: true
        )

        if let expertCacheBudgetBytes {
            try Self.streamExperts(
                in: model,
                directory: directory,
                shard: shard,
                cacheBudgetBytes: expertCacheBudgetBytes
            )
        }

        let tokenizer = try await HuggingFaceTokenizerLoader().load(from: directory)
        let configuration = ModelConfiguration(directory: directory)
        return ModelContext(
            configuration: configuration,
            model: model,
            processor: SparseCheckpointTextProcessor(tokenizer: tokenizer),
            tokenizer: tokenizer
        )
    }

    /// Points every MoE block in `shard` at a provider that reads its experts
    /// off the staged checkpoint, and drops the resident stacks.
    ///
    /// This runs before any evaluation. The expert parameters `loadWeights`
    /// assigned are still lazy at this point, so replacing them is what keeps
    /// them from ever reaching memory.
    static func streamExperts(
        in model: BaseLanguageModel,
        directory: URL,
        shard: ShardSpec,
        cacheBudgetBytes: UInt64
    ) throws {
        let blocks = expertBlocks(in: model)
        guard !blocks.isEmpty else {
            throw SparseCheckpointModelLoaderError.noExpertBlocks
        }

        let provider = try SparseExpertWeightProvider(
            directory: directory,
            catalogs: try stagedCatalogs(in: directory),
            identity: CheckpointIdentity(
                repository: Qwen36ExpertLayoutAdapter.repository,
                revision: Qwen36ExpertLayoutAdapter.revision
            ),
            ownedLayers: Array(shard.startLayer ..< shard.endLayer),
            cacheBudgetBytes: cacheBudgetBytes
        )
        try provider.preflight()

        for (path, block) in blocks {
            block.enableExpertStreaming(provider: provider, path: path)
        }
        print(
            "[SparseCheckpointModelLoader] streaming experts for \(blocks.count) layers "
                + "(cache budget \(cacheBudgetBytes / (1024 * 1024)) MB)")
    }

    /// The `switch_mlp` blocks this shard owns, paired with the module paths
    /// that also name their checkpoint tensors.
    static func expertBlocks(in model: BaseLanguageModel) -> [(String, SwitchGLU)] {
        model.namedModules().compactMap { path, module in
            guard let block = module as? SwitchGLU,
                Qwen36ExpertLayoutAdapter.layerNumber(in: path) != nil
            else {
                return nil
            }
            return (path, block)
        }
    }

    /// Headers for the safetensor files this shard actually staged. Files named
    /// by the index but never fetched are skipped — a shard only stages the
    /// ones its own layers live in.
    static func stagedCatalogs(in directory: URL) throws -> [SafeTensorCatalog] {
        let contents = try FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.fileSizeKey]
        )
        return try contents
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
            .map { try SafeTensorCatalog.read(from: $0) }
    }

    static func keyFilter(
        shard: ShardSpec,
        tieWordEmbeddings: Bool
    ) -> (String) -> Bool {
        let keepEmbed = shard.ownsEmbed || (shard.ownsLMHead && tieWordEmbeddings)
        return { key in
            if let layer = Qwen36ExpertLayoutAdapter.layerNumber(in: key) {
                return layer >= shard.startLayer && layer < shard.endLayer
            }
            // Match weight/scales/biases for embed, final norm, and lm_head.
            // The permissive `return true` below must not let the other rank
            // pull in a half-quantized copy of these globals from sparse holes.
            if key.contains("embed_tokens.") {
                return keepEmbed
            }
            if !key.contains(".layers."),
               key.contains(".norm.") || key.hasSuffix(".norm") || key == "model.norm"
            {
                return shard.ownsLMHead
            }
            if key.contains("lm_head.") || key.hasPrefix("lm_head.") {
                return shard.ownsLMHead && !tieWordEmbeddings
            }
            return true
        }
    }
}

private struct SparseCheckpointTextProcessor: UserInputProcessor {
    let tokenizer: any MLXLMCommon.Tokenizer

    func prepare(input: UserInput) async throws -> LMInput {
        let tokens: [Int]
        switch input.prompt {
        case .messages(let messages):
            do {
                tokens = try tokenizer.applyChatTemplate(
                    messages: messages,
                    tools: input.tools,
                    additionalContext: input.additionalContext
                )
            } catch MLXLMCommon.TokenizerError.missingChatTemplate {
                let text = messages.compactMap { $0["content"] as? String }
                    .joined(separator: "\n\n")
                tokens = tokenizer.encode(text: text)
            }
        case .text(let text):
            tokens = tokenizer.encode(text: text)
        case .chat:
            tokens = tokenizer.encode(text: input.prompt.description)
        }
        return LMInput(tokens: MLXArray(tokens))
    }
}

nonisolated enum SparseCheckpointModelLoaderError: Error, LocalizedError, Equatable {
    case unsupportedModelType(String)
    case noExpertBlocks

    var errorDescription: String? {
        switch self {
        case .unsupportedModelType(let type):
            "Sparse checkpoint loading is not registered for model type \(type)."
        case .noExpertBlocks:
            "This shard exposes no MoE blocks to stream experts into."
        }
    }
}
