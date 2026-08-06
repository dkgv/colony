import Foundation
import MLXLMCommon
import Testing
@testable import ColonyMac

struct SparseCheckpointModelLoaderTests {
    @Test func keyFilterKeepsOnlyTheShardsLayers() {
        let filter = SparseCheckpointModelLoader.keyFilter(
            shard: ShardSpec(startLayer: 20, endLayer: 40, deviceRank: 1, worldSize: 2),
            tieWordEmbeddings: false
        )

        #expect(!filter("model.layers.19.self_attn.q_proj.weight"))
        #expect(filter("model.layers.20.self_attn.q_proj.weight"))
        #expect(filter("model.layers.39.self_attn.q_proj.weight"))
        #expect(!filter("language_model.model.embed_tokens.weight"))
        #expect(filter("language_model.model.norm.weight"))
    }

    @Test func keyFilterGivesTheCoordinatorEmbeddingsAndNotTheTail() {
        let filter = SparseCheckpointModelLoader.keyFilter(
            shard: ShardSpec(startLayer: 0, endLayer: 20, deviceRank: 0, worldSize: 2),
            tieWordEmbeddings: false
        )

        #expect(filter("model.layers.0.self_attn.q_proj.weight"))
        #expect(!filter("model.layers.20.self_attn.q_proj.weight"))
        #expect(filter("language_model.model.embed_tokens.weight"))
        #expect(!filter("language_model.model.norm.weight"))
        #expect(!filter("language_model.lm_head.weight"))
    }
}
