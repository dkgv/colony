import Foundation
import MLXLMCommon
import Testing
@testable import ColonyMac

struct Qwen36ExpertLayoutAdapterTests {
    @Test func classifiesPrefixedQwenTensorNames() {
        let adapter = Qwen36ExpertLayoutAdapter()

        #expect(adapter.classify(
            tensorName: "language_model.model.embed_tokens.weight"
        ) == .rankZeroResident)
        #expect(adapter.classify(
            tensorName: "language_model.model.layers.17.self_attn.q_proj.weight"
        ) == .layerResident(layer: 17))
        #expect(adapter.classify(
            tensorName: "language_model.model.layers.17.mlp.switch_mlp.up_proj.scales"
        ) == .stackedExperts(layer: 17, component: .upScales))
        #expect(adapter.classify(
            tensorName: "language_model.model.norm.weight"
        ) == .tailResident)
        #expect(adapter.classify(
            tensorName: "language_model.lm_head.weight"
        ) == .tailResident)
    }

    @Test func classifiesRawCheckpointTailAndEmbedNames() {
        let adapter = Qwen36ExpertLayoutAdapter()

        // Catalogs see on-disk names before sanitize remaps model.language_model →
        // language_model.model. Missing these left norm unstaged and the tail
        // argmax stuck on vocab id 0 ("!").
        #expect(adapter.classify(
            tensorName: "model.language_model.norm.weight"
        ) == .tailResident)
        #expect(adapter.classify(
            tensorName: "model.language_model.embed_tokens.weight"
        ) == .rankZeroResident)
        #expect(adapter.classify(
            tensorName: "model.language_model.lm_head.weight"
        ) == .tailResident)
        #expect(adapter.classify(
            tensorName: "model.language_model.layers.3.input_layernorm.weight"
        ) == .layerResident(layer: 3))
        #expect(adapter.classify(
            tensorName: "model.language_model.layers.3.input_layernorm.weight"
        ) != .tailResident)
    }

    @Test func expandsStackedExpertsIntoStageLocalRanges() throws {
        let record = TensorRecord(
            name: "language_model.model.layers.1.mlp.switch_mlp.gate_proj.weight",
            sourceFile: "model.safetensors",
            dtype: .uint8,
            shape: [256, 4],
            absoluteOffset: 100,
            byteCount: 1024
        )
        let catalog = SafeTensorCatalog(
            sourceFile: record.sourceFile,
            fileSize: 4096,
            headerLength: 64,
            metadata: [:],
            tensors: [record.name: record]
        )

        let plan = try WeightResidencyPlanner.makePlan(
            catalogs: [catalog],
            shards: [
                ShardPlan(
                    rank: 0,
                    deviceID: DeviceID("mac"),
                    layers: LayerRange(start: 0, endExclusive: 1)
                ),
                ShardPlan(
                    rank: 1,
                    deviceID: DeviceID("ipad"),
                    layers: LayerRange(start: 1, endExclusive: 40)
                ),
            ],
            adapter: Qwen36ExpertLayoutAdapter()
        )

        #expect(plan[0].experts.isEmpty)
        #expect(plan[1].experts.count == 256)
        let key = ExpertKey(
            modelRevision: Qwen36ExpertLayoutAdapter.revision,
            layer: 1,
            expert: 7
        )
        #expect(plan[1].experts[key]?[.gateWeight]?.offset == 128)
        #expect(plan[1].experts[key]?[.gateWeight]?.length == 4)
    }

    @Test func sparseLoaderFilterUsesSanitizedQwenPrefixes() {
        let shard = ShardSpec(startLayer: 10, endLayer: 20, deviceRank: 1, worldSize: 2)
        let filter = SparseCheckpointModelLoader.keyFilter(
            shard: shard,
            tieWordEmbeddings: false
        )

        #expect(filter("language_model.model.layers.9.self_attn.q_proj.weight") == false)
        #expect(filter("language_model.model.layers.10.self_attn.q_proj.weight"))
        #expect(filter("language_model.model.layers.19.mlp.switch_mlp.up_proj.weight"))
        #expect(filter("language_model.model.layers.20.self_attn.q_proj.weight") == false)
        #expect(filter("language_model.model.embed_tokens.weight") == false)
        #expect(filter("language_model.model.norm.weight"))
        #expect(filter("language_model.lm_head.weight"))
    }
}
