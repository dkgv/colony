import Foundation
import Testing
@testable import ColonyMac

struct ModelDistributedCompatibilityTests {
    @Test func qwen2AdapterRegistryMarksRunnableModels() throws {
        let metadata = try decodeMetadata("""
        {
          "model_type": "qwen2",
          "architectures": ["Qwen2ForCausalLM"],
          "num_hidden_layers": 32
        }
        """)

        let compatibility = ModelDistributedCompatibilityResolver.evaluate(
            modelID: "Qwen/Qwen2",
            metadata: metadata
        )

        #expect(compatibility.canRunDistributed == true)
        #expect(compatibility.issue == nil)
    }

    @Test func causalLMArchitectureStillNeedsARegisteredAdapter() throws {
        let metadata = try decodeMetadata("""
        {
          "model_type": "unsupported_causal",
          "architectures": ["UnsupportedCausalForCausalLM"],
          "num_hidden_layers": 32
        }
        """)

        let compatibility = ModelDistributedCompatibilityResolver.evaluate(
            modelID: "example/UnsupportedCausal",
            metadata: metadata
        )

        #expect(compatibility.canRunDistributed == false)
        #expect(compatibility.issue == "The model architecture is pipeline-shardable, but no distributed adapter is registered in this build.")
    }

    @Test func localAdapterRegistryStillGatesRunnableModels() throws {
        let metadata = try decodeMetadata("""
        {
          "model_type": "llama",
          "architectures": ["LlamaForCausalLM"],
          "num_hidden_layers": 32
        }
        """)

        let compatibility = ModelDistributedCompatibilityResolver.evaluate(
            modelID: "meta-llama/Llama",
            metadata: metadata
        )

        #expect(compatibility.canRunDistributed == true)
        #expect(compatibility.issue == nil)
    }

    @Test func visionLanguageWrapperIsUnsupportedEvenWithTextConfig() throws {
        let metadata = try decodeMetadata("""
        {
          "model_type": "gemma3",
          "architectures": ["Gemma3ForConditionalGeneration"],
          "vision_config": {},
          "text_config": {
            "model_type": "gemma3_text",
            "architectures": ["Gemma3ForCausalLM"],
            "num_hidden_layers": 26
          }
        }
        """)

        let compatibility = ModelDistributedCompatibilityResolver.evaluate(
            modelID: "google/gemma-3-vl",
            metadata: metadata
        )

        #expect(compatibility.canRunDistributed == false)
        #expect(compatibility.issue == "Vision-language configs need the text submodel selected before pipeline sharding.")
    }

    @Test func mixtureOfExpertsConfigIsUnsupportedByCapability() throws {
        let metadata = try decodeMetadata("""
        {
          "model_type": "phimoe",
          "architectures": ["PhiMoEForCausalLM"],
          "num_local_experts": 16,
          "num_hidden_layers": 32
        }
        """)

        let compatibility = ModelDistributedCompatibilityResolver.evaluate(
            modelID: "microsoft/PhiMoE",
            metadata: metadata
        )

        #expect(compatibility.canRunDistributed == false)
        #expect(compatibility.issue == "Mixture-of-experts models are not implemented in the pipeline protocol.")
    }

    @Test func pinnedQwen36CheckpointHasCertifiedExpertStreaming() throws {
        let metadata = try decodeMetadata("""
        {
          "model_type": "qwen3_5_moe",
          "architectures": ["Qwen3_5MoeForCausalLM"],
          "num_experts": 256,
          "num_hidden_layers": 40
        }
        """)

        let compatibility = ModelDistributedCompatibilityResolver.evaluate(
            modelID: Qwen36ExpertLayoutAdapter.repository,
            metadata: metadata
        )

        #expect(compatibility.canRunDistributed)
        #expect(compatibility.canStreamExperts)
        #expect(compatibility.expertStreamingSupport == .certified(
            revision: Qwen36ExpertLayoutAdapter.revision
        ))
    }

    private func decodeMetadata(_ json: String) throws -> ModelConfigMetadata {
        try JSONDecoder().decode(ModelConfigMetadata.self, from: Data(json.utf8))
    }
}
