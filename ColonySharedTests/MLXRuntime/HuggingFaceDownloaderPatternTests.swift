import Testing
@testable import ColonyMac

struct HuggingFaceDownloaderPatternTests {
    @Test func safetensorSuffixPatternMatchesNestedWeightFilesOnly() {
        #expect(globMatches("*.safetensors", "model-00001-of-00004.safetensors"))
        #expect(globMatches("*.safetensors", "subfolder/model.safetensors"))
        #expect(!globMatches("*.safetensors", "model.safetensors.index.json"))
        #expect(!globMatches("*.safetensors", "tokenizer.json"))
    }

    @Test func wildcardPrefixAndSuffixPatternsMatchExpectedSnapshotPaths() {
        #expect(globMatches("tokenizer*", "tokenizer.json"))
        #expect(globMatches("tokenizer*", "tokenizer_config.json"))
        #expect(!globMatches("tokenizer*", "configs/tokenizer.json"))

        #expect(globMatches("*config.json", "generation_config.json"))
        #expect(globMatches("*config.json", "tokenizer_config.json"))
        #expect(!globMatches("*config.json", "config.json.backup"))
    }

    @Test func containsPatternRequiresNeedleInsidePath() {
        #expect(globMatches("*model*", "onnx/model.onnx"))
        #expect(globMatches("*model*", "model-00001-of-00004.safetensors"))
        #expect(!globMatches("*model*", "tokenizer.json"))
    }

    @Test func exactPatternDoesNotBehaveLikeSubstringMatch() {
        #expect(globMatches("config.json", "config.json"))
        #expect(!globMatches("config.json", "generation_config.json"))
        #expect(!globMatches("config.json", "nested/config.json"))
    }
}
