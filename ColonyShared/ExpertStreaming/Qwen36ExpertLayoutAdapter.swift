import Foundation

nonisolated struct Qwen36ExpertLayoutAdapter: ExpertLayoutAdapter {
    static let repository = "mlx-community/Qwen3.6-35B-A3B-4bit"
    static let revision = "38740b847e4cb78f352aba30aa41c76e08e6eb46"

    var executionProfile: StreamingExecutionProfile

    init(layerStorage: [LayerStorageProfile]? = nil) {
        let fallbackLayer = LayerStorageProfile(
            residentBytes: 0,
            expertBytes: 0,
            minimumCacheBytes: 0,
            stateBytes: 0,
            computeUnits: 1
        )
        executionProfile = StreamingExecutionProfile(
            planning: StreamingModelPlanningProfile(
                identity: CheckpointIdentity(
                    repository: Self.repository,
                    revision: Self.revision
                ),
                protocolVersion: 1,
                contextLength: 4096,
                prefillChunkSize: 32,
                rankZeroResidentBytes: 0,
                tailResidentBytes: 0,
                activationBytesPerToken: 4096,
                safetyReserveBytes: 512 * 1024 * 1024,
                layers: layerStorage ?? Array(repeating: fallbackLayer, count: 40),
                requiredFirstStageEndLayer: 0,
                expertCount: 256,
                expertsPerToken: 8
            ),
            expertCount: 256,
            topK: 8,
            quantizationBits: 4,
            quantizationGroupSize: 64,
            maximumConcurrentReads: 2
        )
    }

    static func profiled(catalogs: [SafeTensorCatalog]) throws -> Qwen36ExpertLayoutAdapter {
        var resident = Array(repeating: UInt64(0), count: 40)
        var experts = Array(repeating: UInt64(0), count: 40)
        var rankZeroBytes: UInt64 = 0
        var tailBytes: UInt64 = 0
        let classifier = Qwen36ExpertLayoutAdapter()

        for record in catalogs.flatMap({ $0.tensors.values }) {
            switch classifier.classify(tensorName: record.name) {
            case .layerResident(let layer) where resident.indices.contains(layer):
                resident[layer] += record.byteCount
            case .stackedExperts(let layer, _) where experts.indices.contains(layer):
                experts[layer] += record.byteCount
            case .rankZeroResident:
                rankZeroBytes += record.byteCount
            case .tailResident:
                tailBytes += record.byteCount
            default:
                continue
            }
        }

        guard experts.allSatisfy({ $0 > 0 }) else {
            throw Qwen36ProfileError.missingExpertTensors
        }
        let layers = (0..<40).map { layer in
            let perExpert = experts[layer] / 256
            return LayerStorageProfile(
                residentBytes: resident[layer],
                expertBytes: experts[layer],
                minimumCacheBytes: perExpert * 8,
                stateBytes: stateBytes(layer: layer),
                computeUnits: (layer + 1).isMultiple(of: 4) ? 1.2 : 1
            )
        }
        var adapter = Qwen36ExpertLayoutAdapter(layerStorage: layers)
        adapter.executionProfile.planning.rankZeroResidentBytes = rankZeroBytes
        adapter.executionProfile.planning.tailResidentBytes = tailBytes
        return adapter
    }

    func classify(tensorName: String) -> TensorRole {
        guard let layer = Self.layerNumber(in: tensorName) else {
            if Self.isEmbedding(tensorName) {
                return .rankZeroResident
            }
            if Self.isTailTensor(tensorName) {
                return .tailResident
            }
            return .ignored
        }

        if let component = Self.expertComponent(in: tensorName) {
            return .stackedExperts(layer: layer, component: component)
        }
        return .layerResident(layer: layer)
    }

    static func layerNumber(in name: String) -> Int? {
        let marker = ".layers."
        guard let markerRange = name.range(of: marker) else { return nil }
        let suffix = name[markerRange.upperBound...]
        let digits = suffix.prefix(while: \.isNumber)
        guard !digits.isEmpty else { return nil }
        return Int(digits)
    }

    private static func expertComponent(in name: String) -> ExpertComponent? {
        guard name.contains(".mlp.switch_mlp.") else { return nil }
        let suffixes: [(String, ExpertComponent)] = [
            (".gate_proj.weight", .gateWeight),
            (".gate_proj.scales", .gateScales),
            (".gate_proj.biases", .gateBiases),
            (".up_proj.weight", .upWeight),
            (".up_proj.scales", .upScales),
            (".up_proj.biases", .upBiases),
            (".down_proj.weight", .downWeight),
            (".down_proj.scales", .downScales),
            (".down_proj.biases", .downBiases),
        ]
        return suffixes.first(where: { name.hasSuffix($0.0) })?.1
    }

    private static func isEmbedding(_ name: String) -> Bool {
        // Raw checkpoints use `model.language_model.embed_tokens.*`; sanitized
        // names use `language_model.model.embed_tokens.*`. Scales/biases must
        // stage with the weight or a 4-bit embed is silently incomplete.
        !name.contains(".layers.")
            && (name.contains("embed_tokens.")
                || name == "model.embed_tokens.weight")
    }

    private static func isTailTensor(_ name: String) -> Bool {
        if name.hasPrefix("lm_head.")
            || name.hasSuffix(".lm_head.weight")
            || name.hasSuffix(".lm_head.scales")
            || name.hasSuffix(".lm_head.biases")
            || name == "lm_head.weight"
        {
            return true
        }
        // Final RMSNorm only — never per-layer `...layers.N.*.norm.*`.
        // Raw HF/MLX names are `model.language_model.norm.weight`; the older
        // `.model.norm.weight` check misses that and left the tensor unstaged.
        // Sparse holes then load as zeros, argmax collapses to vocab id 0 (`!`).
        guard !name.contains(".layers.") else { return false }
        return name.hasSuffix(".norm.weight")
            || name.hasSuffix(".norm.scales")
            || name.hasSuffix(".norm.biases")
            || name == "model.norm.weight"
    }

    private static func stateBytes(layer: Int) -> UInt64 {
        if (layer + 1).isMultiple(of: 4) {
            // FP16 K and V: context * 2 KV heads * 256 head width * two tensors.
            return UInt64(4096 * 2 * 256 * 2 * 2)
        }
        // FP32 recurrent matrix plus the short convolution state.
        let recurrent: UInt64 = 32 * 128 * 128 * 4
        let convolutionWidth: UInt64 = 16 * 128 + 32 * 128
        let convolution = convolutionWidth * 3 * 4
        return recurrent + convolution
    }
}

nonisolated enum Qwen36ProfileError: Error, LocalizedError, Equatable {
    case missingExpertTensors

    var errorDescription: String? {
        "The checkpoint catalog does not contain stacked experts for every Qwen3.6 layer."
    }
}
