import Foundation

nonisolated struct ModelDistributedCompatibility: Sendable {
    enum ArchitectureSupport: Sendable {
        case candidate
        case unsupported(reason: String)
        case unknown(reason: String)
    }

    enum ExpertStreamingSupport: Sendable, Equatable {
        case notRequired
        case certified(revision: String)
        case unsupported(reason: String)
    }

    var modelID: String
    var metadata: ModelConfigMetadata?
    var architectureSupport: ArchitectureSupport
    var adaptersAvailable: Bool
    var referenceForkHasAdapter: Bool
    var expertStreamingSupport: ExpertStreamingSupport = .notRequired

    var canRunDistributed: Bool {
        if case .candidate = architectureSupport {
            return adaptersAvailable
        }
        return false
    }

    var issue: String? {
        switch architectureSupport {
        case .candidate where !adaptersAvailable:
            if referenceForkHasAdapter {
                return "The model architecture is pipeline-shardable, but this build is linked against upstream MLXLLM instead of the distributed MLXLLM fork."
            }
            return "The model architecture is pipeline-shardable, but no distributed adapter is registered in this build."
        case .candidate:
            return nil
        case .unsupported(let reason), .unknown(let reason):
            return reason
        }
    }

    var canStreamExperts: Bool {
        if case .certified = expertStreamingSupport {
            return true
        }
        return false
    }
}

nonisolated struct ModelConfigMetadata: Decodable, Sendable {
    var modelType: String?
    var topLevelModelType: String?
    var textModelType: String?
    var architectures: [String]?
    var hiddenLayers: Int?
    var hiddenSize: Int?
    var isEncoderDecoder: Bool?
    var hasTextConfig: Bool
    var hasVisionConfig: Bool
    var hasMixtureOfExpertsConfig: Bool

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case architectures
        case hiddenLayers = "num_hidden_layers"
        case hiddenSize = "hidden_size"
        case textConfig = "text_config"
        case visionConfig = "vision_config"
        case isEncoderDecoder = "is_encoder_decoder"
        case numLocalExperts = "num_local_experts"
        case numExperts = "num_experts"
        case moeNumExperts = "moe_num_experts"
        case nRoutedExperts = "n_routed_experts"
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let textConfig = try? container.nestedContainer(keyedBy: CodingKeys.self, forKey: .textConfig)

        topLevelModelType = try container.decodeIfPresent(String.self, forKey: .modelType)
        textModelType = try textConfig?.decodeIfPresent(String.self, forKey: .modelType)
        modelType = topLevelModelType ?? textModelType
        architectures = try container.decodeIfPresent([String].self, forKey: .architectures)
            ?? textConfig?.decodeIfPresent([String].self, forKey: .architectures)
        hiddenLayers = try container.decodeIfPresent(Int.self, forKey: .hiddenLayers)
            ?? textConfig?.decodeIfPresent(Int.self, forKey: .hiddenLayers)
        hiddenSize = try container.decodeIfPresent(Int.self, forKey: .hiddenSize)
            ?? textConfig?.decodeIfPresent(Int.self, forKey: .hiddenSize)
        isEncoderDecoder = try container.decodeIfPresent(Bool.self, forKey: .isEncoderDecoder)
            ?? textConfig?.decodeIfPresent(Bool.self, forKey: .isEncoderDecoder)
        hasTextConfig = container.contains(.textConfig)
        hasVisionConfig = container.contains(.visionConfig)
        hasMixtureOfExpertsConfig = Self.hasExpertCount(in: container) || Self.hasExpertCount(in: textConfig)
    }

    private static func hasExpertCount(in container: KeyedDecodingContainer<CodingKeys>?) -> Bool {
        guard let container else { return false }
        return (try? container.decodeIfPresent(Int.self, forKey: .numLocalExperts)) != nil
            || (try? container.decodeIfPresent(Int.self, forKey: .numExperts)) != nil
            || (try? container.decodeIfPresent(Int.self, forKey: .moeNumExperts)) != nil
            || (try? container.decodeIfPresent(Int.self, forKey: .nRoutedExperts)) != nil
    }
}

enum ModelDistributedCompatibilityResolver {
    static var adaptersAvailable: Bool {
        !DistributedModelAdapterRegistry.availableModelTypes.isEmpty
    }

    static var adapterStatus: String {
        if adaptersAvailable {
            return "Distributed adapters are available for: \(DistributedModelAdapterRegistry.availableModelTypes.sorted().joined(separator: ", "))"
        }
        return DistributedModelAdapterRegistry.missingAdapterReason
    }

    private static let modelTypeSpecificBlockers: [String: String] = [
        "mimo": "MiMo uses multi-token prediction layers that are not implemented in the pipeline protocol.",
    ]

    static func evaluate(modelID: String) async -> ModelDistributedCompatibility {
        do {
            let metadata = try await Task.detached {
                try await ModelConfigMetadataLoader.load(modelID: modelID)
            }.value
            return evaluate(modelID: modelID, metadata: metadata)
        } catch {
            return ModelDistributedCompatibility(
                modelID: modelID,
                metadata: nil,
                architectureSupport: .unknown(reason: "Could not read model metadata: \(error.localizedDescription)"),
                adaptersAvailable: false,
                referenceForkHasAdapter: false,
                expertStreamingSupport: .unsupported(
                    reason: "Checkpoint metadata could not be loaded."
                )
            )
        }
    }

    static func evaluate(modelID: String, metadata: ModelConfigMetadata) -> ModelDistributedCompatibility {
        let normalizedType = normalize(modelType: metadata.modelType)
        let adapterModelType = normalizedType ?? inferModelTypeFromArchitecture(
            metadata.architectures?.first,
            candidates: DistributedModelAdapterRegistry.knownModelTypes
        )
        let support = classify(metadata: metadata, normalizedType: normalizedType)

        return ModelDistributedCompatibility(
            modelID: modelID,
            metadata: metadata,
            architectureSupport: support,
            adaptersAvailable: DistributedModelAdapterRegistry.hasAdapter(for: adapterModelType),
            referenceForkHasAdapter: DistributedModelAdapterRegistry.referenceForkHasAdapter(for: adapterModelType),
            expertStreamingSupport: expertStreamingSupport(
                modelID: modelID,
                metadata: metadata
            )
        )
    }

    private static func expertStreamingSupport(
        modelID: String,
        metadata: ModelConfigMetadata
    ) -> ModelDistributedCompatibility.ExpertStreamingSupport {
        if modelID == Qwen36ExpertLayoutAdapter.repository {
            guard normalize(modelType: metadata.modelType) == "qwen3_5_moe" else {
                return .unsupported(reason: "The Qwen3.6 checkpoint architecture does not match its certified profile.")
            }
            return .certified(revision: Qwen36ExpertLayoutAdapter.revision)
        }
        if metadata.hasMixtureOfExpertsConfig {
            return .unsupported(
                reason: "This mixture-of-experts checkpoint has no streaming layout adapter."
            )
        }
        return .notRequired
    }

    static func normalize(modelType: String?) -> String? {
        modelType?.lowercased().replacingOccurrences(of: "-", with: "_")
    }

    private static func classify(
        metadata: ModelConfigMetadata,
        normalizedType: String?
    ) -> ModelDistributedCompatibility.ArchitectureSupport {
        if let normalizedType, DistributedModelAdapterRegistry.availableModelTypes.contains(normalizedType) {
            return .candidate
        }

        if metadata.hasVisionConfig {
            return .unsupported(reason: "Vision-language configs need the text submodel selected before pipeline sharding.")
        }

        if metadata.isEncoderDecoder == true {
            return .unsupported(reason: "Encoder-decoder models are not implemented in the pipeline protocol.")
        }

        if let normalizedType, let reason = modelTypeSpecificBlockers[normalizedType] {
            return .unsupported(reason: reason)
        }

        if let normalizedType, DistributedModelAdapterRegistry.knownModelTypes.contains(normalizedType) {
            return .candidate
        }

        if metadata.hasMixtureOfExpertsConfig {
            return .unsupported(reason: "Mixture-of-experts models are not implemented in the pipeline protocol.")
        }

        if let architecture = metadata.architectures?.first {
            return classifyArchitectureName(architecture)
        }

        return .unknown(reason: "Model config does not include model_type or architectures metadata.")
    }

    private static func classifyArchitectureName(_ architecture: String) -> ModelDistributedCompatibility.ArchitectureSupport {
        if isCausalLMArchitecture(architecture) {
            return .candidate
        }
        return .unknown(reason: "No distributed adapter is registered for architecture \(architecture).")
    }

    private static func isCausalLMArchitecture(_ architecture: String) -> Bool {
        let normalized = normalizeArchitecture(architecture)
        return normalized.hasSuffix("forcausallm") || normalized.hasSuffix("causallm")
    }

    private static func inferModelTypeFromArchitecture(_ architecture: String?, candidates: Set<String>) -> String? {
        guard let architecture else { return nil }
        let normalized = normalizeArchitecture(architecture)
        return candidates.first { normalized.contains($0.replacingOccurrences(of: "_", with: "")) }
    }

    private static func normalizeArchitecture(_ architecture: String) -> String {
        architecture.lowercased().filter(\.isLetter)
    }
}

enum ModelConfigMetadataLoader {
    enum LoaderError: Error, LocalizedError {
        case invalidModelID
        case invalidResponse
        case missingConfig

        var errorDescription: String? {
            switch self {
            case .invalidModelID: "Invalid model ID"
            case .invalidResponse: "Invalid Hugging Face response"
            case .missingConfig: "Missing config.json"
            }
        }
    }

    static func load(modelID: String) async throws -> ModelConfigMetadata {
        if let localURL = URL(string: modelID), localURL.isFileURL {
            return try loadLocalConfig(from: localURL)
        }

        if FileManager.default.fileExists(atPath: modelID) {
            return try loadLocalConfig(from: URL(fileURLWithPath: modelID))
        }

        let snapshotDir = SnapshotCache.snapshotDirectory(repo: modelID, revision: "main")
        let cachedConfig = snapshotDir.appendingPathComponent("config.json")
        if FileManager.default.fileExists(atPath: cachedConfig.path) {
            return try loadLocalConfig(from: snapshotDir)
        }

        let escapedModelID = modelID.split(separator: "/").map(String.init).map {
            $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? $0
        }.joined(separator: "/")
        guard let url = URL(string: "https://huggingface.co/\(escapedModelID)/resolve/main/config.json") else {
            throw LoaderError.invalidModelID
        }

        let (data, response) = try await URLSession.shared.data(from: url)
        guard let http = response as? HTTPURLResponse else {
            throw LoaderError.invalidResponse
        }
        guard 200..<300 ~= http.statusCode else {
            throw LoaderError.missingConfig
        }
        return try JSONDecoder().decode(ModelConfigMetadata.self, from: data)
    }

    private static func loadLocalConfig(from folder: URL) throws -> ModelConfigMetadata {
        let configURL = folder.appendingPathComponent("config.json")
        let data = try Data(contentsOf: configURL)
        return try JSONDecoder().decode(ModelConfigMetadata.self, from: data)
    }
}
