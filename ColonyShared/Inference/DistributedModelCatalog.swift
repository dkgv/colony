import Foundation

struct DistributedModelCatalogEntry: Hashable, Identifiable, Sendable {
    var id: String { modelID }

    var modelID: String
    var displayName: String
    var family: DistributedModelFamily
    var source: DistributedModelSource
}

enum DistributedModelSource: String, Hashable, Sendable {
    case bundled
}

enum DistributedModelFamily: String, Hashable, Sendable {
    case llama
    case qwen2
    case qwen3
    case qwen35 = "qwen3_5"
    case qwen35MoE = "qwen3_5_moe"

    var hasAdapterInCurrentBuild: Bool {
        DistributedModelAdapterRegistry.hasAdapter(for: rawValue)
    }

}

enum DistributedModelCatalog {
    static let entries: [DistributedModelCatalogEntry] = bundledEntries
        .filter { $0.family.hasAdapterInCurrentBuild }

    private static let bundledEntries: [DistributedModelCatalogEntry] = [
        .bundled(
            "mlx-community/Llama-3.2-1B-Instruct-4bit",
            family: .llama,
            displayName: "Llama 3.2 1B Instruct 4-bit"
        ),
        .bundled(
            "mlx-community/Llama-3.2-3B-Instruct-4bit",
            family: .llama,
            displayName: "Llama 3.2 3B Instruct 4-bit"
        ),
        .bundled(
            "mlx-community/Llama-3.1-8B-Instruct-4bit",
            family: .llama,
            displayName: "Llama 3.1 8B Instruct 4-bit"
        ),
        .bundled(
            "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
            family: .qwen2,
            displayName: "Qwen2.5 0.5B Instruct 4-bit"
        ),
        .bundled(
            "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
            family: .qwen2,
            displayName: "Qwen2.5 1.5B Instruct 4-bit"
        ),
        .bundled(
            "mlx-community/Qwen2.5-3B-Instruct-4bit",
            family: .qwen2,
            displayName: "Qwen2.5 3B Instruct 4-bit"
        ),
        .bundled(
            "Qwen/Qwen3-4B-MLX-4bit",
            family: .qwen3,
            displayName: "Qwen3 4B MLX 4-bit"
        ),
        .bundled(
            "Qwen/Qwen3-8B-MLX-4bit",
            family: .qwen3,
            displayName: "Qwen3 8B MLX 4-bit"
        ),
        .bundled(
            "Qwen/Qwen3-14B-MLX-4bit",
            family: .qwen3,
            displayName: "Qwen3 14B MLX 4-bit"
        ),
        .bundled(
            "Qwen/Qwen3-32B-MLX-4bit",
            family: .qwen3,
            displayName: "Qwen3 32B MLX 4-bit"
        ),
        .bundled(
            "mlx-community/Qwen3.5-0.8B-MLX-4bit",
            family: .qwen35,
            displayName: "Qwen3.5 0.8B MLX 4-bit"
        ),
        .bundled(
            "mlx-community/Qwen3.5-2B-MLX-4bit",
            family: .qwen35,
            displayName: "Qwen3.5 2B MLX 4-bit"
        ),
        .bundled(
            "mlx-community/Qwen3.5-4B-MLX-4bit",
            family: .qwen35,
            displayName: "Qwen3.5 4B MLX 4-bit"
        ),
        .bundled(
            "mlx-community/Qwen3.5-9B-MLX-4bit",
            family: .qwen35,
            displayName: "Qwen3.5 9B MLX 4-bit"
        ),
        .bundled(
            "mlx-community/Qwen3.5-27B-4bit",
            family: .qwen35,
            displayName: "Qwen3.5 27B MLX 4-bit"
        ),
        .bundled(
            "mlx-community/Qwen3.5-35B-A3B-4bit",
            family: .qwen35MoE,
            displayName: "Qwen3.5 35B-A3B MLX 4-bit"
        ),
        .bundled(
            "mlx-community/Qwen3.5-122B-A10B-4bit",
            family: .qwen35MoE,
            displayName: "Qwen3.5 122B-A10B MLX 4-bit"
        ),
        .bundled(
            "mlx-community/Qwen3.6-27B-4bit",
            family: .qwen35,
            displayName: "Qwen3.6 27B MLX 4-bit"
        ),
        .bundled(
            "mlx-community/Qwen3.6-35B-A3B-4bit",
            family: .qwen35MoE,
            displayName: "Qwen3.6 35B-A3B MLX 4-bit"
        ),
    ]

    static var defaultModelID: String {
        if entries.contains(where: { $0.modelID == RuntimeConfiguration.default.selectedModelID }) {
            return RuntimeConfiguration.default.selectedModelID
        }
        return entries.first?.modelID ?? RuntimeConfiguration.default.selectedModelID
    }

    static func contains(_ modelID: String) -> Bool {
        entries.contains { $0.modelID == modelID }
    }

    static func displayName(for modelID: String) -> String {
        modelID.split(separator: "/").last.map(String.init) ?? modelID
    }
}

private extension DistributedModelCatalogEntry {
    static func bundled(
        _ modelID: String,
        family: DistributedModelFamily,
        displayName: String
    ) -> DistributedModelCatalogEntry {
        DistributedModelCatalogEntry(
            modelID: modelID,
            displayName: displayName,
            family: family,
            source: .bundled
        )
    }
}
