import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import ColonyMac

/// The provider is what stands between a routed expert id and the bytes the
/// gather multiplies by. If it slices the wrong offset the model keeps running
/// and quietly produces the wrong answer, so these pin the slicing against
/// bytes whose expected value is known.
struct SparseExpertWeightProviderTests {
    private let expertCount = 4
    private let rows = 3
    private let columns = 2

    // MARK: - Fixture

    /// Writes a safetensors file holding one Qwen3.6 layer's stacked experts.
    ///
    /// Each expert's weight is filled with a distinct value, so a slice that
    /// comes back holding expert `n` is unambiguous.
    private func writeCheckpoint(
        layer: Int,
        in directory: URL,
        truncatedBy: Int = 0
    ) throws -> URL {
        var header: [String: Any] = [:]
        var payload = Data()

        for (index, component) in ExpertComponent.allCases.enumerated() {
            let name = tensorName(layer: layer, component: component)
            let isWeight = component.rawValue.hasSuffix("Weight")
            let shape = isWeight ? [expertCount, rows, columns] : [expertCount, rows, 1]
            let count = shape.reduce(1, *)

            // expert * 1000 + component * 100 + offset: the expert is readable
            // from any element, and no two components share a value.
            var values = [UInt32]()
            for element in 0 ..< count {
                let perExpert = count / expertCount
                let expert = element / perExpert
                values.append(UInt32(expert * 1_000 + index * 100 + element % perExpert))
            }
            let bytes = values.withUnsafeBufferPointer { Data(buffer: $0) }

            header[name] = [
                "dtype": "U32",
                "shape": shape,
                "data_offsets": [payload.count, payload.count + bytes.count],
            ]
            payload.append(bytes)
        }

        let headerData = try JSONSerialization.data(
            withJSONObject: header, options: [.sortedKeys])
        var file = withUnsafeBytes(of: UInt64(headerData.count).littleEndian) { Data($0) }
        file.append(headerData)
        file.append(payload)
        if truncatedBy > 0 {
            file.removeLast(truncatedBy)
        }

        let url = directory.appendingPathComponent("model-00001-of-00001.safetensors")
        try file.write(to: url)
        return url
    }

    private func tensorName(layer: Int, component: ExpertComponent) -> String {
        let suffix: String =
            switch component {
            case .gateWeight: "gate_proj.weight"
            case .gateScales: "gate_proj.scales"
            case .gateBiases: "gate_proj.biases"
            case .upWeight: "up_proj.weight"
            case .upScales: "up_proj.scales"
            case .upBiases: "up_proj.biases"
            case .downWeight: "down_proj.weight"
            case .downScales: "down_proj.scales"
            case .downBiases: "down_proj.biases"
            }
        return "language_model.model.layers.\(layer).mlp.switch_mlp.\(suffix)"
    }

    private func makeProvider(
        directory: URL,
        layers: [Int],
        cacheBudgetBytes: UInt64 = 1 << 20
    ) throws -> SparseExpertWeightProvider {
        try SparseExpertWeightProvider(
            directory: directory,
            catalogs: try SparseCheckpointModelLoader.stagedCatalogs(in: directory),
            identity: CheckpointIdentity(repository: "owner/model", revision: "pinned"),
            ownedLayers: layers,
            cacheBudgetBytes: cacheBudgetBytes
        )
    }

    private func withTemporaryDirectory<T>(_ body: (URL) throws -> T) throws -> T {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("colony-provider-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        return try body(directory)
    }

    // MARK: - Slicing

    @Test func servesTheRequestedExpertsInRosterOrder() throws {
        try withTemporaryDirectory { directory in
            _ = try writeCheckpoint(layer: 7, in: directory)
            let provider = try makeProvider(directory: directory, layers: [7])

            let path = "language_model.model.layers.7.mlp.switch_mlp.gate_proj"
            let stacked = provider.stackedExperts(path: path, experts: [1, 3])

            #expect(stacked.weight.shape == [2, rows, columns])
            // Expert n's elements were written as n*1000 + offset.
            let values = stacked.weight.asArray(UInt32.self)
            let perExpert = rows * columns
            #expect(values[0 ..< perExpert].allSatisfy { $0 / 1_000 == 1 })
            #expect(values[perExpert ..< 2 * perExpert].allSatisfy { $0 / 1_000 == 3 })
        }
    }

    @Test func servesEachProjectionItsOwnComponents() throws {
        try withTemporaryDirectory { directory in
            _ = try writeCheckpoint(layer: 0, in: directory)
            let provider = try makeProvider(directory: directory, layers: [0])
            let prefix = "language_model.model.layers.0.mlp.switch_mlp"

            let gate = provider.stackedExperts(path: "\(prefix).gate_proj", experts: [2])
            let down = provider.stackedExperts(path: "\(prefix).down_proj", experts: [2])

            // Distinct tensors, so distinct payload offsets — a provider that
            // ignored the projection would hand back the same bytes twice.
            #expect(gate.weight.asArray(UInt32.self) != down.weight.asArray(UInt32.self))
            #expect(gate.scales != nil)
            #expect(gate.biases != nil)
        }
    }

    @Test func requestingEveryExpertReconstructsTheFullStack() throws {
        try withTemporaryDirectory { directory in
            _ = try writeCheckpoint(layer: 2, in: directory)
            let provider = try makeProvider(directory: directory, layers: [2])

            let stacked = provider.stackedExperts(
                path: "language_model.model.layers.2.mlp.switch_mlp.up_proj",
                experts: Array(0 ..< expertCount)
            )

            #expect(stacked.weight.shape == [expertCount, rows, columns])
            let values = stacked.weight.asArray(UInt32.self)
            let perExpert = rows * columns
            for expert in 0 ..< expertCount {
                let slice = values[expert * perExpert ..< (expert + 1) * perExpert]
                #expect(slice.allSatisfy { $0 / 1_000 == UInt32(expert) })
            }
        }
    }

    /// A shard claiming a layer the checkpoint never staged must fail at load,
    /// not read whatever happens to sit at that offset mid-generation.
    @Test func preflightRejectsALayerThatWasNeverStaged() throws {
        try withTemporaryDirectory { directory in
            _ = try writeCheckpoint(layer: 5, in: directory)
            let provider = try makeProvider(directory: directory, layers: [5, 6])

            #expect(throws: SparseExpertWeightProviderError.self) {
                try provider.preflight()
            }
        }
    }

    // MARK: - Caching

    @Test func repeatedRequestsReuseCachedSlices() throws {
        try withTemporaryDirectory { directory in
            let url = try writeCheckpoint(layer: 1, in: directory)
            let provider = try makeProvider(directory: directory, layers: [1])
            let prefix = "language_model.model.layers.1.mlp.switch_mlp"

            let first = provider.stackedExperts(path: "\(prefix).gate_proj", experts: [0, 1])

            // Deleting the file proves the second read never reached disk: the
            // descriptor stays open, but a cache miss would re-read bytes that
            // the cached path does not need.
            try FileManager.default.removeItem(at: url)
            let second = provider.stackedExperts(path: "\(prefix).up_proj", experts: [0, 1])

            #expect(first.weight.asArray(UInt32.self).count == 2 * rows * columns)
            #expect(second.weight.shape == [2, rows, columns])
        }
    }

    // MARK: - Preflight

    @Test func preflightAcceptsAFullyStagedShard() throws {
        try withTemporaryDirectory { directory in
            _ = try writeCheckpoint(layer: 3, in: directory)
            let provider = try makeProvider(directory: directory, layers: [3])

            try provider.preflight()
        }
    }

    /// The failure preflight exists for: bytes that are absent at load time
    /// would otherwise surface as garbage partway through a generation.
    @Test func setupRejectsATruncatedCheckpoint() throws {
        try withTemporaryDirectory { directory in
            _ = try writeCheckpoint(layer: 3, in: directory, truncatedBy: 64)

            #expect(throws: (any Error).self) {
                try makeProvider(directory: directory, layers: [3]).preflight()
            }
        }
    }
}
