import Foundation
import Testing
@testable import ColonyMac

struct CheckpointPreparationServiceTests {
    @Test func catalogsThenStagesOnlyRequiredRanges() async throws {
        let tensorName =
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight"
        let source = try makeSafeTensor(
            tensors: [
                tensorName: (
                    dtype: "U8",
                    shape: [256, 1],
                    bytes: Data((0..<256).map { UInt8($0) })
                ),
                "unrelated.weight": (
                    dtype: "U8",
                    shape: [1024],
                    bytes: Data(repeating: 0xEE, count: 1024)
                ),
            ]
        )
        let fetcher = MemoryRangeFetcher(files: ["model.safetensors": source])
        let service = CheckpointPreparationService(
            fetcher: fetcher,
            transferChunkBytes: 64
        )
        let identity = CheckpointIdentity(
            repository: Qwen36ExpertLayoutAdapter.repository,
            revision: Qwen36ExpertLayoutAdapter.revision
        )
        let manifest = ModelManifest(
            repo: identity.repository,
            revision: identity.revision,
            files: ["model.safetensors": Int64(source.count)]
        )

        let catalogs = try await service.fetchCatalogs(
            identity: identity,
            manifest: manifest
        )
        let requirements = try WeightResidencyPlanner.makePlan(
            catalogs: catalogs,
            shards: [
                ShardPlan(
                    rank: 0,
                    deviceID: DeviceID("mac"),
                    layers: LayerRange(start: 0, endExclusive: 40)
                ),
            ],
            adapter: Qwen36ExpertLayoutAdapter()
        )[0]

        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("CheckpointPreparationTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try await service.prepareStage(
            identity: identity,
            catalogs: catalogs,
            requirements: requirements,
            root: root
        )

        let catalog = try #require(catalogs.first)
        let staged = try SparseRangeStore(
            root: root,
            repository: identity.repository,
            revision: identity.revision,
            sourceFile: catalog.sourceFile,
            sourceSize: catalog.fileSize
        )
        let expertTensor = try #require(catalog.tensors[tensorName])
        #expect(await staged.contains(
            offset: expertTensor.absoluteOffset,
            length: expertTensor.byteCount
        ))
        let unrelated = try #require(catalog.tensors["unrelated.weight"])
        #expect(await !staged.contains(
            offset: unrelated.absoluteOffset,
            length: unrelated.byteCount
        ))
    }

    @Test func coalescesAdjacentRangesIntoBoundedTransfers() {
        let service = CheckpointPreparationService(
            fetcher: MemoryRangeFetcher(files: [:]),
            transferChunkBytes: 8
        )
        let result = service.coalesced(
            [
                TensorByteRange(sourceFile: "a", offset: 10, length: 4),
                TensorByteRange(sourceFile: "a", offset: 14, length: 4),
                TensorByteRange(sourceFile: "a", offset: 18, length: 4),
            ],
            maximumLength: 8
        )

        #expect(result == [
            TensorByteRange(sourceFile: "a", offset: 10, length: 8),
            TensorByteRange(sourceFile: "a", offset: 18, length: 4),
        ])
    }

    @Test func coalescesOverlappingRangesThatExceedTheChunkCap() {
        let service = CheckpointPreparationService(
            fetcher: MemoryRangeFetcher(files: [:]),
            transferChunkBytes: 8
        )
        // The second range starts inside the first, and their union (24) exceeds the cap.
        // The union still has to win, otherwise each range chunks from its own base and
        // the emitted chunks overlap.
        let result = service.coalesced(
            [
                TensorByteRange(sourceFile: "a", offset: 0, length: 20),
                TensorByteRange(sourceFile: "a", offset: 5, length: 19),
            ],
            maximumLength: 8
        )

        #expect(result == [
            TensorByteRange(sourceFile: "a", offset: 0, length: 8),
            TensorByteRange(sourceFile: "a", offset: 8, length: 8),
            TensorByteRange(sourceFile: "a", offset: 16, length: 8),
        ])
    }

    @Test func coalescedChunksNeverOverlap() {
        let service = CheckpointPreparationService(
            fetcher: MemoryRangeFetcher(files: [:]),
            transferChunkBytes: 4 * 1024 * 1024
        )
        // Mirrors the observed failure: a run longer than the cap followed by ranges
        // starting part-way into it.
        let chunkBytes: UInt64 = 4 * 1024 * 1024
        let result = service.coalesced(
            [
                TensorByteRange(sourceFile: "a", offset: 811_263_277, length: 20 * 1024 * 1024),
                TensorByteRange(sourceFile: "a", offset: 822_273_325, length: chunkBytes),
                TensorByteRange(sourceFile: "a", offset: 819_651_885, length: chunkBytes),
            ],
            maximumLength: chunkBytes
        )

        for (lhs, rhs) in zip(result, result.dropFirst()) {
            #expect(lhs.endOffset <= rhs.offset)
        }
        #expect(result.allSatisfy { $0.length <= chunkBytes })
    }

    @Test func boundsConcurrentRangeTransfers() async throws {
        let tensorName =
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight"
        let source = try makeSafeTensor(
            tensors: [
                tensorName: (
                    dtype: "U8",
                    shape: [256, 4],
                    bytes: Data(repeating: 0xA5, count: 1_024)
                ),
            ]
        )
        let fetcher = ConcurrencyTrackingFetcher(
            files: ["model.safetensors": source]
        )
        let service = CheckpointPreparationService(
            fetcher: fetcher,
            transferChunkBytes: 32,
            maximumConcurrentTransfers: 4
        )
        let identity = CheckpointIdentity(
            repository: Qwen36ExpertLayoutAdapter.repository,
            revision: Qwen36ExpertLayoutAdapter.revision
        )
        let manifest = ModelManifest(
            repo: identity.repository,
            revision: identity.revision,
            files: ["model.safetensors": Int64(source.count)]
        )
        let catalogs = try await service.fetchCatalogs(
            identity: identity,
            manifest: manifest
        )
        let requirements = try WeightResidencyPlanner.makePlan(
            catalogs: catalogs,
            shards: [
                ShardPlan(
                    rank: 0,
                    deviceID: DeviceID("mac"),
                    layers: LayerRange(start: 0, endExclusive: 40)
                ),
            ],
            adapter: Qwen36ExpertLayoutAdapter()
        )[0]
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("CheckpointConcurrencyTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        _ = try await service.prepareStage(
            identity: identity,
            catalogs: catalogs,
            requirements: requirements,
            root: root
        )

        #expect(await fetcher.maximumObservedTransfers() == 4)
    }

    private func makeSafeTensor(
        tensors: [String: (dtype: String, shape: [Int], bytes: Data)]
    ) throws -> Data {
        var headerObject: [String: Any] = [:]
        var payload = Data()
        for name in tensors.keys.sorted() {
            let tensor = try #require(tensors[name])
            let start = payload.count
            payload.append(tensor.bytes)
            headerObject[name] = [
                "dtype": tensor.dtype,
                "shape": tensor.shape,
                "data_offsets": [start, payload.count],
            ]
        }
        let header = try JSONSerialization.data(
            withJSONObject: headerObject,
            options: [.sortedKeys]
        )
        var length = UInt64(header.count).littleEndian
        var result = withUnsafeBytes(of: &length) { Data($0) }
        result.append(header)
        result.append(payload)
        return result
    }

    private actor MemoryRangeFetcher: CheckpointRangeFetching {
        let files: [String: Data]

        init(files: [String: Data]) {
            self.files = files
        }

        func fetch(
            repository: String,
            revision: String,
            sourceFile: String,
            offset: UInt64,
            length: UInt64
        ) async throws -> Data {
            let data = try #require(files[sourceFile])
            return data[Int(offset)..<Int(offset + length)]
        }
    }

    private actor ConcurrencyTrackingFetcher: CheckpointRangeFetching {
        let files: [String: Data]
        private var activeTransfers = 0
        private var maximumTransfers = 0

        init(files: [String: Data]) {
            self.files = files
        }

        func fetch(
            repository: String,
            revision: String,
            sourceFile: String,
            offset: UInt64,
            length: UInt64
        ) async throws -> Data {
            activeTransfers += 1
            maximumTransfers = max(maximumTransfers, activeTransfers)
            defer { activeTransfers -= 1 }
            try await Task.sleep(for: .milliseconds(10))
            let data = try #require(files[sourceFile])
            return data[Int(offset)..<Int(offset + length)]
        }

        func maximumObservedTransfers() -> Int {
            maximumTransfers
        }
    }
}
