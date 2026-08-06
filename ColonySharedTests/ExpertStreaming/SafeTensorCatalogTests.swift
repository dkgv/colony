import Foundation
import Testing
@testable import ColonyMac

struct SafeTensorCatalogTests {
    @Test func parsesAbsoluteTensorOffsetsAndExpertSlices() throws {
        let header = try makeHeader([
            "model.layers.0.mlp.switch_mlp.gate_proj.weight": [
                "dtype": "U32",
                "shape": [4, 2, 8],
                "data_offsets": [0, 256],
            ],
            "__metadata__": ["format": "mlx"],
        ])
        let payloadStart = UInt64(8 + header.count)

        let catalog = try SafeTensorCatalog.parse(
            header: header,
            headerLength: UInt64(header.count),
            fileSize: payloadStart + 256,
            sourceFile: "model-00001-of-00004.safetensors"
        )

        let record = try #require(
            catalog.tensors["model.layers.0.mlp.switch_mlp.gate_proj.weight"]
        )
        #expect(record.absoluteOffset == payloadStart)
        #expect(record.byteCount == 256)
        #expect(record.dtype == .uint32)

        let expert = try record.sliceAlongFirstDimension(index: 2)
        #expect(expert.offset == payloadStart + 128)
        #expect(expert.length == 64)
    }

    @Test func rejectsShapeAndPayloadSizeMismatch() throws {
        let header = try makeHeader([
            "bad": [
                "dtype": "F16",
                "shape": [2, 2],
                "data_offsets": [0, 4],
            ],
        ])

        #expect(throws: SafeTensorCatalogError.self) {
            _ = try SafeTensorCatalog.parse(
                header: header,
                headerLength: UInt64(header.count),
                fileSize: UInt64(8 + header.count + 4),
                sourceFile: "bad.safetensors"
            )
        }
    }

    @Test func rejectsTensorOutsideSourceFile() throws {
        let header = try makeHeader([
            "bad": [
                "dtype": "F16",
                "shape": [4],
                "data_offsets": [0, 8],
            ],
        ])

        #expect(throws: SafeTensorCatalogError.self) {
            _ = try SafeTensorCatalog.parse(
                header: header,
                headerLength: UInt64(header.count),
                fileSize: UInt64(8 + header.count + 7),
                sourceFile: "bad.safetensors"
            )
        }
    }

    private func makeHeader(_ object: [String: Any]) throws -> Data {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
    }
}
