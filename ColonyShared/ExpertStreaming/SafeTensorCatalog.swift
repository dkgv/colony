import Foundation

nonisolated enum SafeTensorDType: String, Codable, Hashable, Sendable {
    case bool = "BOOL"
    case uint8 = "U8"
    case int8 = "I8"
    case uint16 = "U16"
    case int16 = "I16"
    case float16 = "F16"
    case bfloat16 = "BF16"
    case uint32 = "U32"
    case int32 = "I32"
    case float32 = "F32"
    case uint64 = "U64"
    case int64 = "I64"
    case float64 = "F64"

    var byteWidth: UInt64 {
        switch self {
        case .bool, .uint8, .int8:
            1
        case .uint16, .int16, .float16, .bfloat16:
            2
        case .uint32, .int32, .float32:
            4
        case .uint64, .int64, .float64:
            8
        }
    }
}

nonisolated struct TensorRecord: Codable, Hashable, Sendable {
    var name: String
    var sourceFile: String
    var dtype: SafeTensorDType
    var shape: [UInt64]
    var absoluteOffset: UInt64
    var byteCount: UInt64

    var endOffset: UInt64 {
        absoluteOffset + byteCount
    }

    func sliceAlongFirstDimension(index: Int) throws -> TensorByteRange {
        guard let count = shape.first, count > 0, index >= 0, UInt64(index) < count else {
            throw SafeTensorCatalogError.invalidSlice(name: name, index: index)
        }
        guard byteCount.isMultiple(of: count) else {
            throw SafeTensorCatalogError.nonContiguousFirstDimension(name: name)
        }
        let stride = byteCount / count
        let (relativeOffset, overflow) = UInt64(index).multipliedReportingOverflow(by: stride)
        guard !overflow else {
            throw SafeTensorCatalogError.integerOverflow(name)
        }
        return TensorByteRange(
            sourceFile: sourceFile,
            offset: absoluteOffset + relativeOffset,
            length: stride
        )
    }
}

nonisolated struct TensorByteRange: Codable, Hashable, Sendable {
    var sourceFile: String
    var offset: UInt64
    var length: UInt64

    var endOffset: UInt64 {
        offset + length
    }
}

nonisolated struct SafeTensorCatalog: Codable, Hashable, Sendable {
    static let lengthPrefixBytes: UInt64 = 8

    var sourceFile: String
    var fileSize: UInt64
    var headerLength: UInt64
    var metadata: [String: String]
    var tensors: [String: TensorRecord]

    var headerRange: TensorByteRange {
        TensorByteRange(
            sourceFile: sourceFile,
            offset: 0,
            length: Self.lengthPrefixBytes + headerLength
        )
    }

    static func read(from url: URL, sourceFile: String? = nil) throws -> SafeTensorCatalog {
        let values = try url.resourceValues(forKeys: [.fileSizeKey])
        guard let size = values.fileSize, size >= Int(lengthPrefixBytes) else {
            throw SafeTensorCatalogError.truncatedHeader
        }

        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let prefix = try handle.read(upToCount: Int(lengthPrefixBytes)) ?? Data()
        guard prefix.count == Int(lengthPrefixBytes) else {
            throw SafeTensorCatalogError.truncatedHeader
        }
        let headerLength = prefix.withUnsafeBytes { raw in
            raw.loadUnaligned(as: UInt64.self).littleEndian
        }
        guard headerLength <= UInt64(size) - lengthPrefixBytes,
              headerLength <= UInt64(Int.max) else {
            throw SafeTensorCatalogError.invalidHeaderLength(headerLength)
        }
        let header = try handle.read(upToCount: Int(headerLength)) ?? Data()
        guard header.count == Int(headerLength) else {
            throw SafeTensorCatalogError.truncatedHeader
        }
        return try parse(
            header: header,
            headerLength: headerLength,
            fileSize: UInt64(size),
            sourceFile: sourceFile ?? url.lastPathComponent
        )
    }

    static func parse(
        header: Data,
        headerLength: UInt64,
        fileSize: UInt64,
        sourceFile: String
    ) throws -> SafeTensorCatalog {
        guard UInt64(header.count) == headerLength else {
            throw SafeTensorCatalogError.truncatedHeader
        }
        let payloadStart = lengthPrefixBytes + headerLength
        guard payloadStart <= fileSize else {
            throw SafeTensorCatalogError.invalidHeaderLength(headerLength)
        }
        guard let root = try JSONSerialization.jsonObject(with: header) as? [String: Any] else {
            throw SafeTensorCatalogError.invalidJSON
        }

        var metadata: [String: String] = [:]
        if let rawMetadata = root["__metadata__"] {
            guard let values = rawMetadata as? [String: String] else {
                throw SafeTensorCatalogError.invalidMetadata
            }
            metadata = values
        }

        var tensors: [String: TensorRecord] = [:]
        for (name, value) in root where name != "__metadata__" {
            guard !name.isEmpty, let object = value as? [String: Any],
                  let dtypeName = object["dtype"] as? String,
                  let dtype = SafeTensorDType(rawValue: dtypeName),
                  let rawShape = object["shape"] as? [NSNumber],
                  let rawOffsets = object["data_offsets"] as? [NSNumber],
                  rawOffsets.count == 2 else {
                throw SafeTensorCatalogError.invalidTensor(name)
            }

            let shape = try rawShape.map { value -> UInt64 in
                guard value.int64Value >= 0 else {
                    throw SafeTensorCatalogError.invalidTensor(name)
                }
                return value.uint64Value
            }
            guard rawOffsets[0].int64Value >= 0, rawOffsets[1].int64Value >= 0 else {
                throw SafeTensorCatalogError.invalidTensor(name)
            }
            let relativeStart = rawOffsets[0].uint64Value
            let relativeEnd = rawOffsets[1].uint64Value
            guard relativeEnd >= relativeStart else {
                throw SafeTensorCatalogError.invalidTensor(name)
            }

            let elementCount = try shape.reduce(UInt64(1)) { partial, dimension in
                let (result, overflow) = partial.multipliedReportingOverflow(by: dimension)
                guard !overflow else {
                    throw SafeTensorCatalogError.integerOverflow(name)
                }
                return result
            }
            let (expectedBytes, byteOverflow) = elementCount.multipliedReportingOverflow(by: dtype.byteWidth)
            guard !byteOverflow else {
                throw SafeTensorCatalogError.integerOverflow(name)
            }
            let byteCount = relativeEnd - relativeStart
            guard byteCount == expectedBytes else {
                throw SafeTensorCatalogError.byteCountMismatch(
                    name: name,
                    expected: expectedBytes,
                    actual: byteCount
                )
            }
            let (absoluteOffset, offsetOverflow) = payloadStart.addingReportingOverflow(relativeStart)
            let (absoluteEnd, endOverflow) = payloadStart.addingReportingOverflow(relativeEnd)
            guard !offsetOverflow, !endOverflow, absoluteEnd <= fileSize else {
                throw SafeTensorCatalogError.tensorOutOfBounds(name)
            }

            tensors[name] = TensorRecord(
                name: name,
                sourceFile: sourceFile,
                dtype: dtype,
                shape: shape,
                absoluteOffset: absoluteOffset,
                byteCount: byteCount
            )
        }

        return SafeTensorCatalog(
            sourceFile: sourceFile,
            fileSize: fileSize,
            headerLength: headerLength,
            metadata: metadata,
            tensors: tensors
        )
    }
}

nonisolated enum SafeTensorCatalogError: Error, LocalizedError, Equatable {
    case truncatedHeader
    case invalidHeaderLength(UInt64)
    case invalidJSON
    case invalidMetadata
    case invalidTensor(String)
    case integerOverflow(String)
    case byteCountMismatch(name: String, expected: UInt64, actual: UInt64)
    case tensorOutOfBounds(String)
    case invalidSlice(name: String, index: Int)
    case nonContiguousFirstDimension(name: String)

    var errorDescription: String? {
        switch self {
        case .truncatedHeader:
            "The safetensor header is truncated."
        case .invalidHeaderLength(let length):
            "The safetensor header length \(length) is invalid."
        case .invalidJSON:
            "The safetensor header is not a JSON object."
        case .invalidMetadata:
            "The safetensor metadata must contain string values."
        case .invalidTensor(let name):
            "Tensor \(name) has invalid metadata."
        case .integerOverflow(let name):
            "Tensor \(name) dimensions overflow the supported file size."
        case .byteCountMismatch(let name, let expected, let actual):
            "Tensor \(name) declares \(actual) bytes; its shape and dtype require \(expected)."
        case .tensorOutOfBounds(let name):
            "Tensor \(name) extends beyond the source file."
        case .invalidSlice(let name, let index):
            "Expert slice \(index) is outside tensor \(name)."
        case .nonContiguousFirstDimension(let name):
            "Tensor \(name) cannot be sliced contiguously along its first dimension."
        }
    }
}
