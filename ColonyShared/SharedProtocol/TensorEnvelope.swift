import Foundation

enum TensorDType: UInt16, Codable, Sendable {
    case float16 = 1
    case bfloat16 = 2
    case float32 = 3
    case int32 = 4

    var byteWidth: Int {
        switch self {
        case .float16, .bfloat16:
            2
        case .float32, .int32:
            4
        }
    }
}

enum TensorFrameKind: UInt16, Codable, Sendable {
    case activation = 1
    case token = 2
    case acknowledgement = 3
    case error = 4
    case heartbeat = 5
}

struct TensorEnvelope: Codable, Equatable, Sendable {
    var dtype: TensorDType
    var shape: [Int]
    var payload: Data

    var elementCount: Int {
        shape.reduce(1, *)
    }

    var expectedPayloadByteCount: Int {
        elementCount * dtype.byteWidth
    }

    func validatePayloadSize() throws {
        guard payload.count == expectedPayloadByteCount else {
            throw TensorProtocolError.invalidPayloadSize(
                expected: expectedPayloadByteCount,
                actual: payload.count
            )
        }
    }
}

struct ActivationFrame: Equatable, Sendable {
    var kind: TensorFrameKind
    var sessionID: SessionID
    var sequenceID: UInt64
    var sourceRank: Int
    var targetRank: Int
    var layerBoundary: Int
    var tensor: TensorEnvelope
    /// Bitset. 0 = complete activation (decode, or one-shot prefill — backward compatible).
    /// Bit 0 (`flagPrefillChunk`) set => this is one chunk of a streamed prefill.
    /// Bit 1 (`flagFinalPrefillChunk`) set => last prefill chunk; receiver runs lm_head + sends a token.
    var flags: UInt16 = 0

    static let flagPrefillChunk: UInt16 = 1 << 0
    static let flagFinalPrefillChunk: UInt16 = 1 << 1

    var isPrefillChunk: Bool { flags & Self.flagPrefillChunk != 0 }
    var isFinalPrefillChunk: Bool { flags & Self.flagFinalPrefillChunk != 0 }
}

enum TensorProtocolError: Error, Equatable {
    case invalidMagic
    case unsupportedVersion(UInt16)
    case invalidFrameKind(UInt16)
    case invalidDType(UInt16)
    case invalidShapeRank(Int)
    case invalidPayloadSize(expected: Int, actual: Int)
    case truncatedFrame
    case invalidUTF8
    case integerOverflow
}
