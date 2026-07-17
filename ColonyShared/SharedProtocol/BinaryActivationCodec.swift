import Foundation

struct BinaryActivationCodec: Sendable {
    private static let magic: UInt32 = 0x4D595A4C
    private static let version: UInt16 = 1
    private static let maxShapeRank = 8

    func encode(_ frame: ActivationFrame) throws -> Data {
        try frame.tensor.validatePayloadSize()

        guard frame.tensor.shape.count <= Self.maxShapeRank else {
            throw TensorProtocolError.invalidShapeRank(frame.tensor.shape.count)
        }
        guard frame.sourceRank >= 0,
              frame.targetRank >= 0,
              frame.layerBoundary >= 0,
              frame.sourceRank <= Int(UInt16.max),
              frame.targetRank <= Int(UInt16.max),
              frame.layerBoundary <= Int(UInt16.max) else {
            throw TensorProtocolError.integerOverflow
        }

        let sessionData = Data(frame.sessionID.rawValue.utf8)
        guard sessionData.count <= Int(UInt16.max) else {
            throw TensorProtocolError.integerOverflow
        }

        var data = Data()
        data.reserveCapacity(40 + frame.tensor.shape.count * 8 + sessionData.count + frame.tensor.payload.count)
        data.appendLittleEndian(Self.magic)
        data.appendLittleEndian(Self.version)
        data.appendLittleEndian(frame.kind.rawValue)
        data.appendLittleEndian(frame.sequenceID)
        data.appendLittleEndian(UInt16(frame.sourceRank))
        data.appendLittleEndian(UInt16(frame.targetRank))
        data.appendLittleEndian(UInt16(frame.layerBoundary))
        data.appendLittleEndian(frame.tensor.dtype.rawValue)
        data.appendLittleEndian(UInt16(frame.tensor.shape.count))
        data.appendLittleEndian(frame.flags)
        data.appendLittleEndian(UInt64(frame.tensor.payload.count))
        data.appendLittleEndian(UInt16(sessionData.count))

        for dimension in frame.tensor.shape {
            guard dimension >= 0 else {
                throw TensorProtocolError.integerOverflow
            }
            data.appendLittleEndian(UInt64(dimension))
        }
        data.append(sessionData)
        data.append(frame.tensor.payload)
        return data
    }

    func decode(_ data: Data) throws -> ActivationFrame {
        var reader = BinaryFrameReader(data: data)
        let magic: UInt32 = try reader.readLittleEndian()
        guard magic == Self.magic else {
            throw TensorProtocolError.invalidMagic
        }

        let version: UInt16 = try reader.readLittleEndian()
        guard version == Self.version else {
            throw TensorProtocolError.unsupportedVersion(version)
        }

        let kindRaw: UInt16 = try reader.readLittleEndian()
        guard let kind = TensorFrameKind(rawValue: kindRaw) else {
            throw TensorProtocolError.invalidFrameKind(kindRaw)
        }

        let sequenceID: UInt64 = try reader.readLittleEndian()
        let sourceRank = Int(try reader.readLittleEndian() as UInt16)
        let targetRank = Int(try reader.readLittleEndian() as UInt16)
        let layerBoundary = Int(try reader.readLittleEndian() as UInt16)

        let dtypeRaw: UInt16 = try reader.readLittleEndian()
        guard let dtype = TensorDType(rawValue: dtypeRaw) else {
            throw TensorProtocolError.invalidDType(dtypeRaw)
        }

        let shapeRank = Int(try reader.readLittleEndian() as UInt16)
        guard shapeRank <= Self.maxShapeRank else {
            throw TensorProtocolError.invalidShapeRank(shapeRank)
        }
        let flags: UInt16 = try reader.readLittleEndian()

        let payloadLengthRaw = try reader.readLittleEndian() as UInt64
        guard payloadLengthRaw <= UInt64(Int.max) else {
            throw TensorProtocolError.integerOverflow
        }
        let payloadLength = Int(payloadLengthRaw)
        let sessionLength = Int(try reader.readLittleEndian() as UInt16)

        var shape: [Int] = []
        shape.reserveCapacity(shapeRank)
        for _ in 0..<shapeRank {
            let dimension = try reader.readLittleEndian() as UInt64
            guard dimension <= UInt64(Int.max) else {
                throw TensorProtocolError.integerOverflow
            }
            shape.append(Int(dimension))
        }

        let sessionData = try reader.readData(count: sessionLength)
        guard let session = String(data: sessionData, encoding: .utf8) else {
            throw TensorProtocolError.invalidUTF8
        }

        let payload = try reader.readData(count: payloadLength)
        let tensor = TensorEnvelope(dtype: dtype, shape: shape, payload: payload)
        try tensor.validatePayloadSize()

        return ActivationFrame(
            kind: kind,
            sessionID: SessionID(session),
            sequenceID: sequenceID,
            sourceRank: sourceRank,
            targetRank: targetRank,
            layerBoundary: layerBoundary,
            tensor: tensor,
            flags: flags
        )
    }
}

private struct BinaryFrameReader {
    private let data: Data
    private var offset = 0

    init(data: Data) {
        self.data = data
    }

    mutating func readData(count: Int) throws -> Data {
        guard count >= 0, offset + count <= data.count else {
            throw TensorProtocolError.truncatedFrame
        }
        let value = data.subdata(in: offset..<(offset + count))
        offset += count
        return value
    }

    mutating func readLittleEndian<T: FixedWidthInteger>() throws -> T {
        let width = MemoryLayout<T>.size
        guard offset + width <= data.count else {
            throw TensorProtocolError.truncatedFrame
        }

        var value: T = 0
        for byteIndex in 0..<width {
            value |= T(data[offset + byteIndex]) << T(byteIndex * 8)
        }
        offset += width
        return value
    }
}

private extension Data {
    mutating func appendLittleEndian<T: FixedWidthInteger>(_ value: T) {
        var littleEndian = value.littleEndian
        Swift.withUnsafeBytes(of: &littleEndian) { bytes in
            append(contentsOf: bytes)
        }
    }
}
