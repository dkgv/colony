import Foundation

struct LengthPrefixedActivationCodec: Sendable {
    private let activationCodec: BinaryActivationCodec
    private let maxFrameBytes: Int

    init(
        activationCodec: BinaryActivationCodec = BinaryActivationCodec(),
        maxFrameBytes: Int = 512 * 1024 * 1024
    ) {
        self.activationCodec = activationCodec
        self.maxFrameBytes = maxFrameBytes
    }

    func encode(_ frame: ActivationFrame) throws -> Data {
        let body = try activationCodec.encode(frame)
        guard body.count <= maxFrameBytes else {
            throw ActivationTransportError.frameTooLarge(body.count)
        }

        var data = Data()
        data.reserveCapacity(8 + body.count)
        data.appendBigEndian(UInt64(body.count))
        data.append(body)
        return data
    }

    func decode(_ data: Data) throws -> ActivationFrame {
        try activationCodec.decode(data)
    }
}

enum ActivationTransportError: Error, Equatable {
    case frameTooLarge(Int)
    case connectionClosed
    case invalidEndpoint
    case listenerFailed(String)
    case connectTimedOut(host: String, port: UInt16)
}

extension ActivationTransportError: LocalizedError {
    var errorDescription: String? {
        switch self {
        case .frameTooLarge(let bytes):
            "Activation frame is too large: \(bytes) bytes"
        case .connectionClosed:
            "Activation connection closed"
        case .invalidEndpoint:
            "Invalid activation endpoint"
        case .listenerFailed(let message):
            "Activation listener failed: \(message)"
        case .connectTimedOut(let host, let port):
            "Timed out connecting to activation endpoint \(host):\(port)"
        }
    }
}

private extension Data {
    mutating func appendBigEndian<T: FixedWidthInteger>(_ value: T) {
        var bigEndian = value.bigEndian
        Swift.withUnsafeBytes(of: &bigEndian) { bytes in
            append(contentsOf: bytes)
        }
    }
}
