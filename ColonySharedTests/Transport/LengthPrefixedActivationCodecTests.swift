import Foundation
import Testing
@testable import ColonyMac

struct LengthPrefixedActivationCodecTests {
    @Test func prependsBodyLength() throws {
        let frame = ActivationFrame(
            kind: .activation,
            sessionID: SessionID("s"),
            sequenceID: 1,
            sourceRank: 0,
            targetRank: 1,
            layerBoundary: 2,
            tensor: TensorEnvelope(dtype: .float16, shape: [2], payload: Data([1, 2, 3, 4]))
        )

        let codec = LengthPrefixedActivationCodec()
        let encoded = try codec.encode(frame)
        let body = encoded.dropFirst(8)
        let prefixLength = encoded.prefix(8).withUnsafeBytes { buffer in
            buffer.load(as: UInt64.self).bigEndian
        }

        #expect(prefixLength == UInt64(body.count))
        #expect(try BinaryActivationCodec().decode(Data(body)) == frame)
    }
}
