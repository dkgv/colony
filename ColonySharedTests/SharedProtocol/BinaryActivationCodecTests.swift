import Foundation
import Testing
@testable import ColonyMac

struct BinaryActivationCodecTests {
    @Test func roundTripsActivationFrame() throws {
        let payload = Data([0, 1, 2, 3, 4, 5, 6, 7])
        let frame = ActivationFrame(
            kind: .activation,
            sessionID: SessionID("session-1"),
            sequenceID: 42,
            sourceRank: 0,
            targetRank: 1,
            layerBoundary: 16,
            tensor: TensorEnvelope(dtype: .float16, shape: [2, 2], payload: payload)
        )

        let codec = BinaryActivationCodec()
        let encoded = try codec.encode(frame)
        let decoded = try codec.decode(encoded)

        #expect(decoded == frame)
    }

    @Test func rejectsPayloadSizeMismatch() throws {
        let frame = ActivationFrame(
            kind: .activation,
            sessionID: SessionID("session-1"),
            sequenceID: 1,
            sourceRank: 0,
            targetRank: 1,
            layerBoundary: 1,
            tensor: TensorEnvelope(dtype: .float16, shape: [2, 2], payload: Data([1, 2]))
        )

        #expect(throws: TensorProtocolError.invalidPayloadSize(expected: 8, actual: 2)) {
            try BinaryActivationCodec().encode(frame)
        }
    }
}
