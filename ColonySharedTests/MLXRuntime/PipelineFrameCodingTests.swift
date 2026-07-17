import Foundation
import Testing
@testable import ColonyMac

struct PipelineFrameCodingTests {
    @Test func tokenFrameCarriesTokenAsSingleInt32TensorForCoordinator() throws {
        let frame = makeTokenFrame(
            token: 128_009,
            session: SessionID("decode-session"),
            seq: 17,
            rank: 3
        )

        #expect(frame.kind == .token)
        #expect(frame.sessionID == SessionID("decode-session"))
        #expect(frame.sequenceID == 17)
        #expect(frame.sourceRank == 3)
        #expect(frame.targetRank == 0)
        #expect(frame.layerBoundary == 0)
        #expect(frame.tensor.dtype == .int32)
        #expect(frame.tensor.shape == [1])
        #expect(frame.tensor.payload.count == MemoryLayout<Int32>.size)
        #expect(extractToken(from: frame.tensor) == 128_009)
        try frame.tensor.validatePayloadSize()
    }

    @Test func tokenEnvelopeRoundTripsBoundaryInt32Values() throws {
        let values = [0, 1, Int(Int32.max)]

        for value in values {
            let envelope = tokenToEnvelope(value)

            #expect(envelope.dtype == .int32)
            #expect(envelope.shape == [1])
            #expect(envelope.payload.count == 4)
            #expect(extractToken(from: envelope) == value)
            try envelope.validatePayloadSize()
        }
    }
}
