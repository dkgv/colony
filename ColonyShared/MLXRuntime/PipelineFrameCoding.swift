import Foundation
import MLX
import MLXLMCommon

// MARK: - Frame helpers

func makeActivationFrame(
    _ hidden: MLXArray,
    session: SessionID,
    seq: UInt64,
    shard: ShardMetadata,
    flags: UInt16 = 0
) -> ActivationFrame {
    ActivationFrame(
        kind: .activation,
        sessionID: session,
        sequenceID: seq,
        sourceRank: shard.deviceRank,
        targetRank: shard.deviceRank + 1,
        layerBoundary: shard.endLayer,
        tensor: hiddenToEnvelope(hidden),
        flags: flags
    )
}

func makeTokenFrame(token: Int, session: SessionID, seq: UInt64, rank: Int) -> ActivationFrame {
    ActivationFrame(
        kind: .token,
        sessionID: session,
        sequenceID: seq,
        sourceRank: rank,
        targetRank: 0,
        layerBoundary: 0,
        tensor: tokenToEnvelope(token)
    )
}

// MARK: - Tensor serialisation

// Converts a hidden-state MLXArray to a wire-format TensorEnvelope.
// Always transmits as float16 to keep payload small.
func hiddenToEnvelope(_ array: MLXArray) -> TensorEnvelope {
    let f16 = array.dtype == .float16 ? array : array.asType(.float16)
    eval(f16)
    let shape = f16.shape.map { Int($0) }
    let payload = f16.asData(access: .copy).data
    return TensorEnvelope(dtype: .float16, shape: shape, payload: payload)
}

func envelopeToHidden(_ env: TensorEnvelope) -> MLXArray {
    MLXArray(env.payload, env.shape, dtype: .float16)
}

func tokenToEnvelope(_ token: Int) -> TensorEnvelope {
    var v = Int32(token)
    let payload = withUnsafeBytes(of: &v) { Data($0) }
    return TensorEnvelope(dtype: .int32, shape: [1], payload: payload)
}

func extractToken(from env: TensorEnvelope) -> Int {
    Int(env.payload.withUnsafeBytes { $0.load(as: Int32.self) })
}

// MARK: - EOS detection

func isEOS(token: Int, tokenizer: any MLXLMCommon.Tokenizer) -> Bool {
    if let eos = tokenizer.eosTokenId, token == eos { return true }
    if let tokenText = tokenizer.convertIdToToken(token) {
        switch tokenText {
        case "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>", "<|im_end|>":
            return true
        default:
            break
        }
    }
    return false
}
