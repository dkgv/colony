import Foundation
import MLX
import MLXNN
import MLXLMCommon

extension MLXPipelineRuntime {
    // MARK: - Worker loop

    func runAsWorker(dataConnection: TCPActivationConnection) async throws {
        guard let shard else { return }
        if shard.deviceRank == shard.worldSize - 1 {
            try await runAsTailWorker(dataConnection: dataConnection)
        } else {
            try await runAsMiddleWorker(dataConnection: dataConnection)
        }
    }

    // Middle worker: receive activation → run blocks → send activation back to coordinator.
    private func runAsMiddleWorker(dataConnection: TCPActivationConnection) async throws {
        guard let ctx = context, let shard else { return }
        guard let components = makeMiddleWorkerComponents(
            model: ctx.model, start: shard.startLayer, end: shard.endLayer
        ) else { throw MLXRuntimeError.unsupportedModelFamily }

        let caches = makeLayerCaches(for: ctx.model, start: shard.startLayer, end: shard.endLayer)
        var stepCount = 0

        while true {
            let frame: ActivationFrame
            do { frame = try await dataConnection.receive() } catch { break }
            guard frame.kind == .activation else { break }

            let isPrefillChunk = frame.isPrefillChunk
            let isFinalPrefillChunk = frame.isFinalPrefillChunk
            let mask: MLXFast.ScaledDotProductAttentionMaskMode = (stepCount == 0 || isPrefillChunk) ? .causal : .none
            let inputHidden = envelopeToHidden(frame.tensor)
            await computeSpan(
                session: frame.sessionID,
                shard: shard,
                phase: isPrefillChunk ? "prefill_chunk" : (stepCount == 0 ? "prefill" : "decode"),
                sequenceID: frame.sequenceID,
                tokenCount: max(1, frame.tensor.shape.dropLast().last ?? 1)
            ).start()
            let totalSeq = inputHidden.shape.dropLast().last ?? 1
            var h: MLXArray = inputHidden
            // Pipelined prefill chunk: forward through blocks, no concatenation needed —
            // we ship this chunk onward and the next stage will accumulate its KV cache.
            // Legacy one-shot prefill (totalSeq > chunkSize) falls back to internal chunking.
            let internalChunkSize = 1024
            if !isPrefillChunk && stepCount == 0 && totalSeq > internalChunkSize {
                var pieces: [MLXArray] = []
                for chunkStart in stride(from: 0, to: totalSeq, by: internalChunkSize) {
                    let chunkEnd = min(chunkStart + internalChunkSize, totalSeq)
                    var chunkH = inputHidden[0..., chunkStart..<chunkEnd, 0...]
                    for (i, block) in components.blocks.enumerated() {
                        chunkH = try await block(chunkH, mask: mask, cache: caches[i])
                    }
                    eval(chunkH)
                    pieces.append(chunkH)
                }
                h = MLX.concatenated(pieces, axis: 1)
            } else {
                for (i, block) in components.blocks.enumerated() {
                    h = try await block(h, mask: mask, cache: caches[i])
                }
            }
            eval(h)
            _ = isFinalPrefillChunk  // forwarded as-is via frame.flags below
            await computeSpan(
                session: frame.sessionID,
                shard: shard,
                phase: stepCount == 0 ? "prefill" : "decode",
                sequenceID: frame.sequenceID,
                tokenCount: stepCount == 0 ? max(1, frame.tensor.shape.dropLast().last ?? 1) : 1
            ).finish()

            try await dataConnection.send(ActivationFrame(
                kind: .activation,
                sessionID: frame.sessionID,
                sequenceID: frame.sequenceID,
                sourceRank: shard.deviceRank,
                targetRank: 0,
                layerBoundary: shard.endLayer,
                tensor: hiddenToEnvelope(h),
                flags: frame.flags
            ))
            // Don't advance stepCount until we've seen the final prefill chunk (or a decode).
            if !isPrefillChunk || isFinalPrefillChunk {
                stepCount += 1
            }
        }
    }

    // Tail worker: receive activation → run blocks + norm + lm_head → send token frame back.
    private func runAsTailWorker(dataConnection: TCPActivationConnection) async throws {
        guard let ctx = context, let shard else { return }
        guard let components = makeWorkerComponents(
            model: ctx.model, start: shard.startLayer, end: shard.endLayer
        ) else { throw MLXRuntimeError.unsupportedModelFamily }
        print("[Tail] runAsTailWorker entered (rank=\(shard.deviceRank)/\(shard.worldSize) layers=[\(shard.startLayer)..\(shard.endLayer)))")
        fflush(stdout)

        let caches = makeLayerCaches(for: ctx.model, start: shard.startLayer, end: shard.endLayer)
        var stepCount = 0

        // Decode-step timing windows.
        var winRecv: Double = 0
        var winCompute: Double = 0
        var winSend: Double = 0
        var winCount = 0
        let windowSize = 10

        while true {
            let frame: ActivationFrame
            let tRecvStart = Date()
            do { frame = try await dataConnection.receive() } catch { break }
            let tRecvEnd = Date()
            guard frame.kind == .activation else { break }

            let isPrefillChunk = frame.isPrefillChunk
            let isFinalPrefillChunk = frame.isFinalPrefillChunk
            // .causal for prefill (chunked or one-shot), .none for decode steps.
            let mask: MLXFast.ScaledDotProductAttentionMaskMode = (stepCount == 0 || isPrefillChunk) ? .causal : .none
            let inputHidden = envelopeToHidden(frame.tensor)
            let tComputeStart = Date()
            await computeSpan(
                session: frame.sessionID,
                shard: shard,
                phase: isPrefillChunk ? "prefill_chunk" : (stepCount == 0 ? "prefill" : "decode"),
                sequenceID: frame.sequenceID,
                tokenCount: max(1, frame.tensor.shape.dropLast().last ?? 1)
            ).start()

            let totalSeq = inputHidden.shape.dropLast().last ?? 1
            var h = inputHidden
            // Pipelined prefill: each received chunk goes through all blocks; the KV
            // cache appends positions so attention works across chunk boundaries.
            // For chunks that aren't the final one, we skip norm+lm_head (no token to
            // emit yet). For the final chunk (and decode), we produce a next token.
            if isPrefillChunk && !isFinalPrefillChunk {
                for (i, block) in components.blocks.enumerated() {
                    h = try await block(h, mask: mask, cache: caches[i])
                }
                eval(h)
                let tComputeEnd = Date()
                await computeSpan(
                    session: frame.sessionID,
                    shard: shard,
                    phase: "prefill_chunk",
                    sequenceID: frame.sequenceID,
                    tokenCount: totalSeq
                ).finish()
                let chunkMs = tComputeEnd.timeIntervalSince(tComputeStart) * 1000
                print(String(
                    format: "[Tail/prefill_chunk] seqLen=%d compute=%.1fms recv=%.1fms",
                    totalSeq, chunkMs, tRecvEnd.timeIntervalSince(tRecvStart) * 1000
                ))
                fflush(stdout)
                // Don't advance stepCount yet — wait until the final prefill chunk.
                continue
            }

            // Final prefill chunk OR legacy one-shot prefill OR decode.
            // Legacy one-shot prefill: if flags absent (flagPrefillChunk not set) but
            // totalSeq > chunkSize, fall back to internal chunking for memory safety
            // (still serves older coordinator builds during a rolling upgrade).
            let internalChunkSize = 1024
            if !isPrefillChunk && stepCount == 0 && totalSeq > internalChunkSize {
                var lastChunkOut: MLXArray = inputHidden
                for chunkStart in stride(from: 0, to: totalSeq, by: internalChunkSize) {
                    let chunkEnd = min(chunkStart + internalChunkSize, totalSeq)
                    var chunkH = inputHidden[0..., chunkStart..<chunkEnd, 0...]
                    for (i, block) in components.blocks.enumerated() {
                        chunkH = try await block(chunkH, mask: mask, cache: caches[i])
                    }
                    eval(chunkH)
                    lastChunkOut = chunkH
                }
                h = lastChunkOut
            } else {
                for (i, block) in components.blocks.enumerated() {
                    h = try await block(h, mask: mask, cache: caches[i])
                }
            }

            let normed = components.norm(h)
            let normedSeq = normed.shape.dropLast().last ?? 1
            let lastHidden = normedSeq > 1 ? normed[0..., (normedSeq - 1)..<normedSeq, 0...] : normed
            let logits = components.lmHead(lastHidden)
            eval(logits)
            let seqLen = totalSeq
            await computeSpan(
                session: frame.sessionID,
                shard: shard,
                phase: isFinalPrefillChunk ? "prefill_final" : (stepCount == 0 ? "prefill" : "decode"),
                sequenceID: frame.sequenceID,
                tokenCount: max(1, totalSeq)
            ).finish()

            let nextToken = Int(logits[0, -1, 0...].argMax().item(Int32.self))
            let tComputeEnd = Date()
            let tSendStart = Date()
            try await dataConnection.send(makeTokenFrame(
                token: nextToken,
                session: frame.sessionID,
                seq: frame.sequenceID,
                rank: shard.deviceRank
            ))
            let tSendEnd = Date()

            // The "first token" produced after streamed prefill counts as the boundary
            // between prefill and decode; treat its timing accumulators as decode from
            // the next step onward.
            if stepCount > 0 {
                winRecv += tRecvEnd.timeIntervalSince(tRecvStart) * 1000
                winCompute += tComputeEnd.timeIntervalSince(tComputeStart) * 1000
                winSend += tSendEnd.timeIntervalSince(tSendStart) * 1000
                winCount += 1
                if winCount >= windowSize {
                    print(String(
                        format: "[Tail/decode] last %d tokens — recv=%.1fms compute(blocks+norm+lmHead+eval)=%.1fms send=%.1fms",
                        winCount,
                        winRecv / Double(winCount),
                        winCompute / Double(winCount),
                        winSend / Double(winCount)
                    ))
                    fflush(stdout)
                    winRecv = 0; winCompute = 0; winSend = 0; winCount = 0
                }
            } else {
                let prefillMs = tComputeEnd.timeIntervalSince(tComputeStart) * 1000
                let prefillRecvMs = tRecvEnd.timeIntervalSince(tRecvStart) * 1000
                let prefillSendMs = tSendEnd.timeIntervalSince(tSendStart) * 1000
                print(String(
                    format: "[Tail/prefill_final] recv=%.1fms compute=%.1fms send=%.1fms (seqLen=%d)",
                    prefillRecvMs, prefillMs, prefillSendMs, seqLen
                ))
                fflush(stdout)
            }
            stepCount += 1

            if isEOS(token: nextToken, tokenizer: ctx.tokenizer) { break }
        }
        if winCount > 0 {
            print(String(
                format: "[Tail/decode] final %d tokens — recv=%.1fms compute=%.1fms send=%.1fms",
                winCount,
                winRecv / Double(winCount),
                winCompute / Double(winCount),
                winSend / Double(winCount)
            ))
        }
    }
}
