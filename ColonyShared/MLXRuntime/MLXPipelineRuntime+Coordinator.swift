import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXLLM

extension MLXPipelineRuntime {
    // MARK: - Coordinator generation

    // Tokenises the prompt, runs embed + first-half blocks, sends hidden states over
    // the data connection, and yields each token received back from the worker.
    func generateAsCoordinator(
        prompt: String,
        maxTokens: Int?,
        dataConnections: [TCPActivationConnection]
    ) -> AsyncStream<Int> {
        guard let ctx = context, let shard, !dataConnections.isEmpty else {
            return AsyncStream { c in c.finish() }
        }
        return AsyncStream { continuation in
            Task.detached(priority: .userInitiated) {
                do {
                    try await self.coordinatorLoop(
                        prompt: prompt,
                        maxTokens: maxTokens,
                        context: ctx,
                        shard: shard,
                        connections: dataConnections,
                        continuation: continuation
                    )
                } catch {
                    print("[Coordinator] generation error: \(error)")
                }
                continuation.finish()
            }
        }
    }

    func canRunAsCoordinator() -> Bool {
        guard let ctx = context, let shard else { return false }
        return makeCoordinatorComponents(
            model: ctx.model,
            start: shard.startLayer,
            end: shard.endLayer
        ) != nil
    }

    func generateLocally(prompt: String, maxTokens: Int?) -> AsyncThrowingStream<String, Error> {
        guard let ctx = context else {
            return AsyncThrowingStream { continuation in
                continuation.finish(throwing: MLXRuntimeError.modelNotLoaded)
            }
        }

        return AsyncThrowingStream { continuation in
            let task = Task.detached(priority: .userInitiated) {
                do {
                    let input = try await ctx.processor.prepare(input: UserInput(messages: [["role": "user", "content": prompt]]))
                    let stream = try generate(
                        input: input,
                        parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0),
                        context: ctx
                    )

                    for await generation in stream {
                        if Task.isCancelled { break }
                        if let chunk = generation.chunk {
                            continuation.yield(chunk)
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }

            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }

    func generateLocalTokens(prompt: String, maxTokens: Int?) -> AsyncThrowingStream<Int, Error> {
        guard let ctx = context else {
            return AsyncThrowingStream { continuation in
                continuation.finish(throwing: MLXRuntimeError.modelNotLoaded)
            }
        }

        return AsyncThrowingStream { continuation in
            let task = Task.detached(priority: .userInitiated) {
                do {
                    let input = try await ctx.processor.prepare(input: UserInput(messages: [["role": "user", "content": prompt]]))
                    let stream = try generateTokens(
                        input: input,
                        parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0),
                        context: ctx
                    )

                    for await generation in stream {
                        if Task.isCancelled { break }
                        if let token = generation.token {
                            continuation.yield(token)
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }

            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }

    private func coordinatorLoop(
        prompt: String,
        maxTokens: Int?,
        context: ModelContext,
        shard: ShardMetadata,
        connections: [TCPActivationConnection],
        continuation: AsyncStream<Int>.Continuation
    ) async throws {
        guard let components = makeCoordinatorComponents(
            model: context.model, start: shard.startLayer, end: shard.endLayer
        ) else { throw MLXRuntimeError.unsupportedModelFamily }

        var caches = makeLayerCaches(for: context.model, start: shard.startLayer, end: shard.endLayer)

        let tokenIDs: [Int]
        if let ids = try? context.tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": prompt]],
            tools: nil,
            additionalContext: nil
        ), !ids.isEmpty {
            tokenIDs = ids
        } else {
            tokenIDs = context.tokenizer.encode(text: prompt, addSpecialTokens: true)
        }
        guard !tokenIDs.isEmpty else { return }

        let session = SessionID()
        var seqID: UInt64 = 0

        await computeSpan(
            session: session,
            shard: shard,
            phase: "prefill",
            sequenceID: seqID,
            tokenCount: tokenIDs.count
        ).start()

        // Pipelined chunked prefill. Each chunk is computed on this device's layers
        // then immediately shipped to the tail-stage worker, so the tail can start its
        // own forward pass on chunk N while we compute chunk N+1. Overlap roughly halves
        // total prefill time when both sides have similar per-chunk compute cost.
        let prefillChunkSize =
            loadedModelID == Qwen36ExpertLayoutAdapter.repository ? 32 : 1024
        let prefillStart = Date()
        var chunksSent = 0
        for chunkStart in stride(from: 0, to: tokenIDs.count, by: prefillChunkSize) {
            let chunkEnd = min(chunkStart + prefillChunkSize, tokenIDs.count)
            let isLast = chunkEnd == tokenIDs.count
            let chunkIDs = Array(tokenIDs[chunkStart..<chunkEnd])
            let chunkHidden = try await runCoordinatorBlocks(
                inputIDs: chunkIDs,
                components: components,
                caches: &caches,
                isPrefill: true
            )
            eval(chunkHidden)
            var flags = ActivationFrame.flagPrefillChunk
            if isLast { flags |= ActivationFrame.flagFinalPrefillChunk }
            try await connections[0].send(makeActivationFrame(
                chunkHidden,
                session: session,
                seq: seqID,
                shard: shard,
                flags: flags
            ))
            // Relay chunk through any intermediate workers (3+ stage pipelines).
            for i in 1..<connections.count {
                let relay = try await connections[i - 1].receive()
                guard relay.kind == .activation else { break }
                try await connections[i].send(ActivationFrame(
                    kind: .activation,
                    sessionID: relay.sessionID,
                    sequenceID: relay.sequenceID,
                    sourceRank: i,
                    targetRank: i + 1,
                    layerBoundary: relay.layerBoundary,
                    tensor: relay.tensor,
                    flags: relay.flags
                ))
            }
            chunksSent += 1
        }
        print(String(format: "[Coord/prefill] sent %d chunks (chunkSize=%d, totalTokens=%d) in %.2fs",
                     chunksSent, prefillChunkSize, tokenIDs.count, Date().timeIntervalSince(prefillStart)))
        await computeSpan(
            session: session,
            shard: shard,
            phase: "prefill",
            sequenceID: seqID,
            tokenCount: tokenIDs.count
        ).finish()

        seqID += 1
        var hidden: MLXArray = MLXArray([Float](), [0])  // reused by decode loop below

        var tokensGenerated = 0
        // Per-token timing accumulators (milliseconds), summed over a window.
        var winRecv: Double = 0      // wait for tail's token reply
        var winCompute: Double = 0   // own block + eval
        var winSend: Double = 0      // send activation to first worker
        var winCount = 0
        let windowSize = 10
        let totalStart = Date()

        while maxTokens.map({ tokensGenerated < $0 }) ?? true {
            tokensGenerated += 1
            let tRecvStart = Date()
            let reply = try await connections[connections.count - 1].receive()
            let tRecvEnd = Date()
            guard reply.kind == .token else { break }

            let nextToken = extractToken(from: reply.tensor)
            continuation.yield(nextToken)

            if isEOS(token: nextToken, tokenizer: context.tokenizer) { break }

            await computeSpan(
                session: session,
                shard: shard,
                phase: "decode",
                sequenceID: seqID,
                tokenCount: 1
            ).start()
            let tComputeStart = Date()
            hidden = try await runCoordinatorBlocks(
                inputIDs: [nextToken],
                components: components,
                caches: &caches,
                isPrefill: false
            )
            eval(hidden)
            let tComputeEnd = Date()
            await computeSpan(
                session: session,
                shard: shard,
                phase: "decode",
                sequenceID: seqID,
                tokenCount: 1
            ).finish()

            let tSendStart = Date()
            try await relayThroughWorkers(
                hidden: hidden, connections: connections, session: session, seq: seqID, shard: shard
            )
            let tSendEnd = Date()
            seqID += 1

            winRecv += tRecvEnd.timeIntervalSince(tRecvStart) * 1000
            winCompute += tComputeEnd.timeIntervalSince(tComputeStart) * 1000
            winSend += tSendEnd.timeIntervalSince(tSendStart) * 1000
            winCount += 1
            if winCount >= windowSize {
                let elapsed = Date().timeIntervalSince(totalStart)
                let overallTps = Double(tokensGenerated) / max(elapsed, 0.001)
                print(String(
                    format: "[Coord/decode] last %d tokens — recvFromTail=%.1fms compute=%.1fms send=%.1fms | total=%.1fms/tok = %.2f tok/s (overall %.2f)",
                    winCount,
                    winRecv / Double(winCount),
                    winCompute / Double(winCount),
                    winSend / Double(winCount),
                    (winRecv + winCompute + winSend) / Double(winCount),
                    Double(winCount) / ((winRecv + winCompute + winSend) / 1000.0),
                    overallTps
                ))
                winRecv = 0; winCompute = 0; winSend = 0; winCount = 0
            }
        }
        if winCount > 0 {
            print(String(
                format: "[Coord/decode] final %d tokens — recvFromTail=%.1fms compute=%.1fms send=%.1fms",
                winCount,
                winRecv / Double(winCount),
                winCompute / Double(winCount),
                winSend / Double(winCount)
            ))
        }
    }

    // Sends hidden to connections[0], relays the activation reply through each subsequent
    // connection. The tail worker (connections.last) receives the final hidden and will
    // reply with a token frame — that reply is NOT consumed here; the caller reads it.
    private func relayThroughWorkers(
        hidden: MLXArray,
        connections: [TCPActivationConnection],
        session: SessionID,
        seq: UInt64,
        shard: ShardMetadata
    ) async throws {
        try await connections[0].send(makeActivationFrame(hidden, session: session, seq: seq, shard: shard))

        for i in 1..<connections.count {
            let relay = try await connections[i - 1].receive()
            guard relay.kind == .activation else { return }
            try await connections[i].send(ActivationFrame(
                kind: .activation,
                sessionID: relay.sessionID,
                sequenceID: relay.sequenceID,
                sourceRank: i,
                targetRank: i + 1,
                layerBoundary: relay.layerBoundary,
                tensor: relay.tensor
            ))
        }
    }

    private func runCoordinatorBlocks(
        inputIDs: [Int],
        components: CoordinatorComponents,
        caches: inout [(any KVCache)?],
        isPrefill: Bool
    ) async throws -> MLXArray {
        let ids = MLXArray(inputIDs.map { Int32($0) }).expandedDimensions(axis: 0)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = isPrefill ? .causal : .none
        var x = components.embed(ids)
        for (i, block) in components.blocks.enumerated() {
            x = try await block(x, mask: mask, cache: caches[i])
        }
        return x
    }
}
