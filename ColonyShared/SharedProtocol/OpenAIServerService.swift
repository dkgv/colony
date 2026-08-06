import Combine
import Foundation

// Observable wrapper to manage the local OpenAI-compatible server lifecycle.
@MainActor
final class OpenAIServerService: ObservableObject {
    @Published private(set) var isRunning: Bool = false
    @Published private(set) var lastError: String?
    @Published private(set) var modelID: String
    @Published private(set) var port: UInt16

    private var server: LocalOpenAIServer?
    private weak var orchestrator: PipelineOrchestrator?
    private weak var workerDirectory: BonjourWorkerDirectory?
    private weak var configurationStore: RuntimeConfigurationStore?
    private weak var chatHistory: ChatHistoryStore?

    init(modelID: String, port: UInt16 = 11435) {
        self.modelID = modelID
        self.port = port
    }

    var baseURL: String { "http://127.0.0.1:\(port)" }

    func configure(
        orchestrator: PipelineOrchestrator,
        workerDirectory: BonjourWorkerDirectory,
        configurationStore: RuntimeConfigurationStore,
        chatHistory: ChatHistoryStore
    ) {
        self.orchestrator = orchestrator
        self.workerDirectory = workerDirectory
        self.configurationStore = configurationStore
        self.chatHistory = chatHistory
    }

    func start() {
        guard !isRunning else { return }
        let server = LocalOpenAIServer(
            port: port,
            generateText: { [weak self] prompt, historyText, maxTokens, modelID in
                AsyncThrowingStream { continuation in
                    let task = Task { @MainActor [weak self] in
                        await self?.runGeneration(
                            prompt: prompt,
                            historyText: historyText,
                            maxTokens: maxTokens,
                            modelID: modelID,
                            continuation: continuation
                        )
                    }
                    continuation.onTermination = { @Sendable _ in
                        task.cancel()
                    }
                }
            }
        )
        self.server = server
        Task {
            do {
                try await server.start(modelID: modelID)
                self.isRunning = true
            } catch {
                self.lastError = error.localizedDescription
                self.isRunning = false
                self.server = nil
            }
        }
    }

    func stop() {
        server?.stop()
        server = nil
        isRunning = false
    }

    func updateModelID(_ newModelID: String) {
        modelID = newModelID
        server?.updateModelID(newModelID)
        // New requests will load this model lazily.
    }

    private func runGeneration(
        prompt: String,
        historyText: String,
        maxTokens: Int?,
        modelID: String,
        continuation: AsyncThrowingStream<String, Error>.Continuation
    ) async {
        let reqID = "req_\(String(UUID().uuidString.prefix(8)))"
        print("[OpenAI:\(reqID)] runGeneration ENTER model=\(modelID) maxTokens=\(maxTokens.map(String.init) ?? "nil")")
        guard let orchestrator,
              let workerDirectory,
              let configurationStore,
              let chatHistory
        else {
            print("[OpenAI:\(reqID)] runGeneration EARLY-EXIT: dependencies missing")
            continuation.finish(throwing: NSError(
                domain: "OpenAIServerService",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "OpenAI server is not connected to the inference coordinator"]
            ))
            return
        }

        // If a prior request is still in flight, wait for it to finish rather than reject.
        // SSE keep-alives keep the current HTTP client warm during the wait.
        let busyDeadline = Date().addingTimeInterval(600) // 10 min ceiling
        let waitStart = Date()
        var waitTicks = 0
        while !orchestrator.canStartGeneration {
            if Date() > busyDeadline {
                print("[OpenAI:\(reqID)] runGeneration TIMEOUT waiting for orchestrator after \(Int(Date().timeIntervalSince(waitStart)))s")
                continuation.finish(throwing: OrchestratorError.generationError("Timed out waiting for previous generation to finish"))
                return
            }
            if waitTicks == 0 {
                print("[OpenAI:\(reqID)] runGeneration WAITING — orchestrator busy (phase=\(orchestrator.phase.rawValue), hasTask=\(orchestrator.hasActiveGenerationTask))")
            } else if waitTicks % 20 == 0 {
                print("[OpenAI:\(reqID)] runGeneration still waiting \(Int(Date().timeIntervalSince(waitStart)))s (phase=\(orchestrator.phase.rawValue))")
            }
            waitTicks += 1
            try? await Task.sleep(nanoseconds: 500_000_000)
        }
        if waitTicks > 0 {
            print("[OpenAI:\(reqID)] runGeneration DONE waiting after \(Int(Date().timeIntervalSince(waitStart)))s")
        }

        let configuration = configurationStore.configuration
        let effectiveMaxTokens = maxTokens ?? configuration.maxTokens
        let discoveredSummary = workerDirectory.discoveredWorkers.map {
            "\($0.id.rawValue):eligible=\($0.isEligibleForInference):host=\($0.host)"
        }.joined(separator: ",")
        print(
            "[OpenAI:\(reqID)] discovery selected=\(configuration.selectedWorkerIDs.map(\.rawValue)) "
                + "discovered=[\(discoveredSummary)]"
        )
        let workers = configuration.selectedWorkerProfiles(
            from: workerDirectory.discoveredWorkers,
            onlyEligible: true
        )
        print(
            "[OpenAI:\(reqID)] runGeneration calling orchestrator.generate "
                + "(workers=\(workers.count), effectiveMaxTokens=\(String(describing: effectiveMaxTokens)))"
        )
        let generation = orchestrator.generate(
            prompt: prompt,
            workers: workers,
            localProfile: workerDirectory.localProfile,
            modelID: modelID,
            maxTokens: effectiveMaxTokens
        )
        let conversationID = chatHistory.beginAPITurn(userMessage: historyText)

        var accumulated = ""
        var chunkCount = 0
        let genStart = Date()
        do {
            for try await chunk in generation {
                if Task.isCancelled {
                    print("[OpenAI:\(reqID)] runGeneration consumer cancelled after \(chunkCount) chunks")
                    break
                }
                chunkCount += 1
                if chunkCount == 1 {
                    print("[OpenAI:\(reqID)] runGeneration FIRST CHUNK after \(String(format: "%.2f", Date().timeIntervalSince(genStart)))s")
                }
                accumulated += chunk
                chatHistory.updateTurnResponse(accumulated, conversationID: conversationID)
                continuation.yield(chunk)
            }
            if Task.isCancelled {
                chatHistory.finishTurn(conversationID: conversationID, error: "Cancelled")
                continuation.finish()
                print("[OpenAI:\(reqID)] runGeneration EXIT cancelled, totalChunks=\(chunkCount)")
            } else {
                chatHistory.finishTurn(conversationID: conversationID)
                continuation.finish()
                print("[OpenAI:\(reqID)] runGeneration EXIT clean, totalChunks=\(chunkCount), elapsed=\(String(format: "%.2f", Date().timeIntervalSince(genStart)))s")
            }
        } catch {
            print("[OpenAI:\(reqID)] runGeneration EXIT error after \(chunkCount) chunks: \(error.localizedDescription) (\(type(of: error)))")
            chatHistory.finishTurn(conversationID: conversationID, error: error.localizedDescription)
            continuation.finish(throwing: error)
        }
    }
}
