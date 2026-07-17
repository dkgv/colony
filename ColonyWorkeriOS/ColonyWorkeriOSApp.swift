import Darwin
import SwiftUI

@main
struct ColonyWorkeriOSApp: App {
    // On iOS, when stdout isn't attached to a terminal it's line-buffered. Prints from
    // background Tasks (e.g. the worker's per-token timing) then sit in the buffer and
    // never reach Xcode's console. Force unbuffered output so every print is flushed
    // immediately.
    private static let _stdoutUnbuffered: Void = {
        setvbuf(stdout, nil, _IONBF, 0)
        setvbuf(stderr, nil, _IONBF, 0)
    }()

    @StateObject private var workerDirectory = BonjourWorkerDirectory(fileServerPort: 8789)
    @StateObject private var configurationStore = RuntimeConfigurationStore()
    @StateObject private var loopbackBenchmark = LoopbackTransportBenchmark()
    @StateObject private var orchestrator = PipelineOrchestrator()
    @StateObject private var workerService = WorkerInferenceService(controlPort: 8787, dataPort: 8788, fileServerPort: 8789)
    @StateObject private var openAIServer = OpenAIServerService(modelID: "mlx-community/Llama-3.2-1B-Instruct-4bit", port: 11435)
    @StateObject private var modelManager = ModelManagerStore()
    @StateObject private var chatHistory = ChatHistoryStore()

    init() { _ = Self._stdoutUnbuffered }

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(workerDirectory)
                .environmentObject(configurationStore)
                .environmentObject(loopbackBenchmark)
                .environmentObject(orchestrator)
                .environmentObject(workerService)
                .environmentObject(openAIServer)
                .environmentObject(modelManager)
                .environmentObject(chatHistory)
        }
    }

}
