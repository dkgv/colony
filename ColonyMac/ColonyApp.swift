import AppKit
import SwiftUI

@main
struct ColonyApp: App {
    @StateObject private var workerDirectory = BonjourWorkerDirectory(fileServerPort: 8789)
    @StateObject private var configurationStore = RuntimeConfigurationStore()
    @StateObject private var loopbackBenchmark = LoopbackTransportBenchmark()
    @StateObject private var orchestrator = PipelineOrchestrator()
    @StateObject private var workerService = WorkerInferenceService(controlPort: 8787, dataPort: 8788, fileServerPort: 8789)
    @StateObject private var openAIServer = OpenAIServerService(modelID: RuntimeConfiguration.default.selectedModelID, port: 11435)
    @StateObject private var modelManager = ModelManagerStore()
    @StateObject private var chatHistory = ChatHistoryStore()

    init() {
        TestHostTerminationScheduler.armIfRunningTests()
    }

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
        .commands {
            CommandGroup(replacing: .appInfo) {
                Button("About Colony") {}
            }
        }
    }

}
