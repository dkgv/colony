import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var workerDirectory: BonjourWorkerDirectory
    @EnvironmentObject private var configurationStore: RuntimeConfigurationStore
    @EnvironmentObject private var orchestrator: PipelineOrchestrator
    @EnvironmentObject private var workerService: WorkerInferenceService
    @EnvironmentObject private var openAIServer: OpenAIServerService
    @EnvironmentObject private var chatHistory: ChatHistoryStore

    @State private var showsRolePicker = false

    var body: some View {
        TabView {
            #if os(macOS)
            InferenceView()
                .tabItem { primaryTabLabel }
            RuntimeConfigurationView(
                configuration: $configurationStore.configuration,
                reset: configurationStore.reset
            )
            .tabItem { Label("Settings", systemImage: "gearshape") }
            #else
            NavigationStack { InferenceView() }
                .tabItem { primaryTabLabel }
            NavigationStack {
                RuntimeConfigurationView(
                    configuration: $configurationStore.configuration,
                    reset: configurationStore.reset
                )
                .navigationTitle("Settings")
            }
            .tabItem { Label("Settings", systemImage: "gearshape") }
            #endif
        }
        .sheet(isPresented: $showsRolePicker) {
            RolePickerView(initialRole: configurationStore.configuration.role) { role in
                configurationStore.configuration.role = role
                configurationStore.configuration.hasPickedRole = true
                configurationStore.configuration.hasCompletedSetup = true
                showsRolePicker = false
            }
            .interactiveDismissDisabled()
        }
        .onAppear {
            startServices()
            presentRolePickerIfNeeded()
        }
        .onChange(of: configurationStore.configuration.selectedModelID) { _, modelID in
            openAIServer.updateModelID(modelID)
        }
        .onDisappear(perform: stopServices)
    }

    private var primaryTabLabel: some View {
        switch configurationStore.configuration.role {
        case .coordinator:
            return Label("Chat", systemImage: "bubble.left.and.bubble.right")
        case .worker:
            return Label("Worker", systemImage: DeviceRole.worker.systemImage)
        }
    }

    private func startServices() {
        if ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil { return }
        openAIServer.configure(
            orchestrator: orchestrator,
            workerDirectory: workerDirectory,
            configurationStore: configurationStore,
            chatHistory: chatHistory
        )
        workerService.startListening()
        workerDirectory.start()
        openAIServer.updateModelID(configurationStore.configuration.selectedModelID)
        openAIServer.start()
    }

    private func stopServices() {
        workerDirectory.stop()
        openAIServer.stop()
    }

    private func presentRolePickerIfNeeded() {
        guard !configurationStore.configuration.hasPickedRole else { return }
        if ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil { return }
        showsRolePicker = true
    }
}

#Preview {
    ContentView()
        .environmentObject(BonjourWorkerDirectory(fileServerPort: 8789))
        .environmentObject(RuntimeConfigurationStore())
        .environmentObject(LoopbackTransportBenchmark())
        .environmentObject(PipelineOrchestrator())
        .environmentObject(WorkerInferenceService(controlPort: 8787, fileServerPort: 8789))
        .environmentObject(OpenAIServerService(modelID: "mlx-community/Llama-3.2-1B-Instruct-4bit", port: 11435))
        .environmentObject(ModelManagerStore())
        .environmentObject(ChatHistoryStore())
}
