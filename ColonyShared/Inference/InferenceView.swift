import Combine
import SwiftUI
#if os(macOS)
import AppKit
#endif

struct InferenceView: View {
    @EnvironmentObject private var workerDirectory: BonjourWorkerDirectory
    @EnvironmentObject private var orchestrator: PipelineOrchestrator
    @EnvironmentObject private var configurationStore: RuntimeConfigurationStore
    @EnvironmentObject private var modelManager: ModelManagerStore
    @EnvironmentObject private var workerService: WorkerInferenceService
    @EnvironmentObject private var chatHistory: ChatHistoryStore

    @State private var inputText = ""
    @State private var selectedModelID: String = DistributedModelCatalog.defaultModelID
    @State private var showsInspector = true
    @State private var pendingDeleteIDs: Set<ChatConversation.ID> = []
    @FocusState private var isMessageFieldFocused: Bool

    private var selectedWorkerIDs: [DeviceID] {
        configurationStore.configuration.selectedWorkerIDs
    }

    private var selectedWorkerIDsBinding: Binding<[DeviceID]> {
        Binding(
            get: { configurationStore.configuration.selectedWorkerIDs },
            set: { configurationStore.configuration.selectedWorkerIDs = $0 }
        )
    }

    var body: some View {
        Group {
            if configurationStore.configuration.role == .worker {
                WorkerServingView()
            } else {
                coordinatorBody
            }
        }
    }

    @ViewBuilder
    private var coordinatorBody: some View {
        #if os(macOS)
        NavigationSplitView {
            conversationSidebar
                .navigationSplitViewColumnWidth(min: 200, ideal: 250, max: 360)
        } detail: {
            chatPane
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .navigationTitle(currentConversationTitle)
                .toolbar {
                    ToolbarItem(placement: .primaryAction) {
                        Button {
                            showsInspector.toggle()
                        } label: {
                            Label("Inspector", systemImage: "sidebar.right")
                        }
                        .help(showsInspector ? "Hide inspector" : "Show inspector")
                    }
                }
                .inspector(isPresented: $showsInspector) {
                    ChatInspectorSidebar(
                        selectedWorkerIDs: selectedWorkerIDsBinding,
                        selectedModelID: $selectedModelID,
                        resetConfiguration: configurationStore.reset
                    )
                    .inspectorColumnWidth(min: 280, ideal: 340, max: 520)
                }
        }
        .onAppear(perform: setupView)
        .onChange(of: selectedModelID) { _, id in
            configurationStore.configuration.selectedModelID = id
            modelManager.refreshCacheState(for: id)
        }
        #else
        chatPane
            .navigationTitle("Chat")
            .onAppear(perform: setupView)
            .onChange(of: selectedModelID) { _, id in
                configurationStore.configuration.selectedModelID = id
                modelManager.refreshCacheState(for: id)
            }
        #endif
    }

    private var chatPane: some View {
        VStack(spacing: 0) {
            #if os(macOS)
            chatArea
            #else
            headerBar
            Divider()
            chatArea
            #endif
            Divider()
            bottomBar
        }
    }

    #if os(macOS)
    private var conversationSidebar: some View {
        List(selection: sidebarSelection) {
            ForEach(chatHistory.conversations) { conversation in
                ConversationSidebarRow(
                    conversation: conversation,
                    isSelected: chatHistory.selectedConversationIDs.contains(conversation.id)
                )
                .tag(conversation.id)
                .contextMenu {
                    Button(deleteActionTitle(for: conversation), role: .destructive) {
                        pendingDeleteIDs = deleteIDs(for: conversation)
                    }
                }
            }
        }
        .listStyle(.sidebar)
        .scrollContentBackground(.hidden)
        .navigationTitle("Conversations")
        .toolbar(removing: .sidebarToggle)
        .toolbar {
            DefaultToolbarItem(kind: .sidebarToggle, placement: .navigation)
            ToolbarItem(placement: .navigation) {
                Button(action: startNewConversation) {
                    Label("New Chat", systemImage: "square.and.pencil")
                }
                .help("New chat")
            }
            if !chatHistory.selectedConversationIDs.isEmpty {
                ToolbarItem(placement: .primaryAction) {
                    Button(role: .destructive) {
                        pendingDeleteIDs = chatHistory.selectedConversationIDs
                    } label: {
                        Label("Delete", systemImage: "trash")
                    }
                    .help(chatHistory.selectedConversationIDs.count == 1
                          ? "Delete conversation"
                          : "Delete \(chatHistory.selectedConversationIDs.count) conversations")
                }
            }
        }
        .onDeleteCommand(perform: deleteSelectedConversationsIfNeeded)
        .overlay {
            if chatHistory.conversations.isEmpty {
                ContentUnavailableView(
                    "No Conversations",
                    systemImage: "bubble.left",
                    description: Text("Start a chat to keep it here.")
                )
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .alert(
            pendingDeleteIDs.count == 1 ? "Delete Conversation?" : "Delete Conversations?",
            isPresented: deleteConfirmationPresented
        ) {
            Button("Delete", role: .destructive) {
                chatHistory.deleteConversations(pendingDeleteIDs)
                pendingDeleteIDs = []
            }
            Button("Cancel", role: .cancel) {
                pendingDeleteIDs = []
            }
        } message: {
            Text(deleteConfirmationMessage)
        }
    }

    private var sidebarSelection: Binding<Set<ChatConversation.ID>> {
        Binding(
            get: { chatHistory.selectedConversationIDs },
            set: { chatHistory.applySidebarSelection($0) }
        )
    }

    private func deleteIDs(for conversation: ChatConversation) -> Set<ChatConversation.ID> {
        if chatHistory.selectedConversationIDs.contains(conversation.id),
           chatHistory.selectedConversationIDs.count > 1 {
            return chatHistory.selectedConversationIDs
        }
        return [conversation.id]
    }

    private func deleteActionTitle(for conversation: ChatConversation) -> String {
        let count = deleteIDs(for: conversation).count
        return count == 1 ? "Delete" : "Delete \(count) Conversations"
    }

    private func deleteSelectedConversationsIfNeeded() {
        guard !chatHistory.selectedConversationIDs.isEmpty else { return }
        pendingDeleteIDs = chatHistory.selectedConversationIDs
    }

    private var deleteConfirmationMessage: String {
        if pendingDeleteIDs.count == 1,
           let id = pendingDeleteIDs.first,
           let title = chatHistory.conversations.first(where: { $0.id == id })?.title {
            return "This will permanently delete \"\(title)\"."
        }
        return "This will permanently delete \(pendingDeleteIDs.count) conversations."
    }
#endif

#if os(macOS)
// MARK: - Chat inspector sidebar

private struct ChatInspectorSidebar: View {
    @EnvironmentObject private var workerDirectory: BonjourWorkerDirectory
    @EnvironmentObject private var orchestrator: PipelineOrchestrator
    @EnvironmentObject private var workerService: WorkerInferenceService
    @EnvironmentObject private var configurationStore: RuntimeConfigurationStore

    @Binding var selectedWorkerIDs: [DeviceID]
    @Binding var selectedModelID: String
    let resetConfiguration: () -> Void

    var body: some View {
        ScrollView {
            LazyVStack(spacing: 0) {
                workersSection
                sectionDivider
                generationSection
                sectionDivider
                thisDeviceSection
                sectionDivider
                apiSection
                sectionDivider
                resetFooter
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private var generationSection: some View {
        InspectorSection(
            title: "Generation",
            systemImage: "text.append",
            storageKey: "colony.inspector.generation.expanded",
            defaultExpanded: false,
            trailing: {
                Text(configurationStore.configuration.maxTokens.map { "\($0) tok" } ?? "Unlimited")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        ) {
            MaxTokensEditor(
                maxTokens: Binding(
                    get: { configurationStore.configuration.maxTokens },
                    set: { configurationStore.configuration.maxTokens = $0 }
                )
            )
        }
    }

    private var sectionDivider: some View {
        Divider().padding(.horizontal, 14)
    }

    private var workersSection: some View {
        InspectorSection(
            title: "Workers",
            systemImage: "network",
            storageKey: "colony.inspector.workers.expanded",
            defaultExpanded: true,
            trailing: { workersHeaderTrailing }
        ) {
            VStack(alignment: .leading, spacing: 14) {
                statusMessages
                topologyBlock
                workerList
            }
        }
    }

    @ViewBuilder
    private var workersHeaderTrailing: some View {
        HStack(spacing: 8) {
            if !workerDirectory.discoveredWorkers.isEmpty {
                Text("\(selectedWorkerIDs.count) of \(workerDirectory.discoveredWorkers.count)")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            StatusBadge(
                text: workerDirectory.isRunning ? "Discovering" : "Stopped",
                isLive: workerDirectory.isRunning
            )
        }
    }

    @ViewBuilder
    private var statusMessages: some View {
        if workerService.shardLoadProgress != nil
            || (orchestrator.statusNote?.isEmpty == false)
            || workerService.lastError != nil
            || workerDirectory.lastError != nil {
            VStack(alignment: .leading, spacing: 6) {
                if let progress = workerService.shardLoadProgress {
                    ProgressView(value: progress).tint(.accentColor)
                }
                if let note = orchestrator.statusNote, !note.isEmpty {
                    Text(note)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                if let err = workerService.lastError {
                    Label(err, systemImage: "exclamationmark.triangle")
                        .font(.callout)
                        .foregroundStyle(.red)
                }
                if let err = workerDirectory.lastError {
                    Label(err, systemImage: "exclamationmark.triangle")
                        .font(.callout)
                        .foregroundStyle(.red)
                }
            }
        }
    }

    private var topologyBlock: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                workerListSubhead("Topology")
                Spacer()
                if !selectedWorkerIDs.isEmpty {
                    Button("Run locally") {
                        selectedWorkerIDs.removeAll()
                    }
                    .buttonStyle(.borderless)
                    .controlSize(.small)
                    .help("Clear selected workers")
                }
            }
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    pipelineChip(
                        workerDirectory.localProfile.displayName,
                        role: selectedWorkerIDs.isEmpty ? "Local" : "Coordinator"
                    )
                    ForEach(selectedWorkers, id: \.id) { profile in
                        Image(systemName: "arrow.right")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.secondary)
                        pipelineChip(profile.displayName, role: "Worker")
                    }
                }
            }
        }
    }

    @ViewBuilder
    private var workerList: some View {
        let selected = selectedWorkers
        let unselected = workerDirectory.discoveredWorkers.filter { !selectedWorkerIDs.contains($0.id) }

        VStack(alignment: .leading, spacing: 10) {
            if !selected.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    workerListSubhead("Selected")
                    ForEach(selected, id: \.id) { profile in
                        WorkerInspectorRow(
                            profile: profile,
                            isSelected: true,
                            onToggle: { setWorker(profile.id, selected: $0) }
                        )
                    }
                }
            }

            if !unselected.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    workerListSubhead("Discovered")
                    ForEach(unselected, id: \.id) { profile in
                        WorkerInspectorRow(
                            profile: profile,
                            isSelected: false,
                            onToggle: { setWorker(profile.id, selected: $0) }
                        )
                    }
                }
            }

            if workerDirectory.discoveredWorkers.isEmpty {
                HStack(spacing: 8) {
                    if workerDirectory.isRunning {
                        ProgressView().controlSize(.small)
                    } else {
                        Image(systemName: "wifi.slash")
                            .foregroundStyle(.secondary)
                    }
                    Text(workerDirectory.isRunning ? "Searching…" : "No devices found")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                    Spacer()
                }
                .padding(.vertical, 2)
            }
        }
    }

    private func workerListSubhead(_ text: String) -> some View {
        Text(text)
            .font(.caption2.weight(.semibold))
            .foregroundStyle(.secondary)
            .textCase(.uppercase)
    }

    private var thisDeviceSection: some View {
        InspectorSection(
            title: "This Device",
            systemImage: "laptopcomputer",
            storageKey: "colony.inspector.thisDevice.expanded",
            defaultExpanded: false,
            trailing: {
                Text(workerDirectory.localProfile.displayName)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
        ) {
            VStack(alignment: .leading, spacing: 8) {
                InspectorRow(label: "Host", value: workerDirectory.localProfile.host)
                InspectorRow(
                    label: "Ports",
                    value: "\(workerDirectory.localProfile.controlPort) / \(workerDirectory.localProfile.dataPort) / \(workerDirectory.localProfile.fileServerPort)"
                )
                InspectorRow(
                    label: "Memory",
                    value: ByteCountFormatter.string(
                        fromByteCount: Int64(workerDirectory.localProfile.usableMemoryBytes),
                        countStyle: .memory
                    )
                )
                InspectorRow(
                    label: "MLX",
                    value: workerDirectory.localProfile.mlxAvailable ? "Available" : "Unavailable"
                )
            }
        }
    }

    private var apiSection: some View {
        InspectorSection(
            title: "API",
            systemImage: "terminal",
            storageKey: "colony.inspector.api.expanded",
            defaultExpanded: false,
            trailing: { EmptyView() }
        ) {
            APIDetailsView()
        }
    }

    private var resetFooter: some View {
        Button("Reset Configuration to Defaults", role: .destructive) {
            resetConfiguration()
            selectedModelID = configurationStore.configuration.selectedModelID
        }
        .controlSize(.small)
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 14)
        .padding(.vertical, 14)
    }

    private var selectedWorkers: [DeviceProfile] {
        selectedWorkerIDs.compactMap { id in
            workerDirectory.discoveredWorkers.first { $0.id == id }
        }
    }

    private func setWorker(_ id: DeviceID, selected: Bool) {
        if selected {
            guard !selectedWorkerIDs.contains(id) else { return }
            selectedWorkerIDs.append(id)
        } else {
            selectedWorkerIDs.removeAll { $0 == id }
        }
    }

    private func pipelineChip(_ title: String, role: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(role)
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.secondary)
                .textCase(.uppercase)
            Text(title)
                .font(.caption)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Color.accentColor.opacity(0.12))
        .clipShape(RoundedRectangle(cornerRadius: 7))
    }
}

// MARK: - Inspector section primitives

private struct InspectorSection<Content: View, Trailing: View>: View {
    let title: String
    let systemImage: String
    let storageKey: String
    let defaultExpanded: Bool
    @ViewBuilder let trailing: () -> Trailing
    @ViewBuilder let content: () -> Content

    @AppStorage private var isExpanded: Bool

    init(
        title: String,
        systemImage: String,
        storageKey: String,
        defaultExpanded: Bool,
        @ViewBuilder trailing: @escaping () -> Trailing,
        @ViewBuilder content: @escaping () -> Content
    ) {
        self.title = title
        self.systemImage = systemImage
        self.storageKey = storageKey
        self.defaultExpanded = defaultExpanded
        self.trailing = trailing
        self.content = content
        self._isExpanded = AppStorage(wrappedValue: defaultExpanded, storageKey)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header
            if isExpanded {
                content()
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 14)
                    .padding(.bottom, 12)
                    .padding(.top, 2)
            }
        }
    }

    private var header: some View {
        Button {
            withAnimation(.easeInOut(duration: 0.15)) {
                isExpanded.toggle()
            }
        } label: {
            HStack(spacing: 6) {
                Image(systemName: "chevron.right")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .rotationEffect(.degrees(isExpanded ? 90 : 0))
                    .frame(width: 10)
                Image(systemName: systemImage)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(width: 16)
                Text(title)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .textCase(.uppercase)
                Spacer()
                trailing()
            }
            .contentShape(Rectangle())
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
        }
        .buttonStyle(.plain)
    }
}

private struct MaxTokensEditor: View {
    @Binding var maxTokens: Int?
    @State private var draftValue: String = ""

    private static let defaultLimitedValue = 512

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Toggle(isOn: Binding(
                get: { maxTokens == nil },
                set: { isUnlimited in
                    if isUnlimited {
                        maxTokens = nil
                    } else {
                        let parsed = Int(draftValue).flatMap { $0 > 0 ? $0 : nil }
                        maxTokens = parsed ?? Self.defaultLimitedValue
                        draftValue = String(maxTokens ?? Self.defaultLimitedValue)
                    }
                }
            )) {
                Text("Unlimited")
                    .font(.callout)
            }
            .toggleStyle(.switch)

            HStack(spacing: 8) {
                Text("Max tokens")
                    .font(.callout)
                    .foregroundStyle(maxTokens == nil ? .secondary : .primary)
                Spacer(minLength: 8)
                TextField("512", text: $draftValue)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 90)
                    .disabled(maxTokens == nil)
                    .onSubmit(commitDraft)
                    .onChange(of: draftValue) { _, _ in commitDraft() }
            }

            Text("Cap on tokens generated per response. Generation always stops at the model's end-of-text token.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .onAppear {
            draftValue = maxTokens.map(String.init) ?? String(Self.defaultLimitedValue)
        }
        .onChange(of: maxTokens) { _, newValue in
            if let newValue {
                let asString = String(newValue)
                if draftValue != asString { draftValue = asString }
            }
        }
    }

    private func commitDraft() {
        guard maxTokens != nil else { return }
        if let parsed = Int(draftValue), parsed > 0 {
            if maxTokens != parsed { maxTokens = parsed }
        }
    }
}

private struct InspectorRow: View {
    let label: String
    let value: String

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(label)
                .font(.callout)
                .foregroundStyle(.secondary)
            Spacer(minLength: 8)
            Text(value)
                .font(.callout.monospacedDigit())
                .foregroundStyle(.primary)
                .lineLimit(1)
                .truncationMode(.middle)
                .textSelection(.enabled)
        }
    }
}

// MARK: - Reusable inspector helpers

private struct StatusBadge: View {
    let text: String
    let isLive: Bool

    var body: some View {
        HStack(spacing: 5) {
            Circle()
                .fill(isLive ? Color.green : Color.secondary)
                .frame(width: 6, height: 6)
            Text(text)
                .font(.caption2.weight(.medium))
                .foregroundStyle(.secondary)
                .textCase(.uppercase)
        }
    }
}

private struct WorkerInspectorRow: View {
    let profile: DeviceProfile
    let isSelected: Bool
    let onToggle: (Bool) -> Void

    var body: some View {
        Toggle(isOn: Binding(get: { isSelected }, set: onToggle)) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Image(systemName: platformIcon)
                        .font(.caption)
                        .foregroundStyle(platformColor)
                        .frame(width: 14)
                    Text(profile.displayName)
                        .font(.callout.weight(.medium))
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer(minLength: 6)
                    Text(specLabel)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                HStack(spacing: 12) {
                    metric(systemImage: "bolt.fill", value: String(format: "%.1f", profile.computeScore))
                    metric(systemImage: "thermometer", value: thermalLabel)
                    metric(systemImage: BatterySystemImage.name(for: profile.batteryLevel), value: batteryLabel)
                }
                .padding(.leading, 20)
            }
        }
        .toggleStyle(.checkbox)
        .padding(.vertical, 2)
    }

    private var specLabel: String {
        "\(profile.platform.rawValue) · \(ByteCountFormatter.string(fromByteCount: Int64(profile.usableMemoryBytes), countStyle: .memory))"
    }

    private var platformIcon: String {
        switch profile.platform {
        case .macOS: return "desktopcomputer"
        case .iOS:
            return profile.displayName.lowercased().contains("ipad") ? "ipad" : "iphone"
        default: return "cpu"
        }
    }

    private var platformColor: Color {
        switch profile.platform {
        case .macOS: return .blue
        case .iOS: return .orange
        default: return .secondary
        }
    }

    private var thermalLabel: String {
        (profile.thermalState ?? DeviceThermalState(score: profile.thermalScore)).displayName
    }

    private var batteryLabel: String {
        guard let batteryLevel = profile.batteryLevel else {
            return "—"
        }
        return percent(batteryLevel)
    }

    private func metric(systemImage: String, value: String) -> some View {
        HStack(spacing: 3) {
            Image(systemName: systemImage)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
        }
    }

    private func percent(_ value: Double) -> String {
        "\(Int((value * 100).rounded()))%"
    }
}
#endif

// MARK: - Header bar

private var headerBar: some View {
        HStack(spacing: 8) {
            Text(currentConversationTitle)
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.primary)
                .lineLimit(1)
            Spacer()
            NetworkStatusButton(selectedWorkerIDs: selectedWorkerIDsBinding)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 5)
    }

    // MARK: - Chat area

    private var chatArea: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(spacing: 2) {
                    ForEach(currentTurns) { turn in
                        ChatTurnView(turn: turn, loadingState: loadingStateFor(turn))
                            .id(turn.id)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.bottom, 8)
            }
            .onChange(of: orchestrator.generatedText) { _, text in
                updateLastTurnResponse(text)
                scrollToBottom(proxy: proxy)
            }
            .onChange(of: orchestrator.phase) { _, phase in
                if phase == .idle || phase == .error {
                    finalizeLastTurn()
                }
                scrollToBottom(proxy: proxy)
            }
        }
    }

    // MARK: - Bottom bar

    private var bottomBar: some View {
        VStack(spacing: 0) {
            configBar
                .padding(.horizontal, 12)
                .padding(.top, 10)
                .padding(.bottom, 6)
            inputBar
                .padding(.horizontal, 12)
                .padding(.bottom, 10)
        }
    }

    private var configBar: some View {
        HStack(alignment: .top, spacing: 10) {
            ModelSelectorButton(selectedModelID: $selectedModelID)
            if let metrics = orchestrator.generationMetrics {
                GenerationThroughputBadge(metrics: metrics)
            }
            Spacer(minLength: 0)
        }
    }

    private var inputBar: some View {
        HStack(alignment: .bottom, spacing: 8) {
            TextField("Message…", text: $inputText, axis: .vertical)
                .textFieldStyle(.plain)
                .lineLimit(1...5)
                .focused($isMessageFieldFocused)
                .submitLabel(.send)
                .onSubmit(sendMessage)
                .padding(.vertical, 8)
                .padding(.horizontal, 10)
                .background(Color.secondary.opacity(0.08))
                .clipShape(RoundedRectangle(cornerRadius: 10))
                #if os(iOS)
                .textInputAutocapitalization(.sentences)
                #endif

            if orchestrator.phase != .idle && orchestrator.phase != .error {
                Button { orchestrator.cancel() } label: {
                    Image(systemName: "stop.circle.fill")
                        .font(.title2)
                        .foregroundStyle(.red)
                }
            } else {
                Button(action: sendMessage) {
                    Image(systemName: "arrow.up.circle.fill")
                        .font(.title2)
                        .foregroundStyle(canSend ? Color.accentColor : Color.secondary.opacity(0.4))
                }
                .disabled(!canSend)
            }
        }
    }

    // MARK: - Actions

    private var canSend: Bool {
        let trimmed = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        guard !selectedModelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return false }
        // `.onDemand` models stream their weights during the run, so they are ready without a full local cache.
        switch modelManager.states[selectedModelID] {
        case .cached, .onDemand: break
        default: return false
        }
        guard orchestrator.phase == .idle || orchestrator.phase == .error else { return false }
        return true
    }

    private var deleteConfirmationPresented: Binding<Bool> {
        Binding(
            get: { !pendingDeleteIDs.isEmpty },
            set: { isPresented in
                if !isPresented {
                    pendingDeleteIDs = []
                }
            }
        )
    }

    private func sendMessage() {
        let text = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard canSend, !text.isEmpty else { return }
        inputText = ""

        chatHistory.beginUserTurn(userMessage: text)

        let workers = configurationStore.configuration.selectedWorkerProfiles(
            from: workerDirectory.discoveredWorkers
        )
        orchestrator.maxTokens = configurationStore.configuration.maxTokens
        orchestrator.run(
            prompt: text,
            workers: workers,
            localProfile: workerDirectory.localProfile,
            modelID: selectedModelID
        )
    }

    private func updateLastTurnResponse(_ text: String) {
        chatHistory.updateActiveTurnResponse(text)
    }

    private func finalizeLastTurn() {
        chatHistory.finishActiveTurn(error: orchestrator.lastError)
    }

    private func scrollToBottom(proxy: ScrollViewProxy) {
        guard let last = currentTurns.last else { return }
        withAnimation(.easeOut(duration: 0.2)) {
            proxy.scrollTo(last.id, anchor: .bottom)
        }
    }

    private func initModelSelection() {
        let stored = configurationStore.configuration.selectedModelID
        if DistributedModelCatalog.contains(stored) {
            selectedModelID = stored
        } else if !stored.isEmpty {
            selectedModelID = stored
        } else {
            selectedModelID = DistributedModelCatalog.defaultModelID
        }
    }

    private func setupView() {
        initModelSelection()
        chatHistory.loadConversationsIfNeeded()
        modelManager.refreshCacheState(for: selectedModelID)
    }

    private func loadingStateFor(_ turn: ChatTurn) -> ChatLoadingState? {
        guard chatHistory.selectedConversationID == chatHistory.activeGenerationConversationID,
              turn.id == currentTurns.last?.id,
              turn.isStreaming,
              turn.response.isEmpty
        else { return nil }
        let loadingPhases: [OrchestratorPhase] = [.planning, .syncingCache, .loadingShard, .connecting]
        guard loadingPhases.contains(orchestrator.phase) else { return nil }
        return ChatLoadingState(
            phase: orchestrator.phase,
            progress: orchestrator.shardLoadProgress,
            detailText: orchestrator.loadDetailText
        )
    }

    private var currentConversationTitle: String {
        guard let conversation = currentConversation else { return "New Chat" }
        return conversation.title
    }

    private var currentConversation: ChatConversation? {
        chatHistory.currentConversation
    }

    private var currentTurns: [ChatTurn] {
        currentConversation?.turns ?? []
    }

    private func startNewConversation() {
        chatHistory.startNewConversation()
        inputText = ""
        focusMessageField()
    }

    private func focusMessageField() {
        DispatchQueue.main.async {
            isMessageFieldFocused = true
        }
    }
}

// MARK: - Chat loading state

struct ChatLoadingState {
    let phase: OrchestratorPhase
    let progress: Double?
    let detailText: String?
}

// MARK: - Conversation history store

@MainActor
final class ChatHistoryStore: ObservableObject {
    @Published private(set) var conversations: [ChatConversation] = []
    @Published var selectedConversationIDs: Set<ChatConversation.ID> = []
    @Published private(set) var selectedConversationID: ChatConversation.ID?
    @Published private(set) var activeGenerationConversationID: ChatConversation.ID?

    nonisolated private static let conversationsStorageKey = "colony.chat.conversations.v1"
    nonisolated private static let apiDuplicateWindow: TimeInterval = 5

    private let userDefaults: UserDefaults
    private let storageKey: String

    init(
        userDefaults: UserDefaults = .standard,
        storageKey: String = ChatHistoryStore.conversationsStorageKey
    ) {
        self.userDefaults = userDefaults
        self.storageKey = storageKey
        loadConversationsIfNeeded()
    }

    var currentConversation: ChatConversation? {
        guard let selectedConversationID,
              let index = conversationIndex(for: selectedConversationID)
        else { return nil }
        return conversations[index]
    }

    func applySidebarSelection(_ ids: Set<ChatConversation.ID>) {
        selectedConversationIDs = ids
        reconcileFocusedConversation()
    }

    func selectConversation(_ id: ChatConversation.ID?) {
        if let id {
            selectedConversationIDs = [id]
            selectedConversationID = id
        } else {
            selectedConversationIDs = []
            selectedConversationID = nil
        }
    }

    @discardableResult
    func beginUserTurn(userMessage: String) -> ChatConversation.ID {
        let conversationID = ensureConversationForSending(firstMessage: userMessage)
        appendTurn(ChatTurn(userMessage: userMessage), to: conversationID)
        activeGenerationConversationID = conversationID
        persistConversations()
        return conversationID
    }

    @discardableResult
    func beginAPITurn(userMessage: String) -> ChatConversation.ID {
        if let id = reuseRecentAPITurn(userMessage: userMessage) {
            return id
        }

        let conversation = ChatConversation(title: title(for: userMessage))
        conversations.insert(conversation, at: 0)
        selectConversation(conversation.id)
        appendTurn(ChatTurn(userMessage: userMessage), to: conversation.id)
        activeGenerationConversationID = conversation.id
        persistConversations()
        return conversation.id
    }

    private func reuseRecentAPITurn(userMessage: String) -> ChatConversation.ID? {
        let now = Date()
        guard let index = conversations.firstIndex(where: { conversation in
            guard now.timeIntervalSince(conversation.createdAt) <= Self.apiDuplicateWindow,
                  conversation.turns.count == 1,
                  let turn = conversation.turns.first,
                  turn.userMessage == userMessage
            else { return false }
            return turn.isStreaming || turn.response.isEmpty || turn.error != nil
        }) else { return nil }

        var conversation = conversations.remove(at: index)
        conversation.updatedAt = now
        conversation.turns[0].response = ""
        conversation.turns[0].isStreaming = true
        conversation.turns[0].error = nil
        conversations.insert(conversation, at: 0)
        selectConversation(conversation.id)
        activeGenerationConversationID = conversation.id
        persistConversations()
        return conversation.id
    }

    func updateActiveTurnResponse(_ text: String) {
        guard let id = activeGenerationConversationID ?? selectedConversationID else { return }
        updateTurnResponse(text, conversationID: id)
    }

    func updateTurnResponse(_ text: String, conversationID id: ChatConversation.ID) {
        guard let index = conversationIndex(for: id),
              !conversations[index].turns.isEmpty
        else { return }

        var conversation = conversations[index]
        conversation.turns[conversation.turns.count - 1].response = text
        conversation.updatedAt = Date()
        conversations[index] = conversation
    }

    func finishActiveTurn(error: String? = nil) {
        guard let id = activeGenerationConversationID ?? selectedConversationID else { return }
        finishTurn(conversationID: id, error: error)
    }

    func finishTurn(conversationID id: ChatConversation.ID, error: String? = nil) {
        guard let index = conversationIndex(for: id),
              !conversations[index].turns.isEmpty
        else { return }

        var conversation = conversations[index]
        conversation.turns[conversation.turns.count - 1].isStreaming = false
        if let error {
            conversation.turns[conversation.turns.count - 1].error = error
        }
        conversation.updatedAt = Date()
        conversations[index] = conversation
        if activeGenerationConversationID == id {
            activeGenerationConversationID = nil
        }
        persistConversations()
    }

    func startNewConversation() {
        selectConversation(nil)
    }

    func deleteConversation(_ id: ChatConversation.ID) {
        deleteConversations([id])
    }

    func deleteConversations(_ ids: Set<ChatConversation.ID>) {
        guard !ids.isEmpty else { return }
        conversations.removeAll { ids.contains($0.id) }
        if let activeGenerationConversationID, ids.contains(activeGenerationConversationID) {
            self.activeGenerationConversationID = nil
        }
        selectedConversationIDs.subtract(ids)
        let validIDs = Set(conversations.map(\.id))
        selectedConversationIDs = selectedConversationIDs.intersection(validIDs)
        reconcileFocusedConversation()
        if selectedConversationIDs.isEmpty, let fallback = conversations.first?.id {
            selectConversation(fallback)
        }
        persistConversations()
    }

    func loadConversationsIfNeeded() {
        guard conversations.isEmpty else { return }
        guard let data = userDefaults.data(forKey: storageKey),
              var stored = try? JSONDecoder().decode([ChatConversation].self, from: data)
        else { return }

        for conversationIndex in stored.indices {
            for turnIndex in stored[conversationIndex].turns.indices {
                stored[conversationIndex].turns[turnIndex].isStreaming = false
            }
        }
        let sorted = stored.sorted { $0.updatedAt > $1.updatedAt }
        conversations = deduplicatedRecentAPIRetries(sorted)
        if conversations.count != sorted.count {
            persistConversations()
        }
        selectConversation(nil)
    }

    private func deduplicatedRecentAPIRetries(_ stored: [ChatConversation]) -> [ChatConversation] {
        var result: [ChatConversation] = []
        for conversation in stored {
            let isDuplicate = result.contains { existing in
                recentRetryDuplicate(existing, conversation)
            }
            if !isDuplicate {
                result.append(conversation)
            }
        }
        return result
    }

    private func recentRetryDuplicate(_ lhs: ChatConversation, _ rhs: ChatConversation) -> Bool {
        guard lhs.turns.count == 1,
              rhs.turns.count == 1,
              let lhsTurn = lhs.turns.first,
              let rhsTurn = rhs.turns.first,
              lhsTurn.userMessage == rhsTurn.userMessage
        else { return false }

        let createdDelta = abs(lhs.createdAt.timeIntervalSince(rhs.createdAt))
        guard createdDelta <= Self.apiDuplicateWindow else { return false }
        return retryLike(lhsTurn) || retryLike(rhsTurn)
    }

    private func retryLike(_ turn: ChatTurn) -> Bool {
        turn.isStreaming || turn.response.isEmpty || turn.error != nil
    }

    private func ensureConversationForSending(firstMessage: String) -> ChatConversation.ID {
        if let selectedConversationID,
           conversationIndex(for: selectedConversationID) != nil {
            return selectedConversationID
        }

        let conversation = ChatConversation(title: title(for: firstMessage))
        conversations.insert(conversation, at: 0)
        selectConversation(conversation.id)
        return conversation.id
    }

    private func reconcileFocusedConversation() {
        if selectedConversationIDs.isEmpty {
            selectedConversationID = nil
        } else if selectedConversationIDs.count == 1 {
            selectedConversationID = selectedConversationIDs.first
        } else if let selectedConversationID, selectedConversationIDs.contains(selectedConversationID) {
            return
        } else {
            selectedConversationID = selectedConversationIDs.first
        }
    }

    private func appendTurn(_ turn: ChatTurn, to id: ChatConversation.ID) {
        guard let index = conversationIndex(for: id) else { return }
        var conversation = conversations[index]
        conversation.turns.append(turn)
        conversation.updatedAt = Date()
        conversations[index] = conversation
        moveConversationToTop(id)
    }

    private func moveConversationToTop(_ id: ChatConversation.ID) {
        guard let index = conversationIndex(for: id), index != 0 else { return }
        let conversation = conversations.remove(at: index)
        conversations.insert(conversation, at: 0)
    }

    private func conversationIndex(for id: ChatConversation.ID) -> Int? {
        conversations.firstIndex { $0.id == id }
    }

    private func title(for message: String) -> String {
        let singleLine = message
            .replacingOccurrences(of: "\n", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard singleLine.count > 44 else { return singleLine }
        let end = singleLine.index(singleLine.startIndex, offsetBy: 44)
        return "\(singleLine[..<end])..."
    }

    private func persistConversations() {
        let conversationsToStore = conversations.filter { !$0.turns.isEmpty }
        guard let data = try? JSONEncoder().encode(conversationsToStore) else { return }
        userDefaults.set(data, forKey: storageKey)
    }
}

// MARK: - Conversation model

struct ChatConversation: Identifiable, Codable, Equatable {
    let id: UUID
    var title: String
    var createdAt: Date
    var updatedAt: Date
    var turns: [ChatTurn]

    init(
        id: UUID = UUID(),
        title: String,
        createdAt: Date = Date(),
        updatedAt: Date = Date(),
        turns: [ChatTurn] = []
    ) {
        self.id = id
        self.title = title
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.turns = turns
    }
}

// MARK: - Chat turn model

struct ChatTurn: Identifiable, Codable, Equatable {
    let id: UUID
    let userMessage: String
    var response: String = ""
    var isStreaming: Bool = true
    var error: String?

    init(
        id: UUID = UUID(),
        userMessage: String,
        response: String = "",
        isStreaming: Bool = true,
        error: String? = nil
    ) {
        self.id = id
        self.userMessage = userMessage
        self.response = response
        self.isStreaming = isStreaming
        self.error = error
    }
}

#if os(macOS)
private struct ConversationSidebarRow: View {
    let conversation: ChatConversation
    let isSelected: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text(conversation.title)
                    .font(.subheadline.weight(isSelected ? .semibold : .medium))
                    .foregroundStyle(.primary)
                    .lineLimit(1)
                Spacer(minLength: 4)
                Text(relativeDate)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            if let preview {
                Text(preview)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }
        }
        .padding(.vertical, 4)
    }

    private var preview: String? {
        conversation.turns.last?.response.isEmpty == false
            ? conversation.turns.last?.response
            : conversation.turns.last?.userMessage
    }

    private var relativeDate: String {
        let formatter = RelativeDateTimeFormatter()
        formatter.unitsStyle = .abbreviated
        return formatter.localizedString(for: conversation.updatedAt, relativeTo: Date())
    }
}
#endif

// MARK: - Chat turn view

private struct ChatTurnView: View {
    let turn: ChatTurn
    var loadingState: ChatLoadingState? = nil
    @State private var cursorVisible = true

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            userBubble
            if !turn.response.isEmpty || turn.isStreaming || turn.error != nil {
                assistantBubble
            }
        }
        .padding(.vertical, 4)
    }

    private var userBubble: some View {
        HStack {
            Spacer(minLength: 48)
            Text(turn.userMessage)
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(Color.accentColor)
                .foregroundStyle(.white)
                .clipShape(RoundedRectangle(cornerRadius: 16))
                .textSelection(.enabled)
        }
    }

    private var assistantBubble: some View {
        HStack(alignment: .bottom, spacing: 6) {
            VStack(alignment: .leading, spacing: 4) {
                if let err = turn.error {
                    Text(err)
                        .font(.callout)
                        .foregroundStyle(.red)
                        .textSelection(.enabled)
                } else if turn.response.isEmpty && turn.isStreaming {
                    if let state = loadingState {
                        ModelLoadingView(state: state)
                    } else {
                        TypingIndicator()
                    }
                } else {
                    responseText
                        .font(.callout)
                        .textSelection(.enabled)
                        .task(id: turn.isStreaming) {
                            guard turn.isStreaming else {
                                cursorVisible = true
                                return
                            }
                            while !Task.isCancelled {
                                try? await Task.sleep(for: .milliseconds(500))
                                cursorVisible.toggle()
                            }
                        }
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(Color.secondary.opacity(0.1))
            .clipShape(RoundedRectangle(cornerRadius: 16))

            Spacer(minLength: 48)
        }
    }

    private var responseText: some View {
        HStack(alignment: .lastTextBaseline, spacing: 0) {
            Text(turn.response)
            if turn.isStreaming {
                Text("▍")
                    .foregroundStyle(Color.secondary.opacity(cursorVisible ? 0.7 : 0))
            }
        }
    }
}

private struct TypingIndicator: View {
    @State private var phase = 0

    var body: some View {
        HStack(spacing: 4) {
            ForEach(0..<3) { i in
                Circle()
                    .fill(Color.secondary.opacity(i == phase ? 0.8 : 0.3))
                    .frame(width: 6, height: 6)
                    .animation(.easeInOut(duration: 0.3).delay(Double(i) * 0.1), value: phase)
            }
        }
        .task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(400))
                phase = (phase + 1) % 3
            }
        }
    }
}

// MARK: - Model loading progress view

private struct ModelLoadingView: View {
    let state: ChatLoadingState

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                if let p = state.progress {
                    ProgressView(value: p)
                        .frame(width: 110)
                        .tint(.accentColor)
                    Text("\(Int((p * 100).rounded()))%")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                } else {
                    ProgressView()
                        .controlSize(.mini)
                }
                Text(state.phase.rawValue)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            if let detail = state.detailText {
                Text(detail)
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.tertiary)
            }
        }
        .padding(.vertical, 2)
    }
}

// MARK: - Generation throughput badge

private struct GenerationThroughputBadge: View {
    let metrics: GenerationThroughput

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: "speedometer")
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(rateText)
                .font(.caption.monospacedDigit().weight(.medium))
                .foregroundStyle(.primary)
            if metrics.isActive {
                Circle()
                    .fill(Color.green)
                    .frame(width: 6, height: 6)
            }
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 5)
        .background(Color.secondary.opacity(0.1))
        .clipShape(Capsule())
        .help("End-to-end generation throughput across coordinator and selected workers")
    }

    private var rateText: String {
        let rate = metrics.tokensPerSecond
        if rate >= 100 {
            return "\(Int(rate.rounded())) tok/s"
        }
        return String(format: "%.1f tok/s", rate)
    }
}

// MARK: - Model selector button

private struct ModelSelectorButton: View {
    @Binding var selectedModelID: String
    @EnvironmentObject private var store: ModelManagerStore
    @State private var showSheet = false

    var body: some View {
        Button {
            showSheet = true
        } label: {
            HStack(spacing: 7) {
                Circle()
                    .fill(statusColor)
                    .frame(width: 7, height: 7)
                Text(displayName)
                    .font(.subheadline)
                    .foregroundStyle(.primary)
                    .lineLimit(1)
                Image(systemName: "chevron.down")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(Color.secondary.opacity(0.12))
            .clipShape(Capsule())
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .help(selectedModelID.isEmpty ? "Choose a model" : selectedModelID)
        .sheet(isPresented: $showSheet, onDismiss: refreshCacheStatus) {
            ModelManagerView(selectedModelID: $selectedModelID)
        }
        .onAppear(perform: refreshCacheStatus)
        .onChange(of: selectedModelID) { _, _ in refreshCacheStatus() }
    }

    private var displayName: String {
        if let entry = DistributedModelCatalog.entries.first(where: { $0.modelID == selectedModelID }) {
            return entry.displayName
        }
        if selectedModelID.isEmpty { return "Select model…" }
        return selectedModelID.split(separator: "/").last.map(String.init) ?? selectedModelID
    }

    private var statusColor: Color {
        switch store.states[selectedModelID] {
        case .cached, .onDemand:
            return .green
        case .checking:
            return .secondary
        case .downloading:
            return .accentColor
        case .partial:
            return .yellow
        case .failed:
            return .orange
        default:
            return Color.secondary.opacity(0.35)
        }
    }

    private func refreshCacheStatus() {
        guard !selectedModelID.isEmpty else {
            return
        }
        store.refreshCacheState(for: selectedModelID)
    }
}
