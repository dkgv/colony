import Combine
import Foundation
import SwiftUI

struct ModelManagerView: View {
    @Binding var selectedModelID: String
    @EnvironmentObject private var store: ModelManagerStore
    @Environment(\.dismiss) private var dismiss
    @State private var customInput: String = ""
    @State private var catalogFilter: String = ""
    @FocusState private var customFieldFocused: Bool

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 24) {
                    if !libraryItems.isEmpty {
                        librarySection
                        catalogDivider
                    }
                    VStack(alignment: .leading, spacing: 24) {
                        customSection
                        predefinedSearchSection
                        ForEach(filteredFamilyGroups, id: \.family) { group in
                            familySection(group)
                        }
                        if filteredFamilyGroups.isEmpty {
                            Text("No matching models")
                                .font(.subheadline)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 14)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .navigationTitle("Models")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
        .onAppear {
            store.refreshCacheStates()
            if !selectedModelID.isEmpty, !DistributedModelCatalog.contains(selectedModelID) {
                customInput = selectedModelID
                store.refreshCacheState(for: selectedModelID)
            }
        }
        .onChange(of: customInput) { _, value in
            let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                store.refreshCacheState(for: trimmed)
            }
        }
        #if os(macOS)
        .frame(minWidth: 560, minHeight: 520)
        #endif
    }

    // MARK: - Custom HF section (pinned at top)

    @ViewBuilder
    private var customSection: some View {
        let trimmed = customInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let canDownload = !trimmed.isEmpty
        let cacheState = store.states[trimmed] ?? .notCached

        VStack(alignment: .leading, spacing: 8) {
            sectionHeader("Download from Hugging Face")
            HStack(spacing: 8) {
                customRepoField(canDownload: canDownload, trimmed: trimmed)
                customDownloadButton(cacheState, modelID: trimmed, canDownload: canDownload)
            }
            if case .downloading(let progress, let detail) = cacheState {
                downloadProgressRow(progress: progress, detail: detail)
            }
            if case .partial(let progress) = cacheState {
                downloadProgressRow(progress: progress, detail: nil)
            }
            if case .failed(let message) = cacheState {
                Text(message)
                    .font(.caption2)
                    .foregroundStyle(.orange)
                    .lineLimit(2)
            }
            Text("Enter an MLX-compatible repo ID.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    // MARK: - Library (downloaded / in-progress)

    private struct LibraryItem: Identifiable {
        let modelID: String
        let displayName: String
        let cacheState: ModelManagerStore.CacheState
        var id: String { modelID }
    }

    private var libraryItems: [LibraryItem] {
        let entries: [LibraryItem] = store.states.compactMap { modelID, state in
            switch state {
            case .cached, .downloading, .partial:
                return LibraryItem(
                    modelID: modelID,
                    displayName: libraryDisplayName(for: modelID),
                    cacheState: state
                )
            case .notCached, .onDemand, .checking, .deleting, .failed:
                return nil
            }
        }
        return entries.sorted { lhs, rhs in
            let lhsRank = libraryRank(lhs.cacheState)
            let rhsRank = libraryRank(rhs.cacheState)
            if lhsRank != rhsRank { return lhsRank < rhsRank }
            return lhs.displayName.localizedStandardCompare(rhs.displayName) == .orderedAscending
        }
    }

    private func libraryRank(_ state: ModelManagerStore.CacheState) -> Int {
        switch state {
        case .downloading: return 0
        case .partial:     return 1
        case .cached:      return 2
        case .onDemand:    return 3
        default:           return 3
        }
    }

    private func libraryDisplayName(for modelID: String) -> String {
        if let entry = DistributedModelCatalog.entries.first(where: { $0.modelID == modelID }) {
            return entry.displayName
        }
        return modelID.split(separator: "/").last.map(String.init) ?? modelID
    }

    private var librarySection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "internaldrive.fill")
                    .font(.caption)
                    .foregroundStyle(.green)
                Text("Your Models")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.primary)
                Text("\(libraryItems.count)")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 1)
                    .background(Color.secondary.opacity(0.15), in: Capsule())
                Spacer()
            }
            VStack(spacing: 6) {
                ForEach(libraryItems) { item in
                    libraryRow(item)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 8)
                        .background(Color.secondary.opacity(0.06), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                }
            }
        }
        .padding(12)
        .background(Color.secondary.opacity(0.08), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.secondary.opacity(0.15), lineWidth: 1)
        )
    }

    private var catalogDivider: some View {
        HStack(spacing: 10) {
            VStack { Divider() }
            Text("Catalog")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                .textCase(.uppercase)
            VStack { Divider() }
        }
    }

    private func libraryRow(_ item: LibraryItem) -> some View {
        let isSelected = item.modelID == selectedModelID
        return HStack(spacing: 10) {
            Button {
                apply(item.modelID)
            } label: {
                HStack(spacing: 10) {
                    Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                        .foregroundStyle(isSelected ? Color.accentColor : Color.secondary.opacity(0.4))
                    VStack(alignment: .leading, spacing: 2) {
                        Text(item.displayName)
                            .font(.subheadline)
                            .foregroundStyle(.primary)
                        Text(item.modelID)
                            .font(.caption.monospaced())
                            .foregroundStyle(.tertiary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        if case .downloading(let progress, let detail) = item.cacheState {
                            downloadProgressRow(progress: progress, detail: detail)
                                .padding(.top, 2)
                        } else if case .partial(let progress) = item.cacheState {
                            downloadProgressRow(progress: progress, detail: nil)
                                .padding(.top, 2)
                        }
                    }
                    Spacer(minLength: 8)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            cacheBadge(item.cacheState, modelID: item.modelID)
        }
        .swipeActions(edge: .trailing, allowsFullSwipe: false) {
            if hasLocalFiles(item.cacheState) {
                Button(role: .destructive) {
                    store.delete(item.modelID)
                } label: {
                    Label("Delete", systemImage: "trash")
                }
            }
        }
        .contextMenu {
            if hasLocalFiles(item.cacheState) {
                Button(role: .destructive) {
                    store.delete(item.modelID)
                } label: {
                    Label(item.cacheState == .cached ? "Delete Download" : "Delete Partial Download", systemImage: "trash")
                }
            }
        }
    }

    private var predefinedSearchSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            sectionHeader("Predefined Models")
            TextField("Search predefined models", text: $catalogFilter)
                .textFieldStyle(.roundedBorder)
                .autocorrectionDisabled()
                #if os(iOS)
                .textInputAutocapitalization(.never)
                #endif
        }
    }

    private func familySection(_ group: FamilyGroup) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            sectionHeader(familyDisplayName(group.family))
            VStack(spacing: 8) {
                ForEach(group.entries) { entry in
                    catalogRow(entry)
                }
            }
        }
    }

    private func sectionHeader(_ title: String) -> some View {
        Text(title)
            .font(.caption.weight(.semibold))
            .foregroundStyle(.secondary)
    }

    private func customRepoField(canDownload: Bool, trimmed: String) -> some View {
        TextField("org/model-name-4bit", text: $customInput)
            .textFieldStyle(.roundedBorder)
            .font(.subheadline.monospaced())
            .autocorrectionDisabled()
            .focused($customFieldFocused)
            .frame(maxWidth: .infinity)
            #if os(iOS)
            .textInputAutocapitalization(.never)
            #endif
            .onSubmit {
                if canDownload { downloadCustom(trimmed) }
            }
    }

    @ViewBuilder
    private func customDownloadButton(
        _ state: ModelManagerStore.CacheState,
        modelID: String,
        canDownload: Bool
    ) -> some View {
        switch state {
        case .onDemand:
            Button {
                apply(modelID)
            } label: {
                customDownloadButtonLabel(
                    "Use with workers",
                    systemImage: "network",
                    isEnabled: !modelID.isEmpty
                )
            }
            .disabled(modelID.isEmpty)
            .buttonStyle(.plain)
            .frame(width: 168, alignment: .trailing)
        case .cached:
            HStack(spacing: 6) {
                Button {
                    apply(modelID)
                } label: {
                    customDownloadButtonLabel("Downloaded", systemImage: "checkmark.circle.fill", isEnabled: !modelID.isEmpty)
                }
                .disabled(modelID.isEmpty)
                .buttonStyle(.plain)
                customTrashButton(modelID)
            }
            .frame(width: 168, alignment: .trailing)
        case .partial:
            HStack(spacing: 6) {
                Button {
                    downloadCustom(modelID)
                } label: {
                    customDownloadButtonLabel("Resume", systemImage: "arrow.down.circle", isEnabled: canDownload)
                }
                .disabled(!canDownload)
                .buttonStyle(.plain)
                customTrashButton(modelID)
            }
            .frame(width: 168, alignment: .trailing)
        case .deleting:
            ProgressView().controlSize(.mini)
                .frame(width: 168, alignment: .center)
        case .checking:
            ProgressView()
                .controlSize(.mini)
                .frame(width: 168, alignment: .center)
        case .downloading:
            Button {
                store.cancelDownload(modelID)
            } label: {
                customDownloadButtonLabel("Cancel", systemImage: "stop.circle.fill", isEnabled: true)
            }
            .buttonStyle(.plain)
            .frame(width: 168, alignment: .trailing)
        case .failed, .notCached:
            Button {
                downloadCustom(modelID)
            } label: {
                customDownloadButtonLabel("Download", systemImage: "arrow.down.circle", isEnabled: canDownload)
            }
            .disabled(!canDownload)
            .buttonStyle(.plain)
            .frame(width: 168, alignment: .trailing)
        }
    }

    private func customTrashButton(_ modelID: String) -> some View {
        Button(role: .destructive) {
            store.delete(modelID)
        } label: {
            Image(systemName: "trash")
                .font(.caption)
                .foregroundStyle(.secondary)
                .padding(.horizontal, 6)
                .padding(.vertical, 5)
                .background(Color.secondary.opacity(0.12))
                .clipShape(Capsule())
        }
        .buttonStyle(.plain)
        .help("Delete local files")
    }

    private func customDownloadButtonLabel(
        _ title: String,
        systemImage: String,
        isEnabled: Bool
    ) -> some View {
        Label(title, systemImage: systemImage)
            .font(.caption.weight(.semibold))
            .foregroundStyle(isEnabled ? Color.accentColor : Color.secondary)
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(Color.secondary.opacity(isEnabled ? 0.12 : 0.08))
            .clipShape(Capsule())
            .opacity(isEnabled ? 1 : 0.6)
    }

    private func downloadCustom(_ id: String) {
        guard !id.isEmpty else { return }
        selectedModelID = id
        store.startDownload(id)
    }

    private func apply(_ id: String) {
        selectedModelID = id
        store.refreshCacheState(for: id)
        dismiss()
    }

    // MARK: - Catalog row

    private func catalogRow(_ entry: DistributedModelCatalogEntry) -> some View {
        let isSelected = entry.modelID == selectedModelID
        let cacheState = store.states[entry.modelID] ?? .notCached
        return HStack(spacing: 10) {
            Button {
                apply(entry.modelID)
            } label: {
                HStack(spacing: 10) {
                    Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                        .foregroundStyle(isSelected ? Color.accentColor : Color.secondary.opacity(0.4))
                    VStack(alignment: .leading, spacing: 2) {
                        Text(entry.displayName)
                            .font(.subheadline)
                            .foregroundStyle(.primary)
                        Text(entry.modelID)
                            .font(.caption.monospaced())
                            .foregroundStyle(.tertiary)
                            .lineLimit(1)
                        if case .downloading(let progress, let detail) = cacheState {
                            downloadProgressRow(progress: progress, detail: detail)
                                .padding(.top, 2)
                        } else if case .partial(let progress) = cacheState {
                            downloadProgressRow(progress: progress, detail: nil)
                                .padding(.top, 2)
                        }
                    }
                    Spacer(minLength: 8)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            cacheBadge(cacheState, modelID: entry.modelID)
        }
        .swipeActions(edge: .trailing, allowsFullSwipe: false) {
            if hasLocalFiles(cacheState) {
                Button(role: .destructive) {
                    store.delete(entry.modelID)
                } label: {
                    Label("Delete", systemImage: "trash")
                }
            }
        }
        .contextMenu {
            if hasLocalFiles(cacheState) {
                Button(role: .destructive) {
                    store.delete(entry.modelID)
                } label: {
                    Label(cacheState == .cached ? "Delete Download" : "Delete Partial Download", systemImage: "trash")
                }
            }
        }
    }

    private func downloadProgressRow(progress: Double, detail: String?) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 6) {
                ProgressView(value: progress)
                    .frame(maxWidth: 220)
                    .tint(.accentColor)
                Text("\(Int((progress * 100).rounded()))%")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            if let detail, !detail.isEmpty {
                Text(detail)
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.tertiary)
            }
        }
    }

    @ViewBuilder
    private func cacheBadge(_ state: ModelManagerStore.CacheState, modelID: String) -> some View {
        switch state {
        case .onDemand:
            Image(systemName: "network")
                .foregroundStyle(Color.accentColor)
                .help("Prepared per device when generation starts")
        case .cached:
            HStack(spacing: 6) {
                Image(systemName: "internaldrive.fill")
                    .foregroundStyle(.green)
                    .font(.caption)
                    .help("Downloaded")
                rowTrashButton(modelID, helpText: "Delete download")
            }
        case .partial:
            HStack(spacing: 6) {
                Button {
                    store.startDownload(modelID)
                } label: {
                    Image(systemName: "play.circle.fill")
                        .foregroundStyle(Color.accentColor)
                }
                .buttonStyle(.plain)
                .help("Resume download")
                rowTrashButton(modelID, helpText: "Delete partial download")
            }
        case .deleting:
            ProgressView().controlSize(.mini)
        case .checking:
            ProgressView()
                .controlSize(.mini)
                .help("Checking local files")
        case .downloading:
            Button {
                store.cancelDownload(modelID)
            } label: {
                Image(systemName: "stop.circle.fill")
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .help("Cancel download")
        case .failed(let message):
            Button {
                store.startDownload(modelID)
            } label: {
                Image(systemName: "arrow.clockwise.circle")
                    .foregroundStyle(.orange)
            }
            .buttonStyle(.plain)
            .help(message)
        case .notCached:
            Button {
                store.startDownload(modelID)
            } label: {
                Image(systemName: "arrow.down.circle")
                    .foregroundStyle(Color.accentColor)
            }
            .buttonStyle(.plain)
            .help("Download")
        }
    }

    private func hasLocalFiles(_ state: ModelManagerStore.CacheState) -> Bool {
        switch state {
        case .cached, .partial: return true
        default: return false
        }
    }

    private func rowTrashButton(_ modelID: String, helpText: String) -> some View {
        Button(role: .destructive) {
            store.delete(modelID)
        } label: {
            Image(systemName: "trash")
                .foregroundStyle(.secondary)
        }
        .buttonStyle(.plain)
        .help(helpText)
    }

    // MARK: - Grouping

    private struct FamilyGroup {
        let family: DistributedModelFamily
        let entries: [DistributedModelCatalogEntry]
    }

    private var familyGroups: [FamilyGroup] {
        let order: [DistributedModelFamily] = [.llama, .qwen2, .qwen3, .qwen35]
        let libraryIDs = Set(libraryItems.map(\.modelID))
        return order.compactMap { family in
            let entries = DistributedModelCatalog.entries.filter { entry in
                guard !libraryIDs.contains(entry.modelID) else { return false }
                return entry.family == family || (family == .qwen35 && entry.family == .qwen35MoE)
            }
            guard !entries.isEmpty else { return nil }
            return FamilyGroup(family: family, entries: entries)
        }
    }

    private var filteredFamilyGroups: [FamilyGroup] {
        let query = catalogFilter.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return familyGroups }

        return familyGroups.compactMap { group in
            let entries = group.entries
                .compactMap { entry -> (entry: DistributedModelCatalogEntry, score: Int)? in
                    guard let score = fuzzyMatchScore(query: query, entry: entry) else { return nil }
                    return (entry, score)
                }
                .sorted { lhs, rhs in
                    if lhs.score != rhs.score { return lhs.score > rhs.score }
                    return lhs.entry.displayName.localizedStandardCompare(rhs.entry.displayName) == .orderedAscending
                }
                .map(\.entry)
            guard !entries.isEmpty else { return nil }
            return FamilyGroup(family: group.family, entries: entries)
        }
    }

    private func fuzzyMatchScore(query: String, entry: DistributedModelCatalogEntry) -> Int? {
        let searchableFields = [
            entry.displayName,
            entry.modelID,
            familyDisplayName(entry.family)
        ]

        return searchableFields.compactMap { fuzzyMatchScore(query: query, text: $0) }.max()
    }

    private func fuzzyMatchScore(query: String, text: String) -> Int? {
        let normalizedQuery = Self.normalizedSearchText(query)
        let normalizedText = Self.normalizedSearchText(text)
        guard !normalizedQuery.isEmpty else { return 0 }
        guard !normalizedText.isEmpty else { return nil }

        if normalizedText == normalizedQuery { return 10_000 }
        if normalizedText.hasPrefix(normalizedQuery) { return 8_000 - normalizedText.count }
        if normalizedText.contains(normalizedQuery) { return 6_000 - normalizedText.count }

        let queryCharacters = Array(normalizedQuery)
        let textCharacters = Array(normalizedText)
        var queryIndex = 0
        var previousMatchIndex: Int?
        var gapPenalty = 0

        for textIndex in textCharacters.indices {
            guard queryIndex < queryCharacters.count else { break }
            if textCharacters[textIndex] == queryCharacters[queryIndex] {
                if let previousMatchIndex {
                    gapPenalty += textIndex - previousMatchIndex - 1
                } else {
                    gapPenalty += textIndex
                }
                previousMatchIndex = textIndex
                queryIndex += 1
            }
        }

        guard queryIndex == queryCharacters.count else { return nil }
        return 3_000 - gapPenalty - normalizedText.count
    }

    private static func normalizedSearchText(_ text: String) -> String {
        text
            .folding(options: [.caseInsensitive, .diacriticInsensitive], locale: .current)
            .filter { $0.isLetter || $0.isNumber }
    }

    private func familyDisplayName(_ family: DistributedModelFamily) -> String {
        switch family {
        case .llama:     return "Llama"
        case .qwen2:     return "Qwen 2.5"
        case .qwen3:     return "Qwen 3"
        case .qwen35:    return "Qwen 3.5 / 3.6"
        case .qwen35MoE: return "Qwen 3.5 / 3.6"
        }
    }
}

// MARK: - Store

@MainActor
final class ModelManagerStore: ObservableObject {
    enum CacheState: Equatable {
        case notCached
        case onDemand
        case checking
        case partial(progress: Double)
        case cached
        case deleting
        case downloading(progress: Double, detail: String?)
        case failed(String)
    }

    @Published private(set) var states: [String: CacheState] = [:]

    private static let inferenceFilePatterns = ["*.safetensors", "*.json", "*.jinja"]

    private var downloadTasks: [String: Task<Void, Never>] = [:]
    private var downloadTokens: [String: UUID] = [:]
    private var downloadRateBaselines: [String: DownloadRateBaseline] = [:]
    private var checkTasks: [String: Task<Void, Never>] = [:]

    private struct DownloadRateBaseline {
        var receivedBytes: Int64
        var date: Date
    }

    init(refreshOnInit: Bool = true) {
        if refreshOnInit {
            refreshCacheStates()
        }
    }

    func refreshCacheStates() {
        for entry in DistributedModelCatalog.entries {
            refreshCacheState(for: entry.modelID)
        }
    }

    func refreshCacheState(for modelID: String) {
        // Preserve in-flight downloads and surfaced failures.
        guard !modelID.isEmpty else { return }
        if modelID == Qwen36ExpertLayoutAdapter.repository {
            states[modelID] = .onDemand
            return
        }
        if case .downloading = states[modelID] { return }
        if case .deleting = states[modelID] { return }
        if case .checking = states[modelID] { return }
        if case .failed = states[modelID] { return }

        let localManifest = SnapshotCache.presentManifest(repo: modelID, revision: "main")
        guard !localManifest.files.isEmpty else {
            states[modelID] = .notCached
            return
        }
        states[modelID] = .checking
        verifyCacheState(for: modelID)
    }

    func delete(_ modelID: String) {
        let previous = states[modelID]
        states[modelID] = .deleting
        Task {
            let dir = SnapshotCache.snapshotDirectory(repo: modelID, revision: "main")
            do {
                if FileManager.default.fileExists(atPath: dir.path) {
                    try FileManager.default.removeItem(at: dir)
                }
                states[modelID] = .notCached
            } catch {
                states[modelID] = previous
            }
        }
    }

    func startDownload(_ modelID: String) {
        guard !modelID.isEmpty else { return }
        if modelID == Qwen36ExpertLayoutAdapter.repository {
            states[modelID] = .onDemand
            return
        }
        if downloadTasks[modelID] != nil { return }
        checkTasks[modelID]?.cancel()
        checkTasks[modelID] = nil
        let token = UUID()
        downloadTokens[modelID] = token
        states[modelID] = .downloading(progress: 0, detail: nil)
        downloadRateBaselines[modelID] = nil

        let task = Task { [weak self] in
            guard let self else { return }
            let downloader = HuggingFaceDownloader()
            do {
                _ = try await downloader.download(
                    id: modelID,
                    revision: "main",
                    matching: Self.inferenceFilePatterns,
                    useLatest: false,
                    progressHandler: { progress in
                        Task { @MainActor [weak self] in
                            self?.updateProgress(modelID: modelID, progress: progress, token: token)
                        }
                    }
                )
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    guard self.downloadTokens[modelID] == token else { return }
                    self.downloadTasks[modelID] = nil
                    self.downloadTokens[modelID] = nil
                    self.downloadRateBaselines[modelID] = nil
                    self.states[modelID] = .cached
                }
            } catch is CancellationError {
                await MainActor.run { [weak self] in
                    guard let self, self.downloadTokens[modelID] == token else { return }
                    self.downloadTasks[modelID] = nil
                    self.downloadTokens[modelID] = nil
                    self.downloadRateBaselines[modelID] = nil
                    self.states[modelID] = .notCached
                }
            } catch {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    guard self.downloadTokens[modelID] == token else { return }
                    self.downloadTasks[modelID] = nil
                    self.downloadTokens[modelID] = nil
                    self.downloadRateBaselines[modelID] = nil
                    self.states[modelID] = .failed(error.localizedDescription)
                }
            }
        }
        downloadTasks[modelID] = task
    }

    func cancelDownload(_ modelID: String) {
        guard let task = downloadTasks[modelID] else { return }
        task.cancel()
        downloadTasks[modelID] = nil
        downloadTokens[modelID] = nil
        downloadRateBaselines[modelID] = nil

        let localManifest = SnapshotCache.presentManifest(repo: modelID, revision: "main")
        if localManifest.files.isEmpty {
            states[modelID] = .notCached
        } else {
            states[modelID] = .checking
            verifyCacheState(for: modelID)
        }
    }

    private func verifyCacheState(for modelID: String) {
        if checkTasks[modelID] != nil { return }

        // Fast path: a previously completed download left an expected manifest.
        // Trust it over Hugging Face so app launch / model picker refresh does
        // not re-list the remote repo every time.
        if let expected = SnapshotCache.loadExpectedManifest(repo: modelID, revision: "main") {
            let snapshotDirectory = SnapshotCache.snapshotDirectory(repo: modelID, revision: "main")
            let missing = expected.missingFiles(in: snapshotDirectory)
            if missing.isEmpty {
                states[modelID] = .cached
                return
            }
            let downloadedBytes = expected.downloadedBytes(in: snapshotDirectory)
            let totalBytes = expected.totalBytes
            if downloadedBytes == 0 {
                states[modelID] = .notCached
            } else {
                let fraction = totalBytes > 0
                    ? min(1.0, max(0.0, Double(downloadedBytes) / Double(totalBytes)))
                    : 0
                states[modelID] = .partial(progress: fraction)
            }
            return
        }

        let task = Task { [weak self] in
            do {
                let manifest = try await HuggingFaceDownloader().fetchManifest(
                    id: modelID,
                    revision: "main",
                    matching: Self.inferenceFilePatterns
                )
                let snapshotDirectory = SnapshotCache.snapshotDirectory(repo: modelID, revision: "main")
                let missing = manifest.missingFiles(in: snapshotDirectory)
                let downloadedBytes = manifest.downloadedBytes(in: snapshotDirectory)
                let totalBytes = manifest.totalBytes
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.checkTasks[modelID] = nil
                    if case .downloading = self.states[modelID] { return }
                    if case .deleting = self.states[modelID] { return }
                    if missing.isEmpty {
                        try? SnapshotCache.saveExpectedManifest(manifest)
                        self.states[modelID] = .cached
                    } else if downloadedBytes == 0 {
                        self.states[modelID] = .notCached
                    } else {
                        let fraction = totalBytes > 0
                            ? min(1.0, max(0.0, Double(downloadedBytes) / Double(totalBytes)))
                            : 0
                        self.states[modelID] = .partial(progress: fraction)
                    }
                }
            } catch {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.checkTasks[modelID] = nil
                    if case .downloading = self.states[modelID] { return }
                    if case .deleting = self.states[modelID] { return }
                    let localManifest = SnapshotCache.presentManifest(repo: modelID, revision: "main")
                    self.states[modelID] = localManifest.files.isEmpty ? .notCached : .failed("Could not verify downloaded files: \(error.localizedDescription)")
                }
            }
        }
        checkTasks[modelID] = task
    }

    private func updateProgress(modelID: String, progress: Progress, token: UUID) {
        guard downloadTokens[modelID] == token else { return }
        let fraction = progress.totalUnitCount > 0
            ? min(1.0, max(0.0, Double(progress.completedUnitCount) / Double(progress.totalUnitCount)))
            : 0
        let rate = rateSample(modelID: modelID, progress: progress)
        let detail = Self.detailText(progress: progress, rate: rate)
        states[modelID] = .downloading(progress: fraction, detail: detail)
    }

    private func rateSample(modelID: String, progress: Progress) -> (bytes: Int64, start: Date)? {
        guard let receivedBytes = DownloadProgressUserInfo.receivedBytesThisSession(from: progress),
              receivedBytes > 0
        else {
            return nil
        }

        let now = Date()
        let baseline = downloadRateBaselines[modelID] ?? {
            let baseline = DownloadRateBaseline(receivedBytes: receivedBytes, date: now)
            downloadRateBaselines[modelID] = baseline
            return baseline
        }()

        guard receivedBytes >= baseline.receivedBytes else {
            let baseline = DownloadRateBaseline(receivedBytes: receivedBytes, date: now)
            downloadRateBaselines[modelID] = baseline
            return nil
        }

        return (bytes: receivedBytes - baseline.receivedBytes, start: baseline.date)
    }

    private static func detailText(progress: Progress, rate: (bytes: Int64, start: Date)?) -> String? {
        let completed = progress.completedUnitCount
        let total = progress.totalUnitCount
        guard total > 0 else { return nil }
        let completedString = ByteCountFormatter.string(fromByteCount: completed, countStyle: .file)
        let totalString = ByteCountFormatter.string(fromByteCount: total, countStyle: .file)
        guard let rate, rate.bytes > 0 else {
            return "\(completedString) / \(totalString)"
        }
        let elapsed = Date().timeIntervalSince(rate.start)
        guard elapsed > 0.5 else {
            return "\(completedString) / \(totalString)"
        }
        let bps = Double(rate.bytes) / elapsed
        let rateString = ByteCountFormatter.string(fromByteCount: Int64(bps), countStyle: .file)
        return "\(completedString) / \(totalString) · \(rateString)/s"
    }
}
