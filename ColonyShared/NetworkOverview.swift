import SwiftUI

// Popover/sheet content for choosing workers for the next inference run.
struct NetworkOverview: View {
    @EnvironmentObject private var workerDirectory: BonjourWorkerDirectory
    @Binding var selectedWorkerIDs: [DeviceID]

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header
            Divider()
            pipelinePreview
            Divider()
            workerList
            if let err = workerDirectory.lastError {
                Divider()
                errorRow(err)
            }
        }
        .frame(width: popoverWidth, height: popoverHeight)
    }

    private var popoverWidth: CGFloat {
        #if os(macOS)
        460
        #else
        360
        #endif
    }

    private var popoverHeight: CGFloat {
        #if os(macOS)
        430
        #else
        420
        #endif
    }

    private var header: some View {
        HStack(spacing: 10) {
            Image(systemName: "network")
                .foregroundStyle(Color.accentColor)

            VStack(alignment: .leading, spacing: 2) {
                Text("Workers")
                    .font(.headline)
                Text(headerSubtitle)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            Spacer()

            discoveryBadge

            if !selectedWorkerIDs.isEmpty {
                Button {
                    selectedWorkerIDs.removeAll()
                } label: {
                    Label("Run locally", systemImage: "laptopcomputer")
                        .font(.caption.weight(.medium))
                }
                .buttonStyle(.borderless)
                .help("Clear selected workers")
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }

    private var discoveryBadge: some View {
        HStack(spacing: 5) {
            Circle()
                .fill(workerDirectory.isRunning ? Color.green : Color.secondary)
                .frame(width: 6, height: 6)
            Text(workerDirectory.isRunning ? "Discovering" : "Stopped")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    private var pipelinePreview: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                PipelineStageView(
                    profile: workerDirectory.localProfile,
                    role: selectedWorkers.isEmpty ? "Local run" : "Coordinator",
                    isSelected: true
                )

                ForEach(selectedWorkers, id: \.id) { profile in
                    PipelineConnector()
                    PipelineStageView(profile: profile, role: "Worker", isSelected: true)
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 12)
        }
        .background(Color.accentColor.opacity(0.06))
    }

    private var workerList: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                Text("Available")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)

                if workerDirectory.discoveredWorkers.isEmpty {
                    emptyWorkersRow
                } else {
                    ForEach(workerDirectory.discoveredWorkers, id: \.id) { profile in
                        WorkerSelectionRow(
                            profile: profile,
                            isSelected: selectedWorkerIDs.contains(profile.id),
                            onToggle: { setWorker(profile.id, selected: $0) }
                        )
                    }
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 12)
        }
    }

    private var emptyWorkersRow: some View {
        HStack(spacing: 8) {
            if workerDirectory.isRunning {
                ProgressView().controlSize(.small)
            }
            Text(workerDirectory.isRunning ? "Searching…" : "No devices found")
                .font(.caption)
                .foregroundStyle(.secondary)
            Spacer()
        }
        .padding(.vertical, 8)
    }

    private func errorRow(_ message: String) -> some View {
        Label(message, systemImage: "exclamationmark.triangle")
            .font(.caption)
            .foregroundStyle(.red)
            .lineLimit(2)
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
    }

    private var headerSubtitle: String {
        let available = workerDirectory.discoveredWorkers.count
        if selectedWorkerIDs.isEmpty {
            return available == 0 ? "0 found" : "Local · \(available) available"
        }
        return "\(selectionSummary) · \(available) available"
    }

    private var selectionSummary: String {
        let count = selectedWorkerIDs.count
        switch count {
        case 0: return "Local only"
        case 1: return "1 worker selected"
        default: return "\(count) workers selected"
        }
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
}

// Shared device rows used by the worker picker.

struct DeviceCard: View {
    let profile: DeviceProfile

    var body: some View {
        HStack(spacing: 10) {
            ZStack {
                RoundedRectangle(cornerRadius: 8)
                    .fill(iconBackground)
                    .frame(width: 32, height: 32)
                Image(systemName: platformIcon)
                    .font(.subheadline)
                    .foregroundStyle(iconForeground)
            }

            VStack(alignment: .leading, spacing: 1) {
                Text(profile.displayName)
                    .font(.subheadline.weight(.medium))
                    .lineLimit(1)
                Text("\(profile.platform.rawValue) · \(formatMemory(profile.usableMemoryBytes))")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
        }
    }

    private var platformIcon: String {
        switch profile.platform {
        case .macOS: return "desktopcomputer"
        case .iOS:
            return profile.displayName.lowercased().contains("ipad") ? "ipad" : "iphone"
        default: return "cpu"
        }
    }

    private var iconBackground: Color {
        switch profile.platform {
        case .macOS: return .blue.opacity(0.1)
        case .iOS: return .orange.opacity(0.1)
        default: return .secondary.opacity(0.1)
        }
    }

    private var iconForeground: Color {
        switch profile.platform {
        case .macOS: return .blue
        case .iOS: return .orange
        default: return .secondary
        }
    }

    private func formatMemory(_ bytes: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .memory)
    }
}

private struct PipelineStageView: View {
    let profile: DeviceProfile
    let role: String
    let isSelected: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 7) {
                Image(systemName: platformIcon)
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(platformColor)
                Text(role)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)
            }

            Text(profile.displayName)
                .font(.subheadline.weight(.medium))
                .lineLimit(1)

            Text(formatMemory(profile.usableMemoryBytes))
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .frame(width: 132, alignment: .leading)
        .padding(10)
        .background(isSelected ? Color.accentColor.opacity(0.1) : Color.secondary.opacity(0.06))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(isSelected ? Color.accentColor.opacity(0.3) : Color.secondary.opacity(0.12), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 8))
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

    private func formatMemory(_ bytes: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .memory)
    }
}

private struct PipelineConnector: View {
    var body: some View {
        Image(systemName: "arrow.right")
            .font(.caption.weight(.semibold))
            .foregroundStyle(.secondary)
            .frame(width: 18)
    }
}

private struct WorkerSelectionRow: View {
    let profile: DeviceProfile
    let isSelected: Bool
    let onToggle: (Bool) -> Void

    var body: some View {
        Toggle(isOn: Binding(
            get: { isSelected },
            set: onToggle
        )) {
            HStack(spacing: 8) {
                DeviceCard(profile: profile)
            }
            .contentShape(Rectangle())
        }
        .toggleStyle(.switch)
        .padding(8)
        .background(isSelected ? Color.accentColor.opacity(0.1) : Color.secondary.opacity(0.06))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(isSelected ? Color.accentColor.opacity(0.35) : Color.secondary.opacity(0.12), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .help(isSelected ? "Remove worker from next run" : "Use worker in next run")
    }
}

// Compact button used in the chat header to open NetworkOverview.
struct NetworkStatusButton: View {
    enum Presentation {
        case inline
        case toolbar
    }

    @EnvironmentObject private var workerDirectory: BonjourWorkerDirectory
    @Binding var selectedWorkerIDs: [DeviceID]
    var presentation: Presentation = .inline
    @State private var showPopover = false

    var body: some View {
        Button {
            showPopover = true
        } label: {
            HStack(spacing: 8) {
                ZStack(alignment: .topTrailing) {
                    Image(systemName: selectedWorkerIDs.isEmpty ? "network" : "point.3.connected.trianglepath.dotted")
                        .font(.subheadline.weight(.semibold))
                    if !selectedWorkerIDs.isEmpty {
                        Circle()
                            .fill(Color.green)
                            .frame(width: 6, height: 6)
                            .offset(x: 4, y: -3)
                    }
                }
                VStack(alignment: .leading, spacing: 1) {
                    Text("Workers")
                        .font(.caption.weight(.semibold))
                    Text(label)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                Image(systemName: "chevron.down")
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, horizontalPadding)
            .padding(.vertical, verticalPadding)
            .background(backgroundColor)
            .overlay(
                RoundedRectangle(cornerRadius: 8)
                    .stroke(borderColor, lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .contentShape(RoundedRectangle(cornerRadius: 8))
        }
        .buttonStyle(.plain)
        .foregroundStyle(.primary)
        .help("Choose workers for distributed inference")
        #if os(macOS)
        .popover(isPresented: $showPopover, arrowEdge: .top) {
            NetworkOverview(selectedWorkerIDs: $selectedWorkerIDs)
        }
        #else
        .sheet(isPresented: $showPopover) {
            NavigationStack {
                NetworkOverview(selectedWorkerIDs: $selectedWorkerIDs)
                    .toolbar {
                        ToolbarItem(placement: .confirmationAction) {
                            Button("Done") { showPopover = false }
                        }
                    }
            }
        }
        #endif
    }

    private var label: String {
        if !selectedWorkerIDs.isEmpty {
            return "\(selectedWorkerIDs.count) selected"
        }

        let available = workerDirectory.discoveredWorkers.count
        if available == 0 {
            return workerDirectory.isRunning ? "0 found · searching" : "Local only"
        }
        return "\(available) available"
    }

    private var backgroundColor: Color {
        switch presentation {
        case .inline:
            return selectedWorkerIDs.isEmpty ? Color.secondary.opacity(0.12) : Color.accentColor.opacity(0.12)
        case .toolbar:
            return .clear
        }
    }

    private var borderColor: Color {
        switch presentation {
        case .inline:
            return selectedWorkerIDs.isEmpty ? Color.secondary.opacity(0.18) : Color.accentColor.opacity(0.35)
        case .toolbar:
            return .clear
        }
    }

    private var horizontalPadding: CGFloat {
        presentation == .toolbar ? 4 : 10
    }

    private var verticalPadding: CGFloat {
        presentation == .toolbar ? 3 : 7
    }
}
