import SwiftUI

struct WorkerServingView: View {
    @EnvironmentObject private var workerDirectory: BonjourWorkerDirectory
    @EnvironmentObject private var workerService: WorkerInferenceService
    @EnvironmentObject private var configurationStore: RuntimeConfigurationStore

    var body: some View {
        ScrollView {
            VStack(spacing: 20) {
                hero
                statusGrid
                deviceCardSection
                if let err = workerService.lastError ?? workerDirectory.lastError {
                    errorBanner(err)
                }
                switchRoleButton
            }
            .padding(.horizontal, 24)
            .padding(.vertical, 24)
            .frame(maxWidth: 640)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        #if os(macOS)
        .background(Color(nsColor: .windowBackgroundColor))
        #endif
    }

    private var hero: some View {
        VStack(spacing: 10) {
            ZStack {
                Circle()
                    .fill(Color.accentColor.opacity(0.12))
                    .frame(width: 72, height: 72)
                Image(systemName: DeviceRole.worker.systemImage)
                    .font(.title)
                    .foregroundStyle(Color.accentColor)
            }
            Text("Serving as Worker")
                .font(.title2.weight(.semibold))
            Text(DeviceRole.worker.summary)
                .font(.callout)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
    }

    private var statusGrid: some View {
        HStack(spacing: 12) {
            statusTile(
                title: "Discovery",
                value: workerDirectory.isRunning ? "Published" : "Stopped",
                isLive: workerDirectory.isRunning
            )
            statusTile(
                title: "Local worker",
                value: workerService.status.rawValue,
                isLive: workerService.status != .idle
            )
        }
    }

    private func statusTile(title: String, value: String, isLive: Bool) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Circle()
                    .fill(isLive ? Color.green : Color.secondary)
                    .frame(width: 6, height: 6)
                Text(title)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .textCase(.uppercase)
            }
            Text(value)
                .font(.title3.weight(.medium))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .background(
            RoundedRectangle(cornerRadius: 10)
                .fill(Color.secondary.opacity(0.08))
        )
    }

    private var deviceCardSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            DeviceCard(profile: workerDirectory.localProfile)
            VStack(alignment: .leading, spacing: 4) {
                detailRow(label: "Host", value: workerDirectory.localProfile.host)
                detailRow(
                    label: "Ports",
                    value: "\(workerDirectory.localProfile.controlPort) / \(workerDirectory.localProfile.dataPort) / \(workerDirectory.localProfile.fileServerPort)"
                )
                detailRow(
                    label: "Memory",
                    value: ByteCountFormatter.string(
                        fromByteCount: Int64(workerDirectory.localProfile.usableMemoryBytes),
                        countStyle: .memory
                    )
                )
                detailRow(label: "Thermal", value: thermalLabel(workerDirectory.localProfile))
                detailRow(label: "Battery", value: batteryLabel(workerDirectory.localProfile))
                detailRow(
                    label: "MLX",
                    value: workerDirectory.localProfile.mlxAvailable ? "Available" : "Unavailable"
                )
            }
        }
        .padding(16)
        .background(
            RoundedRectangle(cornerRadius: 12)
                .fill(Color.secondary.opacity(0.05))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(Color.secondary.opacity(0.12), lineWidth: 1)
        )
    }

    private func detailRow(label: String, value: String) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(label)
                .font(.callout)
                .foregroundStyle(.secondary)
            Spacer(minLength: 8)
            Text(value)
                .font(.callout.monospacedDigit())
                .lineLimit(1)
                .truncationMode(.middle)
                .textSelection(.enabled)
        }
    }

    private func errorBanner(_ message: String) -> some View {
        Label(message, systemImage: "exclamationmark.triangle")
            .font(.callout)
            .foregroundStyle(.red)
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 10)
                    .fill(Color.red.opacity(0.08))
            )
    }

    private func thermalLabel(_ profile: DeviceProfile) -> String {
        (profile.thermalState ?? DeviceThermalState(score: profile.thermalScore)).displayName
    }

    private func batteryLabel(_ profile: DeviceProfile) -> String {
        guard let batteryLevel = profile.batteryLevel else {
            return "Unavailable"
        }
        return "\(Int((batteryLevel * 100).rounded()))%"
    }

    private var switchRoleButton: some View {
        Button("Switch to Coordinator") {
            configurationStore.configuration.role = .coordinator
        }
        .controlSize(.large)
        .padding(.top, 8)
    }
}
