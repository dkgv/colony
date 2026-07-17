import SwiftUI

struct RuntimeConfigurationView: View {
    @Binding var configuration: RuntimeConfiguration
    let reset: () -> Void

    var body: some View {
        Form {
            Section {
                Picker("Role", selection: $configuration.role) {
                    ForEach(DeviceRole.allCases) { role in
                        Label(role.displayName, systemImage: role.systemImage).tag(role)
                    }
                }
                .pickerStyle(.inline)
                .labelsHidden()
                Text(configuration.role.summary)
                    .font(.callout)
                    .foregroundStyle(.secondary)
            } header: {
                Text("Mode")
            }

            Section("OpenAI-Compatible API") {
                APIDetailsView()
            }

            Section("Model Cache") {
                ModelCacheView()
            }

            Section {
                Button("Reset to Defaults", role: .destructive, action: reset)
            }
        }
        .formStyle(.grouped)
        .navigationTitle("Settings")
    }
}

// MARK: - Configuration summary

struct ConfigurationSummaryView: View {
    let configuration: RuntimeConfiguration

    var body: some View {
        EmptyView()
    }
}
