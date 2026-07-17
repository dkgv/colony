import SwiftUI

#if os(macOS)
import AppKit
#else
import UIKit
#endif

struct APIDetailsView: View {
    @EnvironmentObject private var openAIServer: OpenAIServerService
    @EnvironmentObject private var configurationStore: RuntimeConfigurationStore

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            statusRow
            row(label: "Base URL", value: openAIServer.baseURL)
            row(label: "Chat endpoint", value: "\(openAIServer.baseURL)/v1/chat/completions")
            row(label: "Completions endpoint", value: "\(openAIServer.baseURL)/v1/completions")
            row(label: "Models endpoint", value: "\(openAIServer.baseURL)/v1/models")
            row(label: "Default model", value: configurationStore.configuration.selectedModelID)

            VStack(alignment: .leading, spacing: 6) {
                Text("Sample request")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                CodeBlock(text: sampleCurl)
            }

            if let err = openAIServer.lastError {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.red)
            }

            Text("The server binds to 127.0.0.1 only. OpenAI-compatible clients can point their base URL here and use any API key value.")
                .font(.caption2)
                .foregroundStyle(.tertiary)
        }
    }

    private var statusRow: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(openAIServer.isRunning ? Color.green : Color.secondary)
                .frame(width: 8, height: 8)
            Text(openAIServer.isRunning ? "Running" : "Stopped")
                .font(.subheadline.weight(.medium))
            Spacer()
            Text("port \(openAIServer.port)")
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
        }
    }

    private func row(label: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            HStack(spacing: 6) {
                Text(value)
                    .font(.subheadline.monospaced())
                    .textSelection(.enabled)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer(minLength: 4)
                CopyButton(text: value)
            }
        }
    }

    private var sampleCurl: String {
        """
        curl \(openAIServer.baseURL)/v1/chat/completions \\
          -H "Authorization: Bearer local" \\
          -H "Content-Type: application/json" \\
          -d '{
            "model": "\(configurationStore.configuration.selectedModelID)",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true
          }'
        """
    }
}

private struct CopyButton: View {
    let text: String
    @State private var copied = false

    var body: some View {
        Button {
            copyToPasteboard(text)
            copied = true
            Task {
                try? await Task.sleep(for: .seconds(1.2))
                copied = false
            }
        } label: {
            Image(systemName: copied ? "checkmark" : "doc.on.doc")
                .font(.caption)
                .foregroundStyle(copied ? .green : .secondary)
        }
        .buttonStyle(.plain)
        .help("Copy")
    }

    private func copyToPasteboard(_ string: String) {
        #if os(macOS)
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(string, forType: .string)
        #else
        UIPasteboard.general.string = string
        #endif
    }
}

private struct CodeBlock: View {
    let text: String

    var body: some View {
        HStack(alignment: .top, spacing: 6) {
            Text(text)
                .font(.caption.monospaced())
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
            CopyButton(text: text)
        }
        .padding(10)
        .background(Color.secondary.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }
}
