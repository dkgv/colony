import Combine
import Foundation
import HuggingFace
import SwiftUI

@MainActor
final class ModelCacheStore: ObservableObject {
    @Published private(set) var cacheDirectory: URL = ModelCacheUtilities.cacheDirectory
    @Published private(set) var sizeBytes: Int64?
    @Published private(set) var isRefreshing = false
    @Published var lastMessage: String?

    func refresh() {
        cacheDirectory = ModelCacheUtilities.cacheDirectory
        isRefreshing = true
        lastMessage = nil
        let directory = cacheDirectory

        Task.detached(priority: .utility) {
            let size = ModelCacheUtilities.directorySize(at: directory)
            await MainActor.run {
                self.sizeBytes = size
                self.isRefreshing = false
            }
        }
    }

    func deleteCache() {
        cacheDirectory = ModelCacheUtilities.cacheDirectory
        isRefreshing = true
        lastMessage = nil
        let directory = cacheDirectory

        Task.detached(priority: .utility) {
            do {
                let fileManager = FileManager.default
                if fileManager.fileExists(atPath: directory.path) {
                    try fileManager.removeItem(at: directory)
                }
                try fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
                await MainActor.run {
                    self.sizeBytes = 0
                    self.isRefreshing = false
                    self.lastMessage = "Deleted cached Hugging Face model files."
                }
            } catch {
                await MainActor.run {
                    self.isRefreshing = false
                    self.lastMessage = error.localizedDescription
                }
            }
        }
    }
}

struct ModelCacheView: View {
    @StateObject private var cacheStore = ModelCacheStore()
    @State private var isConfirmingDelete = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            LabeledContent("Location") {
                Text(cacheStore.cacheDirectory.path)
                    .font(.caption.monospaced())
                    .textSelection(.enabled)
                    .multilineTextAlignment(.trailing)
            }

            LabeledContent("Size") {
                if cacheStore.isRefreshing {
                    ProgressView()
                        .controlSize(.small)
                } else {
                    Text(sizeText)
                }
            }

            HStack {
                Button("Refresh") {
                    cacheStore.refresh()
                }
                .disabled(cacheStore.isRefreshing)

                Button("Delete Cached Models", role: .destructive) {
                    isConfirmingDelete = true
                }
                .disabled(cacheStore.isRefreshing)
            }

            if let lastMessage = cacheStore.lastMessage {
                Text(lastMessage)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
        }
        .onAppear {
            cacheStore.refresh()
        }
        .confirmationDialog(
            "Delete cached Hugging Face model files?",
            isPresented: $isConfirmingDelete,
            titleVisibility: .visible
        ) {
            Button("Delete Cached Models", role: .destructive) {
                cacheStore.deleteCache()
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Downloaded models will be fetched again the next time they are used.")
        }
    }

    private var sizeText: String {
        guard let sizeBytes = cacheStore.sizeBytes else {
            return "Not measured"
        }
        return ModelCacheUtilities.formattedCacheSize(sizeBytes)
    }
}
