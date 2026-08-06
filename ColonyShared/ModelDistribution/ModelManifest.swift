import Foundation

// Identifies a single file inside a model snapshot by its path relative to the
// snapshot directory, alongside the expected byte size used for cache hit
// detection and transfer validation.
nonisolated struct ModelFileEntry: Codable, Equatable, Hashable, Sendable {
    let name: String
    let size: Int64
}

// A description of the files that constitute a model snapshot on disk for a
// given (repo, revision) pair. The manifest is the unit of negotiation between
// peers: each device exchanges manifests to determine which files it can serve
// to others and which it still needs to fetch.
//
// The manifest is intentionally model-agnostic — it does not parse safetensors
// indices or interpret tensor names. Cache hit detection is by filename and
// byte count, which matches the existing HuggingFaceDownloader behavior.
nonisolated struct ModelManifest: Codable, Equatable, Sendable {
    let repo: String
    let revision: String
    let files: [ModelFileEntry]

    init(repo: String, revision: String, files: [ModelFileEntry]) {
        self.repo = repo
        self.revision = revision
        self.files = files.sorted { $0.name < $1.name }
    }

    init(repo: String, revision: String, files: [String: Int64]) {
        self.init(
            repo: repo,
            revision: revision,
            files: files.map { ModelFileEntry(name: $0.key, size: $0.value) }
        )
    }

    var totalBytes: Int64 {
        files.reduce(0) { $0 + $1.size }
    }

    var isEmpty: Bool { files.isEmpty }

    // Returns a manifest containing only files that match the given glob
    // patterns (same syntax as HuggingFaceDownloader.download's `matching:`
    // parameter). Pass the factory's download patterns so the manifest
    // contains exactly the files peers can actually serve.
    func filtered(matching patterns: [String]) -> ModelManifest {
        guard !patterns.isEmpty else { return self }
        return ModelManifest(
            repo: repo,
            revision: revision,
            files: files.filter { entry in
                patterns.contains { globMatches($0, entry.name) }
            }
        )
    }

    // Files in the manifest that are not currently present in `snapshotDirectory`
    // with the expected byte size. Includes files that exist but have the wrong
    // size (partial downloads, corrupted transfers).
    func missingFiles(in snapshotDirectory: URL) -> [ModelFileEntry] {
        files.filter { entry in
            actualSize(of: entry.name, in: snapshotDirectory) != entry.size
        }
    }

    // The complement of `missingFiles(in:)` — files already present with a
    // matching byte count.
    func presentFiles(in snapshotDirectory: URL) -> [ModelFileEntry] {
        files.filter { entry in
            actualSize(of: entry.name, in: snapshotDirectory) == entry.size
        }
    }

    // Total bytes on disk for files in this manifest, counting partial
    // `<name>.incomplete` siblings (capped at the expected file size). Use
    // this for download-progress display; do not use it for cache-completeness
    // checks since incomplete bytes aren't servable to peers.
    func downloadedBytes(in snapshotDirectory: URL) -> Int64 {
        files.reduce(0) { running, entry in
            if let size = actualSize(of: entry.name, in: snapshotDirectory), size == entry.size {
                return running + entry.size
            }
            let incompleteSize = actualSize(of: entry.name + ".incomplete", in: snapshotDirectory) ?? 0
            return running + min(incompleteSize, entry.size)
        }
    }

    private func actualSize(of name: String, in directory: URL) -> Int64? {
        let url = directory.appendingPathComponent(name)
        guard let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
              values.isRegularFile == true,
              let size = values.fileSize
        else {
            return nil
        }
        return Int64(size)
    }
}
