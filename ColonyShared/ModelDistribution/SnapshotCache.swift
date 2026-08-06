import Foundation

// Authoritative layout and read-side helpers for the on-disk model snapshot
// cache shared by the HuggingFace downloader and the peer cache. Every device
// stores model snapshots under the same directory layout so peers can advertise
// and serve files without per-device translation.
//
//   <HubCache>/colony-snapshots/<safeRepo>/<safeRevision>/<relative file path>
//
// `/` and `:` are replaced with `-` in path components to avoid colliding with
// directory boundaries on disk.
//
// After a successful download or peer sync we also persist the *expected*
// manifest (hidden file inside the snapshot directory) so later runs can prove
// cache completeness without contacting Hugging Face again.
enum SnapshotCache {
    static let expectedManifestFileName = ".colony-expected-manifest.json"

    static func snapshotDirectory(repo: String, revision: String) -> URL {
        ModelCacheUtilities.cacheDirectory
            .appendingPathComponent("colony-snapshots", isDirectory: true)
            .appendingPathComponent(safePathComponent(repo), isDirectory: true)
            .appendingPathComponent(safePathComponent(revision), isDirectory: true)
    }

    static func expectedManifestURL(repo: String, revision: String) -> URL {
        expectedManifestURL(in: snapshotDirectory(repo: repo, revision: revision))
    }

    static func expectedManifestURL(in snapshotDirectory: URL) -> URL {
        snapshotDirectory.appendingPathComponent(expectedManifestFileName)
    }

    // Returns a manifest listing every regular file currently in the snapshot
    // directory for (repo, revision), with paths relative to that directory.
    // Files with unreadable size are skipped. Returns an empty manifest if the
    // directory does not exist.
    static func presentManifest(repo: String, revision: String) -> ModelManifest {
        let directory = snapshotDirectory(repo: repo, revision: revision)
        return ModelManifest(
            repo: repo,
            revision: revision,
            files: enumerateFiles(in: directory)
        )
    }

    // Persisted expected file set from the last successful fill. Used to skip
    // Hugging Face / peer cache sync when the snapshot is already complete.
    static func loadExpectedManifest(repo: String, revision: String) -> ModelManifest? {
        loadExpectedManifest(
            in: snapshotDirectory(repo: repo, revision: revision),
            repo: repo,
            revision: revision
        )
    }

    static func loadExpectedManifest(
        in snapshotDirectory: URL,
        repo: String,
        revision: String
    ) -> ModelManifest? {
        let url = expectedManifestURL(in: snapshotDirectory)
        guard FileManager.default.fileExists(atPath: url.path),
              let data = try? Data(contentsOf: url),
              let manifest = try? JSONDecoder().decode(ModelManifest.self, from: data),
              manifest.repo == repo,
              manifest.revision == revision,
              !manifest.isEmpty
        else {
            return nil
        }
        return manifest
    }

    static func saveExpectedManifest(_ manifest: ModelManifest) throws {
        try saveExpectedManifest(
            manifest,
            in: snapshotDirectory(repo: manifest.repo, revision: manifest.revision)
        )
    }

    static func saveExpectedManifest(_ manifest: ModelManifest, in snapshotDirectory: URL) throws {
        guard !manifest.isEmpty else { return }
        try FileManager.default.createDirectory(at: snapshotDirectory, withIntermediateDirectories: true)
        let data = try JSONEncoder().encode(manifest)
        try data.write(to: expectedManifestURL(in: snapshotDirectory), options: .atomic)
    }

    // True when a previously persisted expected manifest exists and every file
    // is present on disk at the expected size. False when we have never filled
    // this snapshot (no expected manifest) or something is missing.
    static func hasCompleteSnapshot(repo: String, revision: String) -> Bool {
        hasCompleteSnapshot(
            in: snapshotDirectory(repo: repo, revision: revision),
            repo: repo,
            revision: revision
        )
    }

    static func hasCompleteSnapshot(
        in snapshotDirectory: URL,
        repo: String,
        revision: String
    ) -> Bool {
        guard let expected = loadExpectedManifest(in: snapshotDirectory, repo: repo, revision: revision)
        else {
            return false
        }
        return expected.missingFiles(in: snapshotDirectory).isEmpty
    }

    // Walks `directory` recursively and returns every regular file with its
    // path relative to `directory` and its byte size.
    static func enumerateFiles(in directory: URL) -> [ModelFileEntry] {
        let fileManager = FileManager.default
        guard fileManager.fileExists(atPath: directory.path),
              let enumerator = fileManager.enumerator(
                at: directory,
                includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
                options: [.skipsHiddenFiles]
              )
        else {
            return []
        }

        let base = directory.standardizedFileURL.path
        var entries: [ModelFileEntry] = []
        for case let fileURL as URL in enumerator {
            guard let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  values.isRegularFile == true,
                  let size = values.fileSize
            else {
                continue
            }
            let resolved = fileURL.standardizedFileURL.path
            guard resolved.hasPrefix(base + "/") else { continue }
            let relative = String(resolved.dropFirst(base.count + 1))
            entries.append(ModelFileEntry(name: relative, size: Int64(size)))
        }
        return entries
    }

    static func safePathComponent(_ value: String) -> String {
        value.map { character -> String in
            (character == "/" || character == ":") ? "-" : String(character)
        }.joined()
    }
}
