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
enum SnapshotCache {
    static func snapshotDirectory(repo: String, revision: String) -> URL {
        ModelCacheUtilities.cacheDirectory
            .appendingPathComponent("colony-snapshots", isDirectory: true)
            .appendingPathComponent(safePathComponent(repo), isDirectory: true)
            .appendingPathComponent(safePathComponent(revision), isDirectory: true)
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
