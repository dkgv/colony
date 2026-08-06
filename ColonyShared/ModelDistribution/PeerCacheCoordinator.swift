import Foundation

// Endpoint of a peer that can serve cached model files. Carries both the
// control port (for `listCachedFiles`) and the file-transfer port. Peers are
// symmetric — every device on the LAN can advertise these.
nonisolated struct PeerCacheEndpoint: Codable, Sendable, Hashable {
    var host: String
    var controlPort: UInt16
    var fileServerPort: UInt16
    var displayName: String

    init(host: String, controlPort: UInt16, fileServerPort: UInt16, displayName: String) {
        self.host = host
        self.controlPort = controlPort
        self.fileServerPort = fileServerPort
        self.displayName = displayName
    }
}

// Transport hooks used by the coordinator. The live values delegate to
// WorkerControlClient and PeerFileClient; tests inject mocks. Keeping these
// behind closures lets the coordinator be a pure orchestrator with no
// networking dependencies of its own.
struct PeerCacheTransport: Sendable {
    var listCachedFiles: @Sendable (
        _ peer: PeerCacheEndpoint,
        _ repo: String,
        _ revision: String
    ) async throws -> ModelManifest

    var fetchFile: @Sendable (
        _ peer: PeerCacheEndpoint,
        _ request: PeerFileRequest,
        _ destination: URL,
        _ progress: @escaping @Sendable (Int64) -> Void
    ) async throws -> Int64
}

// Plug-in for files that no peer can serve. Responsible for downloading the
// listed files for `(repo, revision)` into `snapshotDirectory` and reporting
// cumulative bytes via the progress callback. In production this wraps
// HuggingFaceDownloader.
struct HuggingFaceFallback: Sendable {
    var fetch: @Sendable (
        _ repo: String,
        _ revision: String,
        _ files: [ModelFileEntry],
        _ snapshotDirectory: URL,
        _ progress: @escaping @Sendable (Int64) -> Void
    ) async throws -> Void
}

// Aggregate progress across peer and HuggingFace transfers for one snapshot.
struct PeerCacheProgress: Sendable, Equatable {
    var bytesCompleted: Int64
    var bytesTotal: Int64

    static let zero = PeerCacheProgress(bytesCompleted: 0, bytesTotal: 0)
}

// Records where each missing file ended up coming from, useful for telemetry
// and UI ("fetched 3 files from iPad, 1 from HuggingFace").
struct PeerCacheReport: Sendable, Equatable {
    var fromPeers: [String: String] = [:]    // file name -> peer display name
    var fromHuggingFace: [String] = []
    var skippedAlreadyCached: [String] = []

    var isEmpty: Bool {
        fromPeers.isEmpty && fromHuggingFace.isEmpty && skippedAlreadyCached.isEmpty
    }
}

// Drives the peer-first cache fill for a single (repo, revision) snapshot.
//
//   1. Compute the set of files missing from `snapshotDirectory`.
//   2. Ask every peer in parallel which files it has cached.
//   3. For each missing file, try peers that advertise it (largest peer-set
//      first), falling through to the next on error.
//   4. Anything no peer could serve is handed to the HuggingFace fallback.
//
// The coordinator does not assume any device is the "coordinator" role in the
// inference sense — every device can call `ensureFilesPresent` for its own
// shard, and any device can be queried as a peer.
enum PeerCacheCoordinator {

    static func ensureFilesPresent(
        manifest: ModelManifest,
        snapshotDirectory: URL,
        peers: [PeerCacheEndpoint],
        transport: PeerCacheTransport,
        huggingFaceFallback: HuggingFaceFallback,
        progress: @escaping @Sendable (PeerCacheProgress) -> Void = { _ in }
    ) async throws -> PeerCacheReport {
        try FileManager.default.createDirectory(at: snapshotDirectory, withIntermediateDirectories: true)

        var report = PeerCacheReport(
            skippedAlreadyCached: manifest.presentFiles(in: snapshotDirectory).map(\.name)
        )

        let missing = manifest.missingFiles(in: snapshotDirectory)
        if missing.isEmpty {
            try? SnapshotCache.saveExpectedManifest(manifest, in: snapshotDirectory)
            progress(PeerCacheProgress(bytesCompleted: 0, bytesTotal: 0))
            return report
        }

        let totalBytes = missing.reduce(Int64(0)) { $0 + $1.size }
        var bytesCompleted = missing.reduce(Int64(0)) {
            $0 + partialBytes(for: $1, in: snapshotDirectory)
        }
        progress(PeerCacheProgress(bytesCompleted: bytesCompleted, bytesTotal: totalBytes))

        let peerManifests = await collectPeerManifests(
            peers: peers,
            repo: manifest.repo,
            revision: manifest.revision,
            transport: transport
        )

        var unservedByPeers: [ModelFileEntry] = []
        for file in missing {
            try Task.checkCancellation()
            let existingPartialBytes = partialBytes(for: file, in: snapshotDirectory)
            let bytesBefore = bytesCompleted - existingPartialBytes
            let candidates = peerCandidates(for: file, peerManifests: peerManifests)
            var fetched = false
            for (peer, _) in candidates {
                do {
                    let destination = snapshotDirectory.appendingPathComponent(file.name)
                    let incompleteDestination = destination.appendingPathExtension("incomplete")
                    let request = PeerFileRequest(
                        repo: manifest.repo,
                        revision: manifest.revision,
                        name: file.name,
                        offset: existingPartialBytes,
                        length: -1
                    )
                    _ = try await transport.fetchFile(peer, request, incompleteDestination) { received in
                        progress(PeerCacheProgress(
                            bytesCompleted: bytesBefore + received,
                            bytesTotal: totalBytes
                        ))
                    }
                    try finalizePeerTransfer(
                        incomplete: incompleteDestination,
                        destination: destination,
                        expectedBytes: file.size
                    )
                    bytesCompleted = bytesBefore + file.size
                    progress(PeerCacheProgress(bytesCompleted: bytesCompleted, bytesTotal: totalBytes))
                    report.fromPeers[file.name] = peer.displayName
                    fetched = true
                    break
                } catch {
                    print("[PeerCacheCoordinator] peer \(peer.displayName) failed for \(file.name): \(error)")
                    continue
                }
            }
            if !fetched {
                unservedByPeers.append(file)
            }
        }

        if !unservedByPeers.isEmpty {
            let bytesBefore = bytesCompleted
            try await huggingFaceFallback.fetch(
                manifest.repo,
                manifest.revision,
                unservedByPeers,
                snapshotDirectory
            ) { received in
                progress(PeerCacheProgress(
                    bytesCompleted: bytesBefore + received,
                    bytesTotal: totalBytes
                ))
            }
            bytesCompleted = bytesBefore + unservedByPeers.reduce(0) { $0 + $1.size }
            progress(PeerCacheProgress(bytesCompleted: bytesCompleted, bytesTotal: totalBytes))
            report.fromHuggingFace = unservedByPeers.map(\.name)
        }

        let stillMissing = manifest.missingFiles(in: snapshotDirectory)
        if !stillMissing.isEmpty {
            throw PeerCacheError.unresolvedFiles(stillMissing.map(\.name))
        }

        try? SnapshotCache.saveExpectedManifest(manifest, in: snapshotDirectory)
        return report
    }

    private static func collectPeerManifests(
        peers: [PeerCacheEndpoint],
        repo: String,
        revision: String,
        transport: PeerCacheTransport
    ) async -> [(peer: PeerCacheEndpoint, manifest: ModelManifest)] {
        await withTaskGroup(of: (PeerCacheEndpoint, ModelManifest?).self) { group in
            for peer in peers {
                group.addTask {
                    do {
                        let manifest = try await transport.listCachedFiles(peer, repo, revision)
                        return (peer, manifest)
                    } catch {
                        print("[PeerCacheCoordinator] peer \(peer.displayName) listCachedFiles failed: \(error)")
                        return (peer, nil)
                    }
                }
            }
            var results: [(PeerCacheEndpoint, ModelManifest)] = []
            for await (peer, manifest) in group {
                guard let manifest else { continue }
                results.append((peer, manifest))
            }
            return results
        }
    }

    private static func peerCandidates(
        for file: ModelFileEntry,
        peerManifests: [(peer: PeerCacheEndpoint, manifest: ModelManifest)]
    ) -> [(PeerCacheEndpoint, ModelFileEntry)] {
        peerManifests.compactMap { entry in
            guard let match = entry.manifest.files.first(where: { $0.name == file.name && $0.size == file.size })
            else { return nil }
            return (entry.peer, match)
        }
    }

    private static func partialBytes(for file: ModelFileEntry, in snapshotDirectory: URL) -> Int64 {
        let destination = snapshotDirectory.appendingPathComponent(file.name)
        let incomplete = destination.appendingPathExtension("incomplete")
        let bytes = fileSizeIfExists(at: incomplete)
        guard bytes > 0 else { return 0 }
        if bytes == file.size {
            return file.size
        }
        if bytes > file.size {
            try? FileManager.default.removeItem(at: incomplete)
            return 0
        }
        return bytes
    }

    private static func finalizePeerTransfer(
        incomplete: URL,
        destination: URL,
        expectedBytes: Int64
    ) throws {
        let actualBytes = fileSizeIfExists(at: incomplete)
        guard actualBytes == expectedBytes else {
            throw PeerFileError.truncated(expected: expectedBytes, received: actualBytes)
        }
        try FileManager.default.createDirectory(
            at: destination.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try? FileManager.default.removeItem(at: destination)
        try FileManager.default.moveItem(at: incomplete, to: destination)
    }
}

private func fileSizeIfExists(at url: URL) -> Int64 {
    guard let values = try? url.resourceValues(forKeys: [.fileSizeKey]),
          let fileSize = values.fileSize
    else {
        return 0
    }
    return Int64(fileSize)
}

enum PeerCacheError: Error, LocalizedError, Equatable {
    case unresolvedFiles([String])

    var errorDescription: String? {
        switch self {
        case .unresolvedFiles(let names):
            "Could not obtain \(names.count) file(s) from peers or HuggingFace: \(names.joined(separator: ", "))"
        }
    }
}
