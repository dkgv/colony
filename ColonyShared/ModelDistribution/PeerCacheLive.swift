import Foundation

// Production wiring for the peer cache: real network calls via
// WorkerControlClient (for manifest queries) and PeerFileClient (for file
// transfers). Each peer query and each file fetch opens a fresh TCP connection
// so failures on one peer don't poison the others.
extension PeerCacheTransport {
    static let live = PeerCacheTransport(
        listCachedFiles: { peer, repo, revision in
            let client = WorkerControlClient(host: peer.host, port: peer.controlPort)
            try await client.connect()
            defer { Task { @MainActor in client.disconnect() } }
            return try await client.listCachedFiles(repo: repo, revision: revision)
        },
        fetchFile: { peer, request, destination, progress in
            let result = try await PeerFileClient.fetch(
                host: peer.host,
                port: peer.fileServerPort,
                request: request,
                destination: destination,
                progress: progress
            )
            return result.bytesWritten
        }
    )
}

// Production fallback: delegate to the existing HuggingFaceDownloader, which
// is already idempotent — it lists everything in the repo, skips files that
// match the expected size on disk, and downloads anything else. Files written
// by the peer phase are skipped naturally because their sizes match.
//
// `patterns` mirrors what LLMModelFactory passes through (empty == all files).
extension HuggingFaceFallback {
    static func live(patterns: [String] = []) -> HuggingFaceFallback {
        HuggingFaceFallback(fetch: { repo, revision, files, _, progress in
            let requestedPatterns = files.isEmpty ? patterns : files.map(\.name)
            let downloader = HuggingFaceDownloader()
            _ = try await downloader.download(
                id: repo,
                revision: revision,
                matching: requestedPatterns,
                useLatest: false,
                progressHandler: { swiftProgress in
                    progress(swiftProgress.completedUnitCount)
                }
            )
        })
    }
}
