import Foundation

nonisolated protocol CheckpointRangeFetching: Sendable {
    func fetch(
        repository: String,
        revision: String,
        sourceFile: String,
        offset: UInt64,
        length: UInt64
    ) async throws -> Data
}

nonisolated struct HuggingFaceCheckpointRangeFetcher: CheckpointRangeFetching {
    func fetch(
        repository: String,
        revision: String,
        sourceFile: String,
        offset: UInt64,
        length: UInt64
    ) async throws -> Data {
        guard offset <= UInt64(Int64.max), length <= UInt64(Int64.max) else {
            throw CheckpointPreparationError.rangeTooLarge
        }
        return try await HuggingFaceDownloader().fetchRange(
            id: repository,
            revision: revision,
            path: sourceFile,
            offset: Int64(offset),
            length: Int64(length)
        )
    }
}

actor PeerFirstCheckpointRangeFetcher: CheckpointRangeFetching {
    private var peers: [PeerCacheEndpoint]
    private let fallback: any CheckpointRangeFetching

    init(
        peers: [PeerCacheEndpoint],
        fallback: any CheckpointRangeFetching = HuggingFaceCheckpointRangeFetcher()
    ) {
        self.peers = peers
        self.fallback = fallback
    }

    func fetch(
        repository: String,
        revision: String,
        sourceFile: String,
        offset: UInt64,
        length: UInt64
    ) async throws -> Data {
        guard offset <= UInt64(Int64.max), length <= UInt64(Int64.max) else {
            throw CheckpointPreparationError.rangeTooLarge
        }
        for peer in peers {
            let temporary = FileManager.default.temporaryDirectory.appendingPathComponent(
                "colony-peer-range-\(UUID().uuidString)"
            )
            defer { try? FileManager.default.removeItem(at: temporary) }
            do {
                _ = try await PeerFileClient.fetch(
                    host: peer.host,
                    port: peer.fileServerPort,
                    request: PeerFileRequest(
                        repo: repository,
                        revision: revision,
                        name: sourceFile,
                        offset: Int64(offset),
                        length: Int64(length),
                        requiresVerifiedSparseRange: true
                    ),
                    destination: temporary
                )
                return try Data(contentsOf: temporary)
            } catch {
                peers.removeAll { $0 == peer }
                continue
            }
        }
        return try await fallback.fetch(
            repository: repository,
            revision: revision,
            sourceFile: sourceFile,
            offset: offset,
            length: length
        )
    }
}

nonisolated struct CheckpointPreparationProgress: Equatable, Sendable {
    var completedBytes: UInt64
    var totalBytes: UInt64
    var currentFile: String
}

nonisolated struct PreparedCheckpoint: Sendable {
    var identity: CheckpointIdentity
    var catalogs: [SafeTensorCatalog]
    var stage: StageWeightRequirements
    var root: URL
}

nonisolated struct CheckpointPreparationService {
    private let fetcher: any CheckpointRangeFetching
    private let transferChunkBytes: UInt64
    private let maximumConcurrentTransfers: Int

    init(
        fetcher: any CheckpointRangeFetching = HuggingFaceCheckpointRangeFetcher(),
        transferChunkBytes: UInt64 = 4 * 1024 * 1024,
        maximumConcurrentTransfers: Int = 4
    ) {
        self.fetcher = fetcher
        self.transferChunkBytes = max(1, transferChunkBytes)
        self.maximumConcurrentTransfers = max(1, maximumConcurrentTransfers)
    }

    func fetchCatalogs(
        identity: CheckpointIdentity,
        manifest: ModelManifest
    ) async throws -> [SafeTensorCatalog] {
        guard manifest.repo == identity.repository,
              manifest.revision == identity.revision else {
            throw CheckpointPreparationError.manifestIdentityMismatch
        }

        var catalogs: [SafeTensorCatalog] = []
        for entry in manifest.files where entry.name.hasSuffix(".safetensors") {
            guard entry.size >= 8 else {
                throw CheckpointPreparationError.invalidSourceSize(entry.name)
            }
            let prefix = try await fetcher.fetch(
                repository: identity.repository,
                revision: identity.revision,
                sourceFile: entry.name,
                offset: 0,
                length: 8
            )
            guard prefix.count == 8 else {
                throw CheckpointPreparationError.truncatedRange(entry.name)
            }
            let headerLength = prefix.withUnsafeBytes { raw in
                raw.loadUnaligned(as: UInt64.self).littleEndian
            }
            guard headerLength <= UInt64(entry.size) - 8 else {
                throw SafeTensorCatalogError.invalidHeaderLength(headerLength)
            }
            let header = try await fetcher.fetch(
                repository: identity.repository,
                revision: identity.revision,
                sourceFile: entry.name,
                offset: 8,
                length: headerLength
            )
            catalogs.append(
                try SafeTensorCatalog.parse(
                    header: header,
                    headerLength: headerLength,
                    fileSize: UInt64(entry.size),
                    sourceFile: entry.name
                )
            )
        }
        guard !catalogs.isEmpty else {
            throw CheckpointPreparationError.noSafeTensorFiles
        }
        return catalogs.sorted { $0.sourceFile < $1.sourceFile }
    }

    func prepareStage(
        identity: CheckpointIdentity,
        catalogs: [SafeTensorCatalog],
        requirements: StageWeightRequirements,
        root: URL,
        progress: @escaping @Sendable (CheckpointPreparationProgress) -> Void = { _ in }
    ) async throws -> PreparedCheckpoint {
        let catalogsByFile = Dictionary(uniqueKeysWithValues: catalogs.map {
            ($0.sourceFile, $0)
        })
        let requiredRanges = requirements.resident.map(\.range)
            + requirements.experts.values.flatMap { $0.values }
        let grouped = Dictionary(grouping: requiredRanges, by: \.sourceFile)

        var rangesByFile: [String: [TensorByteRange]] = [:]
        for (file, ranges) in grouped {
            guard let catalog = catalogsByFile[file] else {
                throw CheckpointPreparationError.missingCatalog(file)
            }
            rangesByFile[file] = coalesced(
                [catalog.headerRange] + ranges,
                maximumLength: transferChunkBytes
            )
        }
        let totalBytes = rangesByFile.values
            .flatMap { $0 }
            .reduce(UInt64(0)) { $0 + $1.length }
        var completedBytes: UInt64 = 0

        for file in rangesByFile.keys.sorted() {
            guard let catalog = catalogsByFile[file],
                  let ranges = rangesByFile[file] else {
                continue
            }
            let store = try SparseRangeStore(
                root: root,
                repository: identity.repository,
                revision: identity.revision,
                sourceFile: file,
                sourceSize: catalog.fileSize
            )

            var missingRanges: [TensorByteRange] = []
            for range in ranges {
                try Task.checkCancellation()
                if await store.contains(offset: range.offset, length: range.length) {
                    completedBytes += range.length
                    progress(.init(
                        completedBytes: completedBytes,
                        totalBytes: totalBytes,
                        currentFile: file
                    ))
                    continue
                }
                missingRanges.append(range)
            }

            try await withThrowingTaskGroup(
                of: (TensorByteRange, Data).self
            ) { group in
                var nextIndex = 0

                func scheduleNext() {
                    guard nextIndex < missingRanges.count else { return }
                    let range = missingRanges[nextIndex]
                    nextIndex += 1
                    group.addTask {
                        let data = try await fetcher.fetch(
                            repository: identity.repository,
                            revision: identity.revision,
                            sourceFile: file,
                            offset: range.offset,
                            length: range.length
                        )
                        return (range, data)
                    }
                }

                for _ in 0..<min(maximumConcurrentTransfers, missingRanges.count) {
                    scheduleNext()
                }
                while let (range, data) = try await group.next() {
                    guard UInt64(data.count) == range.length else {
                        throw CheckpointPreparationError.truncatedRange(file)
                    }
                    try await store.write(data, at: range.offset)
                    completedBytes += range.length
                    progress(.init(
                        completedBytes: completedBytes,
                        totalBytes: totalBytes,
                        currentFile: file
                    ))
                    scheduleNext()
                }
            }
            try await store.verifyNewlyWrittenIntervals()
        }

        return PreparedCheckpoint(
            identity: identity,
            catalogs: catalogs,
            stage: requirements,
            root: root
        )
    }

    func coalesced(
        _ ranges: [TensorByteRange],
        maximumLength: UInt64
    ) -> [TensorByteRange] {
        let byFile = Dictionary(grouping: ranges.filter { $0.length > 0 }, by: \.sourceFile)
        return byFile.keys.sorted().flatMap { file -> [TensorByteRange] in
            let sorted = byFile[file, default: []].sorted { $0.offset < $1.offset }
            var merged: [TensorByteRange] = []
            for range in sorted {
                if let last = merged.last, range.offset <= last.endOffset {
                    let unionEnd = max(last.endOffset, range.endOffset)
                    // Overlapping ranges must be unioned no matter how long the run gets:
                    // emitting them as separate runs would chunk each from its own base and
                    // produce overlapping writes, which SparseRangeStore rejects. Merely
                    // adjacent ranges are optional to combine, so they stay under the cap.
                    if range.offset < last.endOffset || unionEnd - last.offset <= maximumLength {
                        merged[merged.count - 1].length = unionEnd - last.offset
                        continue
                    }
                }
                merged.append(range)
            }

            var chunks: [TensorByteRange] = []
            for range in merged {
                var offset = range.offset
                var remaining = range.length
                while remaining > 0 {
                    let length = min(maximumLength, remaining)
                    chunks.append(
                        TensorByteRange(sourceFile: file, offset: offset, length: length)
                    )
                    offset += length
                    remaining -= length
                }
            }
            return chunks
        }
    }
}

nonisolated enum CheckpointPreparationError: Error, LocalizedError, Equatable {
    case manifestIdentityMismatch
    case invalidSourceSize(String)
    case noSafeTensorFiles
    case missingCatalog(String)
    case truncatedRange(String)
    case rangeTooLarge

    var errorDescription: String? {
        switch self {
        case .manifestIdentityMismatch:
            "The model manifest does not match the pinned checkpoint."
        case .invalidSourceSize(let file):
            "Safetensor \(file) is too small to contain a header."
        case .noSafeTensorFiles:
            "The checkpoint manifest contains no safetensor files."
        case .missingCatalog(let file):
            "No safetensor catalog was loaded for \(file)."
        case .truncatedRange(let file):
            "A byte-range transfer for \(file) was truncated."
        case .rangeTooLarge:
            "The requested checkpoint range exceeds platform file limits."
        }
    }
}
