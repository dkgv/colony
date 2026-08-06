import Foundation
import HuggingFace
import MLXLMCommon

struct HuggingFaceDownloader: Downloader {
    private let downloadChunkSize: Int64 = 4 * 1024 * 1024
    private let maxChunkAttempts = 6

    private static let session: URLSession = {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.allowsExpensiveNetworkAccess = true
        configuration.allowsConstrainedNetworkAccess = true
        configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        configuration.urlCache = nil
        configuration.timeoutIntervalForRequest = 60
        configuration.timeoutIntervalForResource = 60 * 60 * 8
        configuration.httpMaximumConnectionsPerHost = 4
        return URLSession(configuration: configuration)
    }()

    func fetchManifest(
        id: String,
        revision: String,
        matching patterns: [String] = []
    ) async throws -> ModelManifest {
        guard let repoID = HuggingFace.Repo.ID(rawValue: id) else {
            throw LocalHuggingFaceDownloaderError.invalidRepositoryID(id)
        }
        let entries = try await listFiles(repo: repoID, revision: revision, matching: patterns)
        return ModelManifest(
            repo: id,
            revision: revision,
            files: entries.compactMap { entry in
                guard let size = entry.size else { return nil }
                return ModelFileEntry(name: entry.path, size: Int64(size))
            }
        )
    }

    func fetchRange(
        id: String,
        revision: String,
        path: String,
        offset: Int64,
        length: Int64
    ) async throws -> Data {
        guard let repoID = HuggingFace.Repo.ID(rawValue: id) else {
            throw LocalHuggingFaceDownloaderError.invalidRepositoryID(id)
        }
        guard offset >= 0, length > 0 else {
            throw LocalHuggingFaceDownloaderError.invalidRange(path, offset, length)
        }
        let (end, overflow) = offset.addingReportingOverflow(length - 1)
        guard !overflow else {
            throw LocalHuggingFaceDownloaderError.invalidRange(path, offset, length)
        }
        let data = try await downloadRangeWithRetry(
            repo: repoID,
            revision: revision,
            path: path,
            startByte: offset,
            endByte: end
        )
        guard data.count == Int(length) else {
            throw LocalHuggingFaceDownloaderError.incompleteDownload(
                path,
                Int64(data.count),
                length
            )
        }
        return data
    }

    func download(
        id: String,
        revision: String?,
        matching patterns: [String],
        useLatest: Bool,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> URL {
        guard let repoID = HuggingFace.Repo.ID(rawValue: id) else {
            throw LocalHuggingFaceDownloaderError.invalidRepositoryID(id)
        }

        let revision = revision ?? "main"
        print("[HuggingFaceDownloader] starting snapshot \(id) revision \(revision); patterns \(patterns); cache \(ModelCacheUtilities.cacheDirectory.path)")
        let progressReporter = ProgressReporter()
        let progressSession = DownloadProgressSession()
        let entries = try await listFiles(repo: repoID, revision: revision, matching: patterns)
        let totalBytes = entries.reduce(Int64(0)) { $0 + Int64($1.size ?? 0) }
        let progress = Progress(totalUnitCount: max(totalBytes, 1))
        progressSession.apply(to: progress)
        progressHandler(progress)

        let directory = snapshotDirectory(repo: repoID, revision: revision)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let cachedEntries = entries.filter { entry in
            let expectedBytes = Int64(entry.size ?? 0)
            return expectedBytes > 0
                && fileSizeIfExists(at: directory.appendingPathComponent(entry.path)) == expectedBytes
        }
        if !cachedEntries.isEmpty {
            let cachedBytes = cachedEntries.reduce(Int64(0)) { $0 + Int64($1.size ?? 0) }
            print("[HuggingFaceDownloader] using \(cachedEntries.count) cached files (\(ByteCountFormatter.string(fromByteCount: cachedBytes, countStyle: .file)))")
        }

        var completedBeforeFile: Int64 = 0
        for entry in entries {
            try Task.checkCancellation()
            let destination = directory.appendingPathComponent(entry.path)
            let expectedBytes = Int64(entry.size ?? 0)

            if expectedBytes > 0, fileSizeIfExists(at: destination) == expectedBytes {
                completedBeforeFile += expectedBytes
                progress.completedUnitCount = min(completedBeforeFile, progress.totalUnitCount)
                progressSession.apply(to: progress)
                progressHandler(progress)
                if progressReporter.shouldReport(progress) {
                    print("[HuggingFaceDownloader] cached \(entry.path) (\(ProgressFormatting.byteProgress(completed: expectedBytes, total: expectedBytes)))")
                }
                continue
            }

            print("[HuggingFaceDownloader] downloading \(entry.path) (\(ProgressFormatting.byteProgress(completed: 0, total: expectedBytes)))")
            try await downloadFile(
                repo: repoID,
                revision: revision,
                path: entry.path,
                destination: destination,
                expectedBytes: expectedBytes,
                completedBeforeFile: completedBeforeFile,
                snapshotProgress: progress,
                progressReporter: progressReporter,
                progressSession: progressSession,
                progressHandler: progressHandler
            )
            completedBeforeFile += max(expectedBytes, fileSizeIfExists(at: destination))
            progress.completedUnitCount = min(completedBeforeFile, progress.totalUnitCount)
            progressSession.apply(to: progress)
            progressHandler(progress)
            print("[HuggingFaceDownloader] finished \(entry.path); snapshot \(ProgressFormatting.percent(progress.fractionCompleted)) (\(ProgressFormatting.byteProgress(completed: progress.completedUnitCount, total: progress.totalUnitCount)))")
        }

        let expected = ModelManifest(
            repo: id,
            revision: revision,
            files: entries.compactMap { entry in
                guard let size = entry.size, size > 0 else { return nil }
                return ModelFileEntry(name: entry.path, size: Int64(size))
            }
        )
        try? SnapshotCache.saveExpectedManifest(expected)
        print("[HuggingFaceDownloader] finished snapshot \(id): \(directory.path)")
        return directory
    }

    private func listFiles(
        repo: HuggingFace.Repo.ID,
        revision: String,
        matching patterns: [String]
    ) async throws -> [HubTreeEntry] {
        var components = URLComponents()
        components.scheme = "https"
        components.host = "huggingface.co"
        components.path = "/api/models/\(repo.namespace)/\(repo.name)/tree/\(revision)"
        components.queryItems = [URLQueryItem(name: "recursive", value: "true")]
        guard let url = components.url else {
            throw LocalHuggingFaceDownloaderError.invalidRepositoryID(repo.description)
        }

        var request = URLRequest(url: url)
        request.setValue("Colony/1.0", forHTTPHeaderField: "User-Agent")
        applyBearerToken(to: &request)

        let (data, response) = try await Self.session.data(for: request)
        try validateHTTPResponse(response, data: data, context: "list files")
        let allEntries = try JSONDecoder().decode([HubTreeEntry].self, from: data)
        let entries = allEntries
            .filter { $0.type == "file" }
            .filter { entry in
                guard !patterns.isEmpty else { return true }
                return patterns.contains { globMatches($0, entry.path) }
            }
            .sorted { left, right in
                if (left.size ?? 0) == (right.size ?? 0) {
                    return left.path < right.path
                }
                return (left.size ?? 0) > (right.size ?? 0)
            }

        guard !entries.isEmpty else {
            throw LocalHuggingFaceDownloaderError.noMatchingFiles(repo.description, patterns)
        }
        print("[HuggingFaceDownloader] snapshot \(repo.description) matched \(entries.count) files; total \(ByteCountFormatter.string(fromByteCount: entries.reduce(Int64(0)) { $0 + Int64($1.size ?? 0) }, countStyle: .file))")
        return entries
    }

    private func downloadFile(
        repo: HuggingFace.Repo.ID,
        revision: String,
        path: String,
        destination: URL,
        expectedBytes: Int64,
        completedBeforeFile: Int64,
        snapshotProgress: Progress,
        progressReporter: ProgressReporter,
        progressSession: DownloadProgressSession,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws {
        try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)

        let incompleteDestination = destination.appendingPathExtension("incomplete")
        if !FileManager.default.fileExists(atPath: incompleteDestination.path) {
            FileManager.default.createFile(atPath: incompleteDestination.path, contents: nil)
        }

        var offset = fileSizeIfExists(at: incompleteDestination)
        if expectedBytes > 0, offset > expectedBytes {
            try? FileManager.default.removeItem(at: incompleteDestination)
            FileManager.default.createFile(atPath: incompleteDestination.path, contents: nil)
            offset = 0
        }

        let fileHandle = try FileHandle(forWritingTo: incompleteDestination)
        defer { try? fileHandle.close() }
        try fileHandle.seekToEnd()

        if offset > 0 {
            snapshotProgress.completedUnitCount = min(completedBeforeFile + offset, snapshotProgress.totalUnitCount)
            progressSession.apply(to: snapshotProgress)
            progressHandler(snapshotProgress)
        }

        while expectedBytes == 0 || offset < expectedBytes {
            try Task.checkCancellation()
            let endByte = expectedBytes > 0
                ? min(offset + downloadChunkSize - 1, expectedBytes - 1)
                : offset + downloadChunkSize - 1
            let data = try await downloadRangeWithRetry(
                repo: repo,
                revision: revision,
                path: path,
                startByte: offset,
                endByte: endByte
            )
            try fileHandle.write(contentsOf: data)
            offset += Int64(data.count)

            progressSession.addReceivedBytes(Int64(data.count))
            snapshotProgress.completedUnitCount = min(completedBeforeFile + offset, snapshotProgress.totalUnitCount)
            progressSession.apply(to: snapshotProgress)
            progressHandler(snapshotProgress)
            if progressReporter.shouldReport(snapshotProgress) {
                let total = expectedBytes > 0 ? expectedBytes : offset
                print("[HuggingFaceDownloader] \(path) \(ProgressFormatting.byteProgress(completed: offset, total: total)); snapshot \(ProgressFormatting.percent(snapshotProgress.fractionCompleted))")
            }

            if expectedBytes == 0, Int64(data.count) < downloadChunkSize {
                break
            }
        }

        let actualBytes = fileSizeIfExists(at: incompleteDestination)
        if expectedBytes > 0, actualBytes != expectedBytes {
            throw LocalHuggingFaceDownloaderError.incompleteDownload(path, actualBytes, expectedBytes)
        }

        try? FileManager.default.removeItem(at: destination)
        try FileManager.default.moveItem(at: incompleteDestination, to: destination)
    }

    private func downloadRangeWithRetry(
        repo: HuggingFace.Repo.ID,
        revision: String,
        path: String,
        startByte: Int64,
        endByte: Int64
    ) async throws -> Data {
        var lastError: Error?
        for attempt in 1...maxChunkAttempts {
            try Task.checkCancellation()
            do {
                let data = try await downloadRange(
                    repo: repo,
                    revision: revision,
                    path: path,
                    startByte: startByte,
                    endByte: endByte
                )
                if !data.isEmpty {
                    return data
                }
                lastError = LocalHuggingFaceDownloaderError.emptyRange(path, startByte, endByte)
            } catch {
                lastError = error
            }

            if attempt < maxChunkAttempts {
                let delay = UInt64(min(8, 1 << (attempt - 1))) * 1_000_000_000
                print("[HuggingFaceDownloader] retrying \(path) bytes \(startByte)-\(endByte) after attempt \(attempt): \(lastError?.localizedDescription ?? "empty response")")
                try await Task.sleep(nanoseconds: delay)
            }
        }
        throw lastError ?? LocalHuggingFaceDownloaderError.emptyRange(path, startByte, endByte)
    }

    private func downloadRange(
        repo: HuggingFace.Repo.ID,
        revision: String,
        path: String,
        startByte: Int64,
        endByte: Int64
    ) async throws -> Data {
        let url = resolveURL(repo: repo, revision: revision, path: path)
        var request = URLRequest(url: url)
        request.cachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        request.setValue("Colony/1.0", forHTTPHeaderField: "User-Agent")
        request.setValue("no-cache", forHTTPHeaderField: "Cache-Control")
        request.setValue("bytes=\(startByte)-\(endByte)", forHTTPHeaderField: "Range")
        applyBearerToken(to: &request)

        let (data, response) = try await Self.session.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw LocalHuggingFaceDownloaderError.invalidResponse("download \(path)")
        }
        guard http.statusCode == 206 || (startByte == 0 && http.statusCode == 200) else {
            let body = String(data: data, encoding: .utf8) ?? path
            throw LocalHuggingFaceDownloaderError.httpError(http.statusCode, body)
        }
        if http.statusCode == 200, data.count > downloadChunkSize {
            throw LocalHuggingFaceDownloaderError.httpError(http.statusCode, "Range request for \(path) returned a full response")
        }
        return data
    }

    private func resolveURL(repo: HuggingFace.Repo.ID, revision: String, path: String) -> URL {
        fileURL(repo: repo, revision: revision, endpoint: "resolve", path: path)
    }

    private func fileURL(repo: HuggingFace.Repo.ID, revision: String, endpoint: String, path: String) -> URL {
        var url = URL(string: "https://huggingface.co")!
            .appendingPathComponent(repo.namespace)
            .appendingPathComponent(repo.name)
            .appendingPathComponent(endpoint)
            .appendingPathComponent(revision)
        for component in path.split(separator: "/") {
            url.appendPathComponent(String(component))
        }
        return url
    }

    private func snapshotDirectory(repo: HuggingFace.Repo.ID, revision: String) -> URL {
        SnapshotCache.snapshotDirectory(repo: repo.description, revision: revision)
    }

    private func applyBearerToken(to request: inout URLRequest) {
        let environment = ProcessInfo.processInfo.environment
        let token = environment["HF_TOKEN"] ?? environment["HUGGING_FACE_HUB_TOKEN"]
        if let token, !token.isEmpty {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
    }

    private func validateHTTPResponse(_ response: URLResponse, data: Data, context: String) throws {
        guard let http = response as? HTTPURLResponse else {
            throw LocalHuggingFaceDownloaderError.invalidResponse(context)
        }
        guard 200..<300 ~= http.statusCode else {
            let body = String(data: data, encoding: .utf8) ?? ""
            throw LocalHuggingFaceDownloaderError.httpError(http.statusCode, body.isEmpty ? context : body)
        }
    }
}

private struct HubTreeEntry: Decodable, Sendable {
    let type: String
    let size: Int?
    let path: String
}

nonisolated func globMatches(_ pattern: String, _ path: String) -> Bool {
    if pattern == "*" || pattern == path {
        return true
    }
    if pattern.hasPrefix("*."), !pattern.dropFirst(1).contains("*") {
        return path.hasSuffix(String(pattern.dropFirst()))
    }
    if pattern.hasPrefix("*"), pattern.hasSuffix("*") {
        let needle = pattern.dropFirst().dropLast()
        return path.contains(needle)
    }
    if pattern.hasPrefix("*") {
        return path.hasSuffix(String(pattern.dropFirst()))
    }
    if pattern.hasSuffix("*") {
        return path.hasPrefix(String(pattern.dropLast()))
    }
    return false
}

nonisolated private func fileSizeIfExists(at url: URL) -> Int64 {
    guard let values = try? url.resourceValues(forKeys: [.fileSizeKey]),
          let fileSize = values.fileSize
    else {
        return 0
    }
    return Int64(fileSize)
}

nonisolated final class ProgressReporter: @unchecked Sendable {
    private let lock = NSLock()
    private nonisolated(unsafe) var lastCompletedUnitCount: Int64 = -1
    private nonisolated(unsafe) var lastReportTime = Date.distantPast
    private let minimumInterval: TimeInterval

    nonisolated init(minimumInterval: TimeInterval = 2) {
        self.minimumInterval = minimumInterval
    }

    nonisolated func shouldReport(_ progress: Progress) -> Bool {
        let now = Date()
        let completed = progress.completedUnitCount
        lock.lock()
        defer { lock.unlock() }

        let completedChanged = completed != lastCompletedUnitCount
        let enoughTimePassed = now.timeIntervalSince(lastReportTime) >= minimumInterval
        let firstReport = lastCompletedUnitCount < 0
        let finished = progress.totalUnitCount > 0 && completed >= progress.totalUnitCount
        guard firstReport || finished || (completedChanged && enoughTimePassed) else {
            return false
        }

        lastCompletedUnitCount = completed
        lastReportTime = now
        return true
    }
}

private nonisolated final class DownloadProgressSession: @unchecked Sendable {
    private let lock = NSLock()
    private nonisolated(unsafe) var receivedBytes: Int64 = 0

    nonisolated func addReceivedBytes(_ bytes: Int64) {
        lock.lock()
        receivedBytes += max(0, bytes)
        lock.unlock()
    }

    nonisolated func apply(to progress: Progress) {
        lock.lock()
        let bytes = receivedBytes
        lock.unlock()
        DownloadProgressUserInfo.setReceivedBytesThisSession(bytes, on: progress)
    }
}

private enum LocalHuggingFaceDownloaderError: LocalizedError {
    case invalidRepositoryID(String)
    case invalidResponse(String)
    case httpError(Int, String)
    case incompleteDownload(String, Int64, Int64)
    case noMatchingFiles(String, [String])
    case emptyRange(String, Int64, Int64)
    case invalidRange(String, Int64, Int64)

    var errorDescription: String? {
        switch self {
        case .invalidRepositoryID(let id):
            "Invalid Hugging Face repository ID: \(id)"
        case .invalidResponse(let context):
            "Invalid Hugging Face response while trying to \(context)"
        case .httpError(let statusCode, let detail):
            "Hugging Face request failed with HTTP \(statusCode): \(detail)"
        case .incompleteDownload(let path, let actualBytes, let expectedBytes):
            "Incomplete download for \(path): got \(actualBytes) bytes, expected \(expectedBytes)"
        case .noMatchingFiles(let id, let patterns):
            "No files in \(id) matched patterns \(patterns)"
        case .emptyRange(let path, let startByte, let endByte):
            "Empty response for \(path) bytes \(startByte)-\(endByte)"
        case .invalidRange(let path, let offset, let length):
            "Invalid range for \(path): offset \(offset), length \(length)"
        }
    }
}
