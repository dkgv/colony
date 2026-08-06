import CryptoKit
import Foundation

nonisolated struct VerifiedFileInterval: Codable, Hashable, Sendable {
    var offset: UInt64
    var length: UInt64
    var sha256: String

    var endOffset: UInt64 {
        offset + length
    }
}

nonisolated struct SparseRangeManifest: Codable, Equatable, Sendable {
    var repository: String
    var revision: String
    var sourceFile: String
    var sourceSize: UInt64
    var intervals: [VerifiedFileInterval]
}

actor SparseRangeStore {
    let fileURL: URL
    let manifestURL: URL

    private(set) var manifest: SparseRangeManifest
    private var newlyWrittenIntervals: [VerifiedFileInterval] = []

    init(
        root: URL,
        repository: String,
        revision: String,
        sourceFile: String,
        sourceSize: UInt64
    ) throws {
        guard sourceSize <= UInt64(Int64.max) else {
            throw SparseRangeStoreError.sourceFileTooLarge(sourceSize)
        }
        let fileURL = try PeerFilePathValidator.resolveSafePath(name: sourceFile, in: root)
        self.fileURL = fileURL
        self.manifestURL = fileURL.appendingPathExtension("colony-ranges.json")

        if FileManager.default.fileExists(atPath: manifestURL.path) {
            let data = try Data(contentsOf: manifestURL)
            let decoded = try JSONDecoder().decode(SparseRangeManifest.self, from: data)
            guard decoded.repository == repository,
                  decoded.revision == revision,
                  decoded.sourceFile == sourceFile,
                  decoded.sourceSize == sourceSize else {
                throw SparseRangeStoreError.identityMismatch
            }
            self.manifest = decoded
        } else {
            self.manifest = SparseRangeManifest(
                repository: repository,
                revision: revision,
                sourceFile: sourceFile,
                sourceSize: sourceSize,
                intervals: []
            )
        }

        try FileManager.default.createDirectory(
            at: fileURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        if !FileManager.default.fileExists(atPath: fileURL.path) {
            FileManager.default.createFile(atPath: fileURL.path, contents: nil)
        }
        let handle = try FileHandle(forWritingTo: fileURL)
        defer { try? handle.close() }
        try handle.truncate(atOffset: sourceSize)
    }

    func contains(offset: UInt64, length: UInt64) -> Bool {
        guard let end = checkedEnd(offset: offset, length: length),
              end <= manifest.sourceSize else {
            return false
        }
        if length == 0 {
            return true
        }
        return mergedIntervals().contains { interval in
            interval.offset <= offset && interval.endOffset >= end
        }
    }

    func write(_ data: Data, at offset: UInt64, expectedSHA256: String? = nil) throws {
        let length = UInt64(data.count)
        guard let end = checkedEnd(offset: offset, length: length),
              end <= manifest.sourceSize else {
            throw SparseRangeStoreError.rangeOutOfBounds(
                offset: offset,
                length: length,
                sourceSize: manifest.sourceSize
            )
        }
        let digest = Self.sha256(data)
        if let expectedSHA256, digest.caseInsensitiveCompare(expectedSHA256) != .orderedSame {
            throw SparseRangeStoreError.checksumMismatch(expected: expectedSHA256, actual: digest)
        }
        guard length > 0 else { return }

        // A write may partially overlap what is already stored: the transfer chunk layout is
        // derived from the stage's required ranges, so it shifts whenever the shard plan does.
        // Bytes already verified must agree with this copy; only the gaps between them are new.
        try confirmVerifiedRegionsMatch(data, at: offset, end: end)
        let gaps = unverifiedGaps(offset: offset, end: end)
        guard !gaps.isEmpty else { return }

        let handle = try FileHandle(forWritingTo: fileURL)
        defer { try? handle.close() }
        var written: [VerifiedFileInterval] = []
        for gap in gaps {
            let slice = data.subdata(in: sliceBounds(for: gap, in: data, base: offset))
            try handle.seek(toOffset: gap.offset)
            try handle.write(contentsOf: slice)
            written.append(
                VerifiedFileInterval(
                    offset: gap.offset,
                    length: UInt64(slice.count),
                    sha256: Self.sha256(slice)
                )
            )
        }
        try handle.synchronize()

        manifest.intervals.append(contentsOf: written)
        manifest.intervals.sort { $0.offset < $1.offset }
        newlyWrittenIntervals.append(contentsOf: written)
        try persistManifest()
    }

    func read(offset: UInt64, length: UInt64) throws -> Data {
        guard contains(offset: offset, length: length) else {
            throw SparseRangeStoreError.unverifiedRange(offset: offset, length: length)
        }
        guard length <= UInt64(Int.max) else {
            throw SparseRangeStoreError.rangeTooLarge(length)
        }
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        try handle.seek(toOffset: offset)
        let data = try handle.read(upToCount: Int(length)) ?? Data()
        guard UInt64(data.count) == length else {
            throw SparseRangeStoreError.truncatedRead(expected: length, actual: UInt64(data.count))
        }
        return data
    }

    /// Re-reads every interval in the manifest. Cost scales with everything ever staged, so
    /// callers that only need to confirm their own writes landed should prefer
    /// ``verifyNewlyWrittenIntervals()``.
    func verifyStoredIntervals() throws {
        try verify(manifest.intervals)
    }

    /// Re-reads only the intervals this store instance wrote, which is what a preparation pass
    /// needs to confirm its writes reached disk intact. Intervals carried over from an earlier
    /// run were verified when they were written.
    func verifyNewlyWrittenIntervals() throws {
        try verify(newlyWrittenIntervals)
    }

    private func verify(_ intervals: [VerifiedFileInterval]) throws {
        guard !intervals.isEmpty else { return }
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }

        for interval in intervals {
            guard interval.length <= UInt64(Int.max) else {
                throw SparseRangeStoreError.rangeTooLarge(interval.length)
            }
            try handle.seek(toOffset: interval.offset)
            let data = try handle.read(upToCount: Int(interval.length)) ?? Data()
            let actual = Self.sha256(data)
            guard UInt64(data.count) == interval.length,
                  actual.caseInsensitiveCompare(interval.sha256) == .orderedSame else {
                throw SparseRangeStoreError.checksumMismatch(
                    expected: interval.sha256,
                    actual: actual
                )
            }
        }
    }

    private func persistManifest() throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(manifest).write(to: manifestURL, options: .atomic)
    }

    private func mergedIntervals() -> [(offset: UInt64, endOffset: UInt64)] {
        var result: [(offset: UInt64, endOffset: UInt64)] = []
        for interval in manifest.intervals.sorted(by: { $0.offset < $1.offset }) {
            guard interval.length > 0 else { continue }
            if let last = result.last, interval.offset <= last.endOffset {
                result[result.count - 1].endOffset = max(last.endOffset, interval.endOffset)
            } else {
                result.append((interval.offset, interval.endOffset))
            }
        }
        return result
    }

    /// Portions of `[offset, end)` that are already covered by a verified interval, in order.
    private func verifiedRegions(offset: UInt64, end: UInt64) -> [(offset: UInt64, endOffset: UInt64)] {
        mergedIntervals().compactMap { interval in
            let lower = max(interval.offset, offset)
            let upper = min(interval.endOffset, end)
            return lower < upper ? (lower, upper) : nil
        }
    }

    /// Portions of `[offset, end)` that no verified interval covers, in order.
    private func unverifiedGaps(offset: UInt64, end: UInt64) -> [(offset: UInt64, endOffset: UInt64)] {
        var gaps: [(offset: UInt64, endOffset: UInt64)] = []
        var cursor = offset
        for region in verifiedRegions(offset: offset, end: end) {
            if cursor < region.offset {
                gaps.append((cursor, region.offset))
            }
            cursor = max(cursor, region.endOffset)
        }
        if cursor < end {
            gaps.append((cursor, end))
        }
        return gaps
    }

    private func confirmVerifiedRegionsMatch(_ data: Data, at offset: UInt64, end: UInt64) throws {
        let regions = verifiedRegions(offset: offset, end: end)
        guard !regions.isEmpty else { return }
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        for region in regions {
            let count = Int(region.endOffset - region.offset)
            try handle.seek(toOffset: region.offset)
            let stored = try handle.read(upToCount: count) ?? Data()
            let incoming = data.subdata(in: sliceBounds(for: region, in: data, base: offset))
            guard stored.count == count, stored == incoming else {
                throw SparseRangeStoreError.checksumMismatch(
                    expected: Self.sha256(stored),
                    actual: Self.sha256(incoming)
                )
            }
        }
    }

    private func sliceBounds(
        for region: (offset: UInt64, endOffset: UInt64),
        in data: Data,
        base: UInt64
    ) -> Range<Int> {
        let lower = data.startIndex + Int(region.offset - base)
        let upper = data.startIndex + Int(region.endOffset - base)
        return lower..<upper
    }

    private func checkedEnd(offset: UInt64, length: UInt64) -> UInt64? {
        let (end, overflow) = offset.addingReportingOverflow(length)
        return overflow ? nil : end
    }

    nonisolated static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}

nonisolated enum SparseRangeStoreError: Error, LocalizedError, Equatable {
    case identityMismatch
    case sourceFileTooLarge(UInt64)
    case rangeOutOfBounds(offset: UInt64, length: UInt64, sourceSize: UInt64)
    case rangeTooLarge(UInt64)
    case unverifiedRange(offset: UInt64, length: UInt64)
    case checksumMismatch(expected: String, actual: String)
    case truncatedRead(expected: UInt64, actual: UInt64)

    var errorDescription: String? {
        switch self {
        case .identityMismatch:
            "The sparse range manifest belongs to a different checkpoint."
        case .sourceFileTooLarge(let size):
            "The source file size \(size) is not supported on this platform."
        case .rangeOutOfBounds(let offset, let length, let size):
            "Range [\(offset), \(offset + length)) exceeds source size \(size)."
        case .rangeTooLarge(let length):
            "Range length \(length) exceeds the platform read limit."
        case .unverifiedRange(let offset, let length):
            "Range [\(offset), \(offset + length)) has not been verified."
        case .checksumMismatch(let expected, let actual):
            "Range checksum mismatch: expected \(expected), got \(actual)."
        case .truncatedRead(let expected, let actual):
            "Sparse range read was truncated: expected \(expected), got \(actual)."
        }
    }
}
