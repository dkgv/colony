import Foundation
import Testing
@testable import ColonyMac

struct SparseRangeStoreTests {
    @Test func refusesHolesAndReadsVerifiedRanges() async throws {
        let scenario = try Scenario()
        defer { scenario.cleanUp() }
        let store = try SparseRangeStore(
            root: scenario.root,
            repository: "owner/model",
            revision: "pinned-sha",
            sourceFile: "model.safetensors",
            sourceSize: 4096
        )

        let bytes = Data((0..<64).map(UInt8.init))
        try await store.write(bytes, at: 1024)

        #expect(await store.contains(offset: 1024, length: 64))
        #expect(await !store.contains(offset: 1000, length: 88))
        let loaded = try await store.read(offset: 1024, length: 64)
        #expect(loaded == bytes)
        await #expect(throws: SparseRangeStoreError.self) {
            _ = try await store.read(offset: 1000, length: 88)
        }
    }

    @Test func fillsOnlyTheGapsWhenAWriteOverlapsVerifiedBytes() async throws {
        let scenario = try Scenario()
        defer { scenario.cleanUp() }
        let store = try SparseRangeStore(
            root: scenario.root,
            repository: "owner/model",
            revision: "pinned-sha",
            sourceFile: "model.safetensors",
            sourceSize: 4096
        )

        let source = Data((0..<256).map { UInt8($0 % 251) })
        func slice(_ range: Range<Int>) -> Data { source.subdata(in: range) }

        // Stage two islands, then write a chunk spanning both plus the gap between them.
        try await store.write(slice(0..<32), at: 0)
        try await store.write(slice(96..<128), at: 96)
        try await store.write(slice(0..<160), at: 0)

        #expect(await store.contains(offset: 0, length: 160))
        #expect(try await store.read(offset: 0, length: 160) == slice(0..<160))
        try await store.verifyStoredIntervals()
    }

    @Test func rejectsOverlappingWriteThatDisagreesWithVerifiedBytes() async throws {
        let scenario = try Scenario()
        defer { scenario.cleanUp() }
        let store = try SparseRangeStore(
            root: scenario.root,
            repository: "owner/model",
            revision: "pinned-sha",
            sourceFile: "model.safetensors",
            sourceSize: 4096
        )

        try await store.write(Data(repeating: 0xAA, count: 32), at: 32)
        await #expect(throws: SparseRangeStoreError.self) {
            try await store.write(Data(repeating: 0xBB, count: 64), at: 0)
        }
        // The rejected write must not have advanced coverage past the original island.
        #expect(await !store.contains(offset: 0, length: 64))
    }

    @Test func newlyWrittenVerificationCoversOnlyThisSessionsWrites() async throws {
        let scenario = try Scenario()
        defer { scenario.cleanUp() }
        func open() throws -> SparseRangeStore {
            try SparseRangeStore(
                root: scenario.root,
                repository: "owner/model",
                revision: "pinned-sha",
                sourceFile: "model.safetensors",
                sourceSize: 4096
            )
        }

        let first = try open()
        try await first.write(Data(repeating: 0x11, count: 64), at: 0)

        // Corrupt the bytes the earlier session wrote, then reopen and write elsewhere.
        let handle = try FileHandle(forWritingTo: await first.fileURL)
        try handle.seek(toOffset: 0)
        try handle.write(contentsOf: Data(repeating: 0xFF, count: 64))
        try handle.close()

        let resumed = try open()
        try await resumed.write(Data(repeating: 0x22, count: 64), at: 128)
        // Only this session's write is checked, so the pre-existing damage does not surface here.
        try await resumed.verifyNewlyWrittenIntervals()
        await #expect(throws: SparseRangeStoreError.self) {
            try await resumed.verifyStoredIntervals()
        }
    }

    @Test func repeatedIdenticalWriteIsANoOp() async throws {
        let scenario = try Scenario()
        defer { scenario.cleanUp() }
        let store = try SparseRangeStore(
            root: scenario.root,
            repository: "owner/model",
            revision: "pinned-sha",
            sourceFile: "model.safetensors",
            sourceSize: 4096
        )

        let bytes = Data((0..<48).map(UInt8.init))
        try await store.write(bytes, at: 64)
        try await store.write(bytes, at: 64)

        #expect(await store.manifest.intervals.count == 1)
        #expect(try await store.read(offset: 64, length: 48) == bytes)
    }

    @Test func resumesVerifiedManifestAndDetectsCorruption() async throws {
        let scenario = try Scenario()
        defer { scenario.cleanUp() }
        let first = try SparseRangeStore(
            root: scenario.root,
            repository: "owner/model",
            revision: "pinned-sha",
            sourceFile: "nested/model.safetensors",
            sourceSize: 2048
        )
        let bytes = Data(repeating: 0x5A, count: 128)
        try await first.write(bytes, at: 512)

        let resumed = try SparseRangeStore(
            root: scenario.root,
            repository: "owner/model",
            revision: "pinned-sha",
            sourceFile: "nested/model.safetensors",
            sourceSize: 2048
        )
        #expect(await resumed.contains(offset: 512, length: 128))
        try await resumed.verifyStoredIntervals()

        let fileURL = await resumed.fileURL
        let handle = try FileHandle(forWritingTo: fileURL)
        try handle.seek(toOffset: 520)
        try handle.write(contentsOf: Data([0x00]))
        try handle.close()

        await #expect(throws: SparseRangeStoreError.self) {
            try await resumed.verifyStoredIntervals()
        }
    }

    @Test func rejectsManifestFromDifferentRevision() async throws {
        let scenario = try Scenario()
        defer { scenario.cleanUp() }
        let first = try SparseRangeStore(
            root: scenario.root,
            repository: "owner/model",
            revision: "revision-a",
            sourceFile: "model.safetensors",
            sourceSize: 128
        )
        try await first.write(Data([1]), at: 0)

        #expect(throws: SparseRangeStoreError.self) {
            _ = try SparseRangeStore(
                root: scenario.root,
                repository: "owner/model",
                revision: "revision-b",
                sourceFile: "model.safetensors",
                sourceSize: 128
            )
        }
    }

    private struct Scenario {
        let root: URL

        init() throws {
            root = FileManager.default.temporaryDirectory
                .appendingPathComponent("SparseRangeStoreTests-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        }

        func cleanUp() {
            try? FileManager.default.removeItem(at: root)
        }
    }
}
