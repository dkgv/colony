import Foundation
import Testing
@testable import ColonyMac

struct SnapshotCacheTests {

    @Test func expectedManifestRoundTripAndCompleteness() throws {
        let scenario = try CacheScenario()
        defer { scenario.tearDown() }

        let manifest = ModelManifest(
            repo: scenario.repo,
            revision: scenario.revision,
            files: ["config.json": 12, "model.safetensors": 64]
        )

        #expect(SnapshotCache.loadExpectedManifest(repo: scenario.repo, revision: scenario.revision) == nil)
        #expect(!SnapshotCache.hasCompleteSnapshot(repo: scenario.repo, revision: scenario.revision))

        try scenario.place("config.json", bytes: 12)
        try scenario.place("model.safetensors", bytes: 64)
        try SnapshotCache.saveExpectedManifest(manifest)

        let loaded = try #require(
            SnapshotCache.loadExpectedManifest(repo: scenario.repo, revision: scenario.revision)
        )
        #expect(loaded == manifest)
        #expect(SnapshotCache.hasCompleteSnapshot(repo: scenario.repo, revision: scenario.revision))
    }

    @Test func hasCompleteSnapshotFalseWhenFileMissingOrWrongSize() throws {
        let scenario = try CacheScenario()
        defer { scenario.tearDown() }

        let manifest = ModelManifest(
            repo: scenario.repo,
            revision: scenario.revision,
            files: ["config.json": 12, "model.safetensors": 64]
        )
        try scenario.place("config.json", bytes: 12)
        try SnapshotCache.saveExpectedManifest(manifest)
        #expect(!SnapshotCache.hasCompleteSnapshot(repo: scenario.repo, revision: scenario.revision))

        try scenario.place("model.safetensors", bytes: 10)
        #expect(!SnapshotCache.hasCompleteSnapshot(repo: scenario.repo, revision: scenario.revision))

        try scenario.place("model.safetensors", bytes: 64)
        #expect(SnapshotCache.hasCompleteSnapshot(repo: scenario.repo, revision: scenario.revision))
    }

    @Test func presentManifestSkipsHiddenExpectedManifestFile() throws {
        let scenario = try CacheScenario()
        defer { scenario.tearDown() }

        try scenario.place("config.json", bytes: 8)
        try SnapshotCache.saveExpectedManifest(
            ModelManifest(repo: scenario.repo, revision: scenario.revision, files: ["config.json": 8])
        )

        let present = SnapshotCache.presentManifest(repo: scenario.repo, revision: scenario.revision)
        #expect(present.files.map(\.name) == ["config.json"])
        #expect(!present.files.contains { $0.name == SnapshotCache.expectedManifestFileName })
    }

    // MARK: - Helpers

    private final class CacheScenario: @unchecked Sendable {
        let repo: String
        let revision = "main"
        let snapshotDirectory: URL

        init() throws {
            repo = "test-owner/snapshot-cache-\(UUID().uuidString)"
            snapshotDirectory = SnapshotCache.snapshotDirectory(repo: repo, revision: revision)
            try FileManager.default.createDirectory(at: snapshotDirectory, withIntermediateDirectories: true)
        }

        func place(_ name: String, bytes: Int) throws {
            try Data(repeating: 0xAB, count: bytes)
                .write(to: snapshotDirectory.appendingPathComponent(name))
        }

        func tearDown() {
            // Remove the whole repo directory (parent of the revision snapshot).
            try? FileManager.default.removeItem(at: snapshotDirectory.deletingLastPathComponent())
        }
    }
}
