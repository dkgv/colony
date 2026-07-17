import Foundation
import Testing
@testable import ColonyMac

struct ModelManifestTests {

    @Test func filesAreSortedByName() {
        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "main",
            files: [
                ModelFileEntry(name: "model-00002-of-00002.safetensors", size: 2),
                ModelFileEntry(name: "config.json", size: 1),
                ModelFileEntry(name: "model-00001-of-00002.safetensors", size: 3),
            ]
        )
        #expect(manifest.files.map(\.name) == [
            "config.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ])
    }

    @Test func totalBytesSumsAllEntries() {
        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "main",
            files: ["a": 100, "b": 250, "c": 50]
        )
        #expect(manifest.totalBytes == 400)
    }

    @Test func emptyManifestIsEmpty() {
        let manifest = ModelManifest(repo: "owner/model", revision: "main", files: [])
        #expect(manifest.isEmpty)
        #expect(manifest.totalBytes == 0)
    }

    @Test func codableRoundTrip() throws {
        let original = ModelManifest(
            repo: "owner/model",
            revision: "abc123",
            files: ["config.json": 1024, "model.safetensors": 50_000_000]
        )
        let data = try JSONEncoder().encode(original)
        let decoded = try JSONDecoder().decode(ModelManifest.self, from: data)
        #expect(decoded == original)
    }

    @Test func missingFilesIdentifiesAbsentFile() throws {
        let directory = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try writeFile(named: "config.json", bytes: 10, in: directory)

        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "main",
            files: ["config.json": 10, "model.safetensors": 1_000]
        )

        #expect(manifest.missingFiles(in: directory).map(\.name) == ["model.safetensors"])
        #expect(manifest.presentFiles(in: directory).map(\.name) == ["config.json"])
    }

    @Test func missingFilesIdentifiesWrongSizeAsMissing() throws {
        let directory = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try writeFile(named: "model.safetensors", bytes: 500, in: directory)

        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "main",
            files: ["model.safetensors": 1_000]
        )

        let missing = manifest.missingFiles(in: directory)
        #expect(missing.count == 1)
        #expect(missing.first?.name == "model.safetensors")
        #expect(manifest.presentFiles(in: directory).isEmpty)
    }

    @Test func presentFilesEmptyWhenDirectoryDoesNotExist() {
        let directory = URL(fileURLWithPath: "/tmp/colony-nonexistent-\(UUID().uuidString)")
        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "main",
            files: ["model.safetensors": 1_000]
        )
        #expect(manifest.presentFiles(in: directory).isEmpty)
        #expect(manifest.missingFiles(in: directory).count == 1)
    }

    @Test func presentFilesHandlesNestedPaths() throws {
        let directory = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(
            at: directory.appendingPathComponent("tokenizer"),
            withIntermediateDirectories: true
        )
        try writeFile(named: "tokenizer/tokenizer.json", bytes: 42, in: directory)

        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "main",
            files: ["tokenizer/tokenizer.json": 42]
        )

        #expect(manifest.presentFiles(in: directory).map(\.name) == ["tokenizer/tokenizer.json"])
        #expect(manifest.missingFiles(in: directory).isEmpty)
    }

    // MARK: - Helpers

    private func makeTempDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ModelManifestTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    private func writeFile(named name: String, bytes: Int, in directory: URL) throws {
        let data = Data(repeating: 0, count: bytes)
        try data.write(to: directory.appendingPathComponent(name))
    }
}
