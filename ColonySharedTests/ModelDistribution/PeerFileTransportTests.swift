import Foundation
import Testing
@testable import ColonyMac

struct PeerFileTransportTests {

    @Test func fetchesWholeFileFromPeer() async throws {
        let scenario = try await Scenario.start()
        defer { scenario.tearDown() }

        let payload = Data((0..<(2 << 20)).map { UInt8($0 & 0xFF) }) // ~2 MB, spans chunks
        try await scenario.writeSnapshotFile(name: "model.safetensors", bytes: payload)

        let destination = scenario.tempDirectory.appendingPathComponent("fetched.bin")
        var observed: [Int64] = []
        let result = try await PeerFileClient.fetch(
            host: "127.0.0.1",
            port: scenario.serverPort,
            request: PeerFileRequest(
                repo: scenario.repo,
                revision: scenario.revision,
                name: "model.safetensors"
            ),
            destination: destination,
            progress: { observed.append($0) }
        )

        #expect(result.bytesWritten == Int64(payload.count))
        #expect(result.totalSize == Int64(payload.count))
        #expect(observed.last == Int64(payload.count))
        let written = try Data(contentsOf: destination)
        #expect(written == payload)
    }

    @Test func fetchesByteRange() async throws {
        let scenario = try await Scenario.start()
        defer { scenario.tearDown() }

        let payload = Data((0..<4096).map { UInt8($0 & 0xFF) })
        try await scenario.writeSnapshotFile(name: "config.json", bytes: payload)

        let destination = scenario.tempDirectory.appendingPathComponent("slice.bin")
        let result = try await PeerFileClient.fetch(
            host: "127.0.0.1",
            port: scenario.serverPort,
            request: PeerFileRequest(
                repo: scenario.repo,
                revision: scenario.revision,
                name: "config.json",
                offset: 1000,
                length: 500
            ),
            destination: destination
        )

        #expect(result.bytesWritten == 500)
        #expect(result.totalSize == Int64(payload.count))
        let written = try Data(contentsOf: destination)
        #expect(written == payload[1000..<1500])
        #expect(result.sha256 == SparseRangeStore.sha256(Data(payload[1000..<1500])))
    }

    @Test func writesByteRangeAtOriginalOffsetInSparseDestination() async throws {
        let scenario = try await Scenario.start()
        defer { scenario.tearDown() }

        let payload = Data((0..<4096).map { UInt8($0 & 0xFF) })
        try await scenario.writeSnapshotFile(name: "model.safetensors", bytes: payload)

        let destination = scenario.tempDirectory.appendingPathComponent("sparse.bin")
        let result = try await PeerFileClient.fetch(
            host: "127.0.0.1",
            port: scenario.serverPort,
            request: PeerFileRequest(
                repo: scenario.repo,
                revision: scenario.revision,
                name: "model.safetensors",
                offset: 1000,
                length: 500
            ),
            destination: destination,
            destinationOffset: 1000,
            destinationLogicalSize: Int64(payload.count)
        )

        #expect(result.bytesWritten == 500)
        let handle = try FileHandle(forReadingFrom: destination)
        try handle.seek(toOffset: 1000)
        let written = try handle.read(upToCount: 500)
        try handle.close()
        #expect(written == Data(payload[1000..<1500]))
        #expect(fileSize(destination) == Int64(payload.count))
    }

    private func fileSize(_ url: URL) -> Int64 {
        let attributes = try? FileManager.default.attributesOfItem(atPath: url.path)
        return (attributes?[.size] as? NSNumber)?.int64Value ?? 0
    }

    @Test func returnsNotFoundForMissingFile() async throws {
        let scenario = try await Scenario.start()
        defer { scenario.tearDown() }

        let destination = scenario.tempDirectory.appendingPathComponent("nope.bin")
        await #expect(throws: PeerFileError.self) {
            _ = try await PeerFileClient.fetch(
                host: "127.0.0.1",
                port: scenario.serverPort,
                request: PeerFileRequest(
                    repo: scenario.repo,
                    revision: scenario.revision,
                    name: "missing.safetensors"
                ),
                destination: destination
            )
        }
    }

    @Test func sparsePeerServesOnlyVerifiedRanges() async throws {
        let scenario = try await Scenario.start()
        defer { scenario.tearDown() }
        let store = try SparseRangeStore(
            root: scenario.snapshotDirectory,
            repository: scenario.repo,
            revision: scenario.revision,
            sourceFile: "sparse.safetensors",
            sourceSize: 4096
        )
        let verified = Data(repeating: 0xCC, count: 128)
        try await store.write(verified, at: 512)

        let destination = scenario.tempDirectory.appendingPathComponent("verified.bin")
        _ = try await PeerFileClient.fetch(
            host: "127.0.0.1",
            port: scenario.serverPort,
            request: PeerFileRequest(
                repo: scenario.repo,
                revision: scenario.revision,
                name: "sparse.safetensors",
                offset: 512,
                length: 128,
                requiresVerifiedSparseRange: true
            ),
            destination: destination
        )
        #expect(try Data(contentsOf: destination) == verified)

        await #expect(throws: PeerFileError.self) {
            _ = try await PeerFileClient.fetch(
                host: "127.0.0.1",
                port: scenario.serverPort,
                request: PeerFileRequest(
                    repo: scenario.repo,
                    revision: scenario.revision,
                    name: "sparse.safetensors",
                    offset: 1024,
                    length: 128,
                    requiresVerifiedSparseRange: true
                ),
                destination: destination
            )
        }
    }

    @Test func rejectsPathTraversal() async throws {
        let scenario = try await Scenario.start()
        defer { scenario.tearDown() }

        let destination = scenario.tempDirectory.appendingPathComponent("escape.bin")
        await #expect(throws: PeerFileError.self) {
            _ = try await PeerFileClient.fetch(
                host: "127.0.0.1",
                port: scenario.serverPort,
                request: PeerFileRequest(
                    repo: scenario.repo,
                    revision: scenario.revision,
                    name: "../escape.bin"
                ),
                destination: destination
            )
        }
    }

    @Test func rejectsOutOfBoundsRange() async throws {
        let scenario = try await Scenario.start()
        defer { scenario.tearDown() }

        let payload = Data(repeating: 0xAB, count: 100)
        try await scenario.writeSnapshotFile(name: "tiny.bin", bytes: payload)

        let destination = scenario.tempDirectory.appendingPathComponent("oob.bin")
        await #expect(throws: PeerFileError.self) {
            _ = try await PeerFileClient.fetch(
                host: "127.0.0.1",
                port: scenario.serverPort,
                request: PeerFileRequest(
                    repo: scenario.repo,
                    revision: scenario.revision,
                    name: "tiny.bin",
                    offset: 80,
                    length: 1000
                ),
                destination: destination
            )
        }
    }

    @Test func validatorAcceptsNestedRelativePaths() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ValidatorTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let resolved = try PeerFilePathValidator.resolveSafePath(
            name: "tokenizer/tokenizer.json",
            in: directory
        )
        #expect(resolved.path.hasSuffix("/tokenizer/tokenizer.json"))
    }

    @Test func validatorRejectsAbsolutePaths() {
        let directory = FileManager.default.temporaryDirectory
        #expect(throws: PeerFileError.self) {
            _ = try PeerFilePathValidator.resolveSafePath(name: "/etc/passwd", in: directory)
        }
    }

    @Test func validatorRejectsDotDotEvenWhenResolvingStaysInside() {
        let directory = FileManager.default.temporaryDirectory
        #expect(throws: PeerFileError.self) {
            _ = try PeerFilePathValidator.resolveSafePath(name: "a/../b", in: directory)
        }
    }

    // MARK: - Test scenario

    private final class Scenario {
        let server: PeerFileServer
        let serverPort: UInt16
        let tempDirectory: URL
        let repo: String
        let revision: String
        let snapshotDirectory: URL

        private init(
            server: PeerFileServer,
            serverPort: UInt16,
            tempDirectory: URL,
            repo: String,
            revision: String,
            snapshotDirectory: URL
        ) {
            self.server = server
            self.serverPort = serverPort
            self.tempDirectory = tempDirectory
            self.repo = repo
            self.revision = revision
            self.snapshotDirectory = snapshotDirectory
        }

        static func start() async throws -> Scenario {
            let tempDirectory = FileManager.default.temporaryDirectory
                .appendingPathComponent("PeerFileTransportTests-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: tempDirectory, withIntermediateDirectories: true)

            let repo = "owner/model"
            let revision = "main"
            let snapshotDirectory = tempDirectory
                .appendingPathComponent("snapshots/owner-model/main")
            try FileManager.default.createDirectory(at: snapshotDirectory, withIntermediateDirectories: true)

            let server = PeerFileServer(
                port: 0,
                snapshotDirectoryFor: { askedRepo, askedRevision in
                    #expect(askedRepo == repo)
                    #expect(askedRevision == revision)
                    return snapshotDirectory
                }
            )
            try server.start()
            // The kernel resolves the port asynchronously after start(); poll briefly.
            var attempts = 0
            while server.boundPort == 0 && attempts < 50 {
                try await Task.sleep(nanoseconds: 10_000_000)
                attempts += 1
            }

            return Scenario(
                server: server,
                serverPort: server.boundPort,
                tempDirectory: tempDirectory,
                repo: repo,
                revision: revision,
                snapshotDirectory: snapshotDirectory
            )
        }

        func writeSnapshotFile(name: String, bytes: Data) async throws {
            let url = snapshotDirectory.appendingPathComponent(name)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try bytes.write(to: url)
        }

        func tearDown() {
            server.stop()
            try? FileManager.default.removeItem(at: tempDirectory)
        }
    }
}
