import Foundation
import Testing
@testable import ColonyMac

struct PeerCacheCoordinatorTests {

    @Test func skipsTransferWhenAllFilesAlreadyCached() async throws {
        let scenario = try Scenario()
        defer { scenario.tearDown() }
        try scenario.placeOnDisk("config.json", bytes: 100)
        try scenario.placeOnDisk("model.safetensors", bytes: 2_000)

        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "main",
            files: ["config.json": 100, "model.safetensors": 2_000]
        )
        let transport = scenario.makeTransport()
        let fallback = scenario.makeFallback()

        let report = try await PeerCacheCoordinator.ensureFilesPresent(
            manifest: manifest,
            snapshotDirectory: scenario.snapshotDirectory,
            peers: [scenario.peerA],
            transport: transport,
            huggingFaceFallback: fallback
        )

        #expect(await scenario.state.peerListCalls == 0)
        #expect(await scenario.state.peerFetchCalls == 0)
        #expect(await scenario.state.fallbackCalls == 0)
        #expect(report.skippedAlreadyCached.sorted() == ["config.json", "model.safetensors"])
        #expect(report.fromPeers.isEmpty)
        #expect(report.fromHuggingFace.isEmpty)
        #expect(
            SnapshotCache.hasCompleteSnapshot(
                in: scenario.snapshotDirectory,
                repo: "owner/model",
                revision: "main"
            )
        )
    }

    @Test func pullsMissingFilesFromPeerWhenAvailable() async throws {
        let scenario = try Scenario()
        defer { scenario.tearDown() }

        await scenario.state.publish(peer: scenario.peerA.displayName, files: [
            "config.json": 100,
            "model.safetensors": 2_000,
        ])
        await scenario.state.setByteSource(name: "config.json", bytes: Data(repeating: 0xAA, count: 100))
        await scenario.state.setByteSource(name: "model.safetensors", bytes: Data(repeating: 0xBB, count: 2_000))

        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "main",
            files: ["config.json": 100, "model.safetensors": 2_000]
        )

        let progressBox = ProgressBox()
        let report = try await PeerCacheCoordinator.ensureFilesPresent(
            manifest: manifest,
            snapshotDirectory: scenario.snapshotDirectory,
            peers: [scenario.peerA],
            transport: scenario.makeTransport(),
            huggingFaceFallback: scenario.makeFallback(),
            progress: { progressBox.append($0) }
        )

        #expect(await scenario.state.peerListCalls == 1)
        #expect(await scenario.state.peerFetchCalls == 2)
        #expect(await scenario.state.fallbackCalls == 0)
        #expect(report.fromPeers == [
            "config.json": "peer-a",
            "model.safetensors": "peer-a",
        ])
        #expect(report.fromHuggingFace.isEmpty)

        let last = try #require(progressBox.snapshot().last)
        #expect(last.bytesCompleted == 2_100)
        #expect(last.bytesTotal == 2_100)

        let configBytes = try Data(contentsOf: scenario.snapshotDirectory.appendingPathComponent("config.json"))
        #expect(configBytes.count == 100)
        let modelBytes = try Data(contentsOf: scenario.snapshotDirectory.appendingPathComponent("model.safetensors"))
        #expect(modelBytes.count == 2_000)
    }

    @Test func fallsBackToHuggingFaceForFilesNoPeerHas() async throws {
        let scenario = try Scenario()
        defer { scenario.tearDown() }

        await scenario.state.publish(peer: scenario.peerA.displayName, files: ["config.json": 100])
        await scenario.state.setByteSource(name: "config.json", bytes: Data(repeating: 0x11, count: 100))

        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "main",
            files: ["config.json": 100, "model.safetensors": 5_000]
        )

        let report = try await PeerCacheCoordinator.ensureFilesPresent(
            manifest: manifest,
            snapshotDirectory: scenario.snapshotDirectory,
            peers: [scenario.peerA],
            transport: scenario.makeTransport(),
            huggingFaceFallback: scenario.makeFallback()
        )

        #expect(report.fromPeers == ["config.json": "peer-a"])
        #expect(report.fromHuggingFace == ["model.safetensors"])
        #expect(await scenario.state.peerFetchCalls == 1)
        #expect(await scenario.state.fallbackCalls == 1)
        #expect(await scenario.state.fallbackRequestedFiles == ["model.safetensors"])
    }

    @Test func failsOverToNextPeerWhenFirstErrors() async throws {
        let scenario = try Scenario()
        defer { scenario.tearDown() }

        await scenario.state.publish(peer: scenario.peerA.displayName, files: ["config.json": 50])
        await scenario.state.publish(peer: scenario.peerB.displayName, files: ["config.json": 50])
        await scenario.state.setByteSource(name: "config.json", bytes: Data(repeating: 0xCC, count: 50))
        await scenario.state.setPeerError(peer: scenario.peerA.displayName, file: "config.json")

        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "main",
            files: ["config.json": 50]
        )

        let report = try await PeerCacheCoordinator.ensureFilesPresent(
            manifest: manifest,
            snapshotDirectory: scenario.snapshotDirectory,
            peers: [scenario.peerA, scenario.peerB],
            transport: scenario.makeTransport(),
            huggingFaceFallback: scenario.makeFallback()
        )

        #expect(report.fromPeers == ["config.json": "peer-b"])
        #expect(report.fromHuggingFace.isEmpty)
        #expect(await scenario.state.peerFetchCalls == 2)
    }

    @Test func throwsWhenNeitherPeerNorFallbackCanProvide() async throws {
        let scenario = try Scenario()
        defer { scenario.tearDown() }
        await scenario.state.disableFallbackWrite()

        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "main",
            files: ["model.safetensors": 1_000]
        )

        await #expect(throws: PeerCacheError.self) {
            _ = try await PeerCacheCoordinator.ensureFilesPresent(
                manifest: manifest,
                snapshotDirectory: scenario.snapshotDirectory,
                peers: [scenario.peerA],
                transport: scenario.makeTransport(),
                huggingFaceFallback: scenario.makeFallback()
            )
        }
    }

    @Test func skipsPeerThatLacksMatchingByteSize() async throws {
        let scenario = try Scenario()
        defer { scenario.tearDown() }
        await scenario.state.publish(peer: scenario.peerA.displayName, files: ["config.json": 999])

        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "main",
            files: ["config.json": 100]
        )

        let report = try await PeerCacheCoordinator.ensureFilesPresent(
            manifest: manifest,
            snapshotDirectory: scenario.snapshotDirectory,
            peers: [scenario.peerA],
            transport: scenario.makeTransport(),
            huggingFaceFallback: scenario.makeFallback()
        )

        #expect(await scenario.state.peerFetchCalls == 0)
        #expect(report.fromHuggingFace == ["config.json"])
        #expect(await scenario.state.fallbackRequestedFiles == ["config.json"])
    }

    @Test func resumesPartialPeerTransferFromIncompleteFile() async throws {
        let scenario = try Scenario()
        defer { scenario.tearDown() }

        let payload = Data((0..<1_000).map { UInt8($0 & 0xFF) })
        await scenario.state.publish(peer: scenario.peerA.displayName, files: ["weights.bin": Int64(payload.count)])
        await scenario.state.setByteSource(name: "weights.bin", bytes: payload)
        try Data(payload.prefix(400)).write(
            to: scenario.snapshotDirectory
                .appendingPathComponent("weights.bin")
                .appendingPathExtension("incomplete")
        )

        let progressBox = ProgressBox()
        let report = try await PeerCacheCoordinator.ensureFilesPresent(
            manifest: ModelManifest(
                repo: "owner/model",
                revision: "main",
                files: ["weights.bin": Int64(payload.count)]
            ),
            snapshotDirectory: scenario.snapshotDirectory,
            peers: [scenario.peerA],
            transport: scenario.makeTransport(),
            huggingFaceFallback: scenario.makeFallback(),
            progress: { progressBox.append($0) }
        )

        #expect(report.fromPeers == ["weights.bin": "peer-a"])
        #expect(progressBox.snapshot().first?.bytesCompleted == 400)
        let written = try Data(contentsOf: scenario.snapshotDirectory.appendingPathComponent("weights.bin"))
        #expect(written == payload)
        #expect(!FileManager.default.fileExists(
            atPath: scenario.snapshotDirectory
                .appendingPathComponent("weights.bin")
                .appendingPathExtension("incomplete")
                .path
        ))
    }

    // MARK: - Test scenario

    private actor MockState {
        var peerInventories: [String: [String: Int64]] = [:]
        var peerByteSources: [String: Data] = [:]
        var peerErrors: [String: Set<String>] = [:]

        var peerListCalls = 0
        var peerFetchCalls = 0
        var fallbackCalls = 0
        var fallbackRequestedFiles: [String] = []
        var fallbackWritesEnabled = true

        func publish(peer: String, files: [String: Int64]) {
            peerInventories[peer] = files
        }

        func setByteSource(name: String, bytes: Data) {
            peerByteSources[name] = bytes
        }

        func setPeerError(peer: String, file: String) {
            peerErrors[peer, default: []].insert(file)
        }

        func disableFallbackWrite() {
            fallbackWritesEnabled = false
        }

        // Atomic operations used by the mock transport/fallback closures.
        func registerListCall(peer: String, repo: String, revision: String) -> ModelManifest {
            peerListCalls += 1
            return ModelManifest(repo: repo, revision: revision, files: peerInventories[peer] ?? [:])
        }

        func registerFetchCall(peer: String, name: String) throws -> Data {
            peerFetchCalls += 1
            if let names = peerErrors[peer], names.contains(name) {
                throw PeerFileError.connectionFailed
            }
            guard let bytes = peerByteSources[name] else {
                throw PeerFileError.fileNotFound(name)
            }
            return bytes
        }

        func registerFallback(files: [ModelFileEntry]) -> Bool {
            fallbackCalls += 1
            fallbackRequestedFiles = files.map(\.name)
            return fallbackWritesEnabled
        }
    }

    private final class ProgressBox: @unchecked Sendable {
        private let lock = NSLock()
        private var values: [PeerCacheProgress] = []

        func append(_ value: PeerCacheProgress) {
            lock.lock(); defer { lock.unlock() }
            values.append(value)
        }

        func snapshot() -> [PeerCacheProgress] {
            lock.lock(); defer { lock.unlock() }
            return values
        }
    }

    private final class Scenario: @unchecked Sendable {
        let tempDirectory: URL
        let snapshotDirectory: URL
        let peerA = PeerCacheEndpoint(host: "10.0.0.2", controlPort: 1, fileServerPort: 2, displayName: "peer-a")
        let peerB = PeerCacheEndpoint(host: "10.0.0.3", controlPort: 3, fileServerPort: 4, displayName: "peer-b")
        let state = MockState()

        init() throws {
            tempDirectory = FileManager.default.temporaryDirectory
                .appendingPathComponent("PeerCacheCoordinatorTests-\(UUID().uuidString)")
            snapshotDirectory = tempDirectory.appendingPathComponent("snapshot")
            try FileManager.default.createDirectory(at: snapshotDirectory, withIntermediateDirectories: true)
        }

        func placeOnDisk(_ name: String, bytes: Int) throws {
            let data = Data(repeating: 0, count: bytes)
            try data.write(to: snapshotDirectory.appendingPathComponent(name))
        }

        func makeTransport() -> PeerCacheTransport {
            let state = state
            return PeerCacheTransport(
                listCachedFiles: { peer, repo, revision in
                    await state.registerListCall(peer: peer.displayName, repo: repo, revision: revision)
                },
                fetchFile: { peer, request, destination, progress in
                    let bytes = try await state.registerFetchCall(peer: peer.displayName, name: request.name)
                    let offset = max(0, min(Int(request.offset), bytes.count))
                    let chunk = bytes[offset..<bytes.count]
                    try FileManager.default.createDirectory(
                        at: destination.deletingLastPathComponent(),
                        withIntermediateDirectories: true
                    )
                    if request.offset > 0,
                       FileManager.default.fileExists(atPath: destination.path),
                       let handle = try? FileHandle(forWritingTo: destination) {
                        defer { try? handle.close() }
                        try handle.seekToEnd()
                        try handle.write(contentsOf: Data(chunk))
                    } else {
                        try Data(chunk).write(to: destination)
                    }
                    progress(request.offset + Int64(chunk.count))
                    return request.offset + Int64(chunk.count)
                }
            )
        }

        func makeFallback() -> HuggingFaceFallback {
            let state = state
            return HuggingFaceFallback(fetch: { _, _, files, snapshotDirectory, progress in
                let shouldWrite = await state.registerFallback(files: files)
                guard shouldWrite else { return }
                var written: Int64 = 0
                for file in files {
                    let data = Data(repeating: 0xFF, count: Int(file.size))
                    try data.write(to: snapshotDirectory.appendingPathComponent(file.name))
                    written += file.size
                    progress(written)
                }
            })
        }

        func tearDown() {
            try? FileManager.default.removeItem(at: tempDirectory)
        }
    }
}
