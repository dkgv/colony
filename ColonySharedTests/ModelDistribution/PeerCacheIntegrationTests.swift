import Foundation
import Testing
@testable import ColonyMac

// End-to-end integration test: two real PeerFileServer instances on loopback sockets.
// One device (serverA) has a file; the other (serverB) is empty. The coordinator runs
// PeerCacheCoordinator.ensureFilesPresent with serverA as the only peer.
// The HuggingFace fallback must NOT be called — everything should come from the peer.
struct PeerCacheIntegrationTests {

    @Test func pullsFileFromRealPeerFileServer() async throws {
        let contentA = Data(repeating: 0xAB, count: 4096)
        let snapshotA = try makeSnapshotDir("peer-a")
        defer { try? FileManager.default.removeItem(at: snapshotA.parent) }
        try contentA.write(to: snapshotA.dir.appendingPathComponent("weights.bin"))

        let serverA = PeerFileServer(
            port: 0,
            snapshotDirectoryFor: { _, _ in await MainActor.run { snapshotA.dir } }
        )
        try serverA.start()
        defer { serverA.stop() }
        let portA = serverA.boundPort

        let snapshotB = try makeSnapshotDir("peer-b")
        defer { try? FileManager.default.removeItem(at: snapshotB.parent) }

        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "main",
            files: ["weights.bin": Int64(contentA.count)]
        )

        var fallbackCalled = false
        let fallback = HuggingFaceFallback { _, _, _, _, _ in
            fallbackCalled = true
        }

        let peerA = PeerCacheEndpoint(
            host: "127.0.0.1",
            controlPort: 0,
            fileServerPort: portA,
            displayName: "peer-a"
        )

        // Transport: listCachedFiles returns the full manifest (stub); fetchFile uses real PeerFileClient.
        let transport = PeerCacheTransport(
            listCachedFiles: { _, repo, revision in
                ModelManifest(repo: repo, revision: revision, files: ["weights.bin": Int64(contentA.count)])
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

        let report = try await PeerCacheCoordinator.ensureFilesPresent(
            manifest: manifest,
            snapshotDirectory: snapshotB.dir,
            peers: [peerA],
            transport: transport,
            huggingFaceFallback: fallback
        )

        #expect(!fallbackCalled)
        #expect(report.fromPeers == ["weights.bin": "peer-a"])
        #expect(report.fromHuggingFace.isEmpty)

        let received = try Data(contentsOf: snapshotB.dir.appendingPathComponent("weights.bin"))
        #expect(received == contentA)
    }

    @Test func fallsBackToHuggingFaceWhenPeerConnectionFails() async throws {
        let snapshotDir = try makeSnapshotDir("client")
        defer { try? FileManager.default.removeItem(at: snapshotDir.parent) }

        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "main",
            files: ["weights.bin": 100]
        )

        var fallbackCalled = false
        let fallback = HuggingFaceFallback { _, _, files, dir, progress in
            fallbackCalled = true
            for file in files {
                let data = Data(repeating: 0xFF, count: Int(file.size))
                try data.write(to: dir.appendingPathComponent(file.name))
                progress(file.size)
            }
        }

        // Port 1 is always refused on loopback (requires root on macOS).
        let deadPeer = PeerCacheEndpoint(
            host: "127.0.0.1",
            controlPort: 0,
            fileServerPort: 1,
            displayName: "dead-peer"
        )

        let transport = PeerCacheTransport(
            listCachedFiles: { _, repo, revision in
                ModelManifest(repo: repo, revision: revision, files: ["weights.bin": 100])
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

        let report = try await PeerCacheCoordinator.ensureFilesPresent(
            manifest: manifest,
            snapshotDirectory: snapshotDir.dir,
            peers: [deadPeer],
            transport: transport,
            huggingFaceFallback: fallback
        )

        #expect(fallbackCalled)
        #expect(report.fromHuggingFace == ["weights.bin"])
        #expect(report.fromPeers.isEmpty)
    }

    // MARK: - Helpers

    private struct SnapshotDirs {
        let parent: URL
        let dir: URL
    }

    private func makeSnapshotDir(_ label: String) throws -> SnapshotDirs {
        let parent = FileManager.default.temporaryDirectory
            .appendingPathComponent("PeerCacheIntegrationTests-\(label)-\(UUID().uuidString)")
        let dir = parent.appendingPathComponent("snapshot")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return SnapshotDirs(parent: parent, dir: dir)
    }
}
