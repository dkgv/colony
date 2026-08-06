import Foundation
import Testing
@testable import ColonyMac

struct ControlMessageTests {

    @Test func listCachedFilesCommandRoundTrips() throws {
        let command: ControlCommand = .listCachedFiles(
            .init(repo: "owner/model", revision: "main")
        )
        let line = try command.toLine()
        let decoded = try JSONDecoder().decode(ControlCommand.self, from: line)
        guard case .listCachedFiles(let payload) = decoded else {
            Issue.record("expected listCachedFiles, got \(decoded)")
            return
        }
        #expect(payload.repo == "owner/model")
        #expect(payload.revision == "main")
    }

    @Test func cachedFilesReplyRoundTrips() throws {
        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "abc123",
            files: ["config.json": 256, "model.safetensors": 50_000_000]
        )
        let encoded = ControlReplyEncoder.cachedFiles(manifest)
        // Strip trailing newline that ControlReplyEncoder appends for the wire.
        let line = encoded.last == UInt8(ascii: "\n") ? encoded.dropLast() : Data(encoded)
        let reply = try ControlReply.from(line: Data(line))
        guard case .cachedFiles(let decoded) = reply else {
            Issue.record("expected cachedFiles, got \(reply)")
            return
        }
        #expect(decoded == manifest)
    }

    @Test func existingPingAndLoadShardStillRoundTrip() throws {
        let ping: ControlCommand = .ping
        let pingLine = try ping.toLine()
        let pingDecoded = try JSONDecoder().decode(ControlCommand.self, from: pingLine)
        if case .ping = pingDecoded {} else {
            Issue.record("expected ping, got \(pingDecoded)")
        }

        let load: ControlCommand = .loadShard(.init(
            modelID: "owner/model",
            layerStart: 0,
            layerEnd: 16,
            rank: 0,
            worldSize: 2
        ))
        let loadLine = try load.toLine()
        let loadDecoded = try JSONDecoder().decode(ControlCommand.self, from: loadLine)
        guard case .loadShard(let payload) = loadDecoded else {
            Issue.record("expected loadShard, got \(loadDecoded)")
            return
        }
        #expect(payload.modelID == "owner/model")
        #expect(payload.layerStart == 0)
        #expect(payload.layerEnd == 16)
        #expect(payload.rank == 0)
        #expect(payload.worldSize == 2)
    }

    @Test func loadShardPeerCacheFieldsRoundTrip() throws {
        let manifest = ModelManifest(
            repo: "owner/model",
            revision: "main",
            files: ["config.json": 128, "weights.safetensors": 1_024]
        )
        let peer = PeerCacheEndpoint(
            host: "127.0.0.1",
            controlPort: 8787,
            fileServerPort: 8789,
            displayName: "main"
        )
        let command: ControlCommand = .loadShard(.init(
            modelID: "owner/model",
            layerStart: 4,
            layerEnd: 8,
            rank: 1,
            worldSize: 2,
            revision: "main",
            peers: [peer],
            manifest: manifest,
            allowHuggingFaceFallback: false
        ))

        let line = try command.toLine()
        let decoded = try JSONDecoder().decode(ControlCommand.self, from: line)
        guard case .loadShard(let payload) = decoded else {
            Issue.record("expected loadShard, got \(decoded)")
            return
        }
        #expect(payload.peers == [peer])
        #expect(payload.manifest == manifest)
        #expect(payload.allowHuggingFaceFallback == false)
    }

    @Test func loadShardExpertStreamingPlanRoundTrips() throws {
        let adapter = Qwen36ExpertLayoutAdapter()
        let plan = ExecutionPlan(
            modelID: Qwen36ExpertLayoutAdapter.repository,
            mode: .pipeline,
            shards: [
                ShardPlan(
                    rank: 0,
                    deviceID: DeviceID("mac"),
                    layers: LayerRange(start: 0, endExclusive: 20),
                    stagedWeightBytes: 10_000,
                    residentMemoryBytes: 2_000,
                    expertCacheBudgetBytes: 3_000
                ),
                ShardPlan(
                    rank: 1,
                    deviceID: DeviceID("ipad"),
                    layers: LayerRange(start: 20, endExclusive: 40),
                    stagedWeightBytes: 11_000,
                    residentMemoryBytes: 2_100,
                    expertCacheBudgetBytes: 2_500
                ),
            ],
            prefillShardRanks: [0, 1],
            decodeShardRanks: [0, 1],
            checkpointRevision: Qwen36ExpertLayoutAdapter.revision,
            streamingProtocolVersion: adapter.executionProfile.planning.protocolVersion
        )
        let command: ControlCommand = .loadShard(.init(
            modelID: Qwen36ExpertLayoutAdapter.repository,
            layerStart: 20,
            layerEnd: 40,
            rank: 1,
            worldSize: 2,
            revision: Qwen36ExpertLayoutAdapter.revision,
            expertStreaming: true,
            executionPlan: plan
        ))

        let line = try command.toLine()
        let decoded = try JSONDecoder().decode(ControlCommand.self, from: line)
        guard case .loadShard(let payload) = decoded else {
            Issue.record("expected loadShard, got \(decoded)")
            return
        }

        #expect(payload.expertStreaming == true)
        #expect(payload.executionPlan == plan)
    }
}
