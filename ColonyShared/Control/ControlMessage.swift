import Foundation

// Newline-delimited JSON messages over a persistent TCP connection.
// Coordinator sends commands to the worker; worker sends back status replies.

nonisolated enum ControlCommand: Codable {
    case loadShard(LoadShardPayload)
    case ping
    case listCachedFiles(ListCachedFilesPayload)

    struct LoadShardPayload: Codable {
        var modelID: String
        var layerStart: Int
        var layerEnd: Int
        var rank: Int
        var worldSize: Int
        var revision: String?
        var peers: [PeerCacheEndpoint]?
        var manifest: ModelManifest? = nil
        var allowHuggingFaceFallback: Bool? = nil
        var expertStreaming: Bool? = nil
        var executionPlan: ExecutionPlan? = nil
    }

    struct ListCachedFilesPayload: Codable, Equatable {
        var repo: String
        var revision: String
    }

    private enum TypeKey: String, Codable {
        case loadShard, ping, listCachedFiles
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let type_ = try c.decode(TypeKey.self, forKey: .type)
        switch type_ {
        case .loadShard:
            self = .loadShard(try c.decode(LoadShardPayload.self, forKey: .payload))
        case .ping:
            self = .ping
        case .listCachedFiles:
            self = .listCachedFiles(try c.decode(ListCachedFilesPayload.self, forKey: .payload))
        }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .loadShard(let p):
            try c.encode(TypeKey.loadShard, forKey: .type)
            try c.encode(p, forKey: .payload)
        case .ping:
            try c.encode(TypeKey.ping, forKey: .type)
        case .listCachedFiles(let p):
            try c.encode(TypeKey.listCachedFiles, forKey: .type)
            try c.encode(p, forKey: .payload)
        }
    }

    private enum CodingKeys: String, CodingKey {
        case type, payload
    }
}

nonisolated enum ControlReply: Decodable {
    case pong
    case shardLoaded(layerCount: Int, cached: Bool)
    case progress(ModelLoadProgress)
    case error(String)
    case cachedFiles(ModelManifest)

    private enum TypeKey: String, Decodable {
        case pong, shardLoaded, progress, error, cachedFiles
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let type_ = try c.decode(TypeKey.self, forKey: .type)
        switch type_ {
        case .pong:        self = .pong
        case .shardLoaded:
            self = .shardLoaded(
                layerCount: try c.decode(Int.self, forKey: .layerCount),
                cached: (try? c.decode(Bool.self, forKey: .cached)) ?? false
            )
        case .progress:
            if let payload = try? c.decode(ModelLoadProgress.self, forKey: .payload) {
                self = .progress(payload)
            } else {
                self = .progress(ModelLoadProgress(
                    fraction: try c.decode(Double.self, forKey: .value),
                    completedBytes: 0,
                    totalBytes: 0
                ))
            }
        case .error:       self = .error(try c.decode(String.self, forKey: .message))
        case .cachedFiles:
            self = .cachedFiles(try c.decode(ModelManifest.self, forKey: .payload))
        }
    }

    private enum CodingKeys: String, CodingKey {
        case type, layerCount, cached, value, payload, message
    }
}

// MARK: - Codable round-trip helpers

extension ControlCommand {
    func toLine() throws -> Data {
        var d = try JSONEncoder().encode(self)
        d.append(contentsOf: [UInt8(ascii: "\n")])
        return d
    }
}

extension ControlReply {
    static func from(line: Data) throws -> ControlReply {
        try JSONDecoder().decode(ControlReply.self, from: line)
    }
}

// Sent by the worker side (uses Encodable directly)
struct ControlReplyEncoder {
    static func pong() -> Data { encode(PongReply()) }
    static func shardLoaded(_ n: Int, cached: Bool) -> Data {
        encode(ShardLoadedReply(layerCount: n, cached: cached))
    }
    static func progress(_ progress: ModelLoadProgress) -> Data {
        encode(ProgressReply(payload: progress))
    }
    static func error(_ msg: String) -> Data {
        encode(ErrorReply(message: msg))
    }
    static func cachedFiles(_ manifest: ModelManifest) -> Data {
        encode(CachedFilesReply(payload: manifest))
    }

    private static func encode(_ reply: some Encodable) -> Data {
        var d = (try? JSONEncoder().encode(reply)) ?? Data()
        d.append(contentsOf: [UInt8(ascii: "\n")])
        return d
    }

    private struct PongReply: Encodable {
        let type = "pong"
    }

    private struct ShardLoadedReply: Encodable {
        let type = "shardLoaded"
        let layerCount: Int
        let cached: Bool
    }

    private struct ProgressReply: Encodable {
        let type = "progress"
        let payload: ModelLoadProgress
    }

    private struct ErrorReply: Encodable {
        let type = "error"
        let message: String
    }

    private struct CachedFilesReply: Encodable {
        let type = "cachedFiles"
        let payload: ModelManifest
    }
}
