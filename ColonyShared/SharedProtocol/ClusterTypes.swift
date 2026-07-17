import Foundation

struct DeviceID: RawRepresentable, Codable, Hashable, Sendable, CustomStringConvertible {
    let rawValue: String

    init(rawValue: String) {
        self.rawValue = rawValue
    }

    init(_ rawValue: String) {
        self.rawValue = rawValue
    }

    var description: String {
        rawValue
    }
}

struct SessionID: RawRepresentable, Codable, Hashable, Sendable, CustomStringConvertible {
    let rawValue: String

    init(rawValue: String) {
        self.rawValue = rawValue
    }

    init(_ rawValue: String = UUID().uuidString) {
        self.rawValue = rawValue
    }

    var description: String {
        rawValue
    }
}

enum DevicePlatform: String, Codable, Sendable {
    case macOS
    case iOS
    case unknown
}

enum WorkerRole: String, Codable, Sendable {
    case coordinator
    case worker
}

enum DeviceThermalState: String, Codable, Hashable, Sendable {
    case nominal
    case fair
    case serious
    case critical
    case unknown

    init(score: Double) {
        switch score {
        case 0.95...:
            self = .nominal
        case 0.65..<0.95:
            self = .fair
        case 0.2..<0.65:
            self = .serious
        case ..<0.2:
            self = .critical
        default:
            self = .unknown
        }
    }

    var displayName: String {
        switch self {
        case .nominal:
            "Nominal"
        case .fair:
            "Fair"
        case .serious:
            "Serious"
        case .critical:
            "Critical"
        case .unknown:
            "Unknown"
        }
    }
}

struct DeviceProfile: Codable, Hashable, Sendable {
    var id: DeviceID
    var displayName: String
    var platform: DevicePlatform
    var role: WorkerRole
    var host: String
    var controlPort: UInt16
    var dataPort: UInt16
    var fileServerPort: UInt16
    var mlxAvailable: Bool
    var usableMemoryBytes: UInt64
    var computeScore: Double
    var thermalScore: Double
    var batteryScore: Double
    var thermalState: DeviceThermalState? = nil
    var batteryLevel: Double? = nil

    var isEligibleForInference: Bool {
        mlxAvailable && usableMemoryBytes > 0 && computeScore > 0 && thermalScore > 0
    }

    var peerCacheEndpoint: PeerCacheEndpoint {
        PeerCacheEndpoint(
            host: host,
            controlPort: controlPort,
            fileServerPort: fileServerPort,
            displayName: displayName
        )
    }
}

enum BatterySystemImage {
    static func name(for level: Double?) -> String {
        guard let level else {
            return "battery.0"
        }

        switch min(max(level, 0), 1) {
        case ..<0.125:
            return "battery.0"
        case ..<0.375:
            return "battery.25"
        case ..<0.625:
            return "battery.50"
        case ..<0.875:
            return "battery.75"
        default:
            return "battery.100"
        }
    }
}

struct NetworkLinkProfile: Codable, Hashable, Sendable {
    var source: DeviceID
    var target: DeviceID
    var latencyMilliseconds: Double
    var bandwidthMegabytesPerSecond: Double
    var isPreferred: Bool
}

struct ModelProfile: Codable, Hashable, Sendable {
    var id: String
    var layerCount: Int
    var estimatedWeightBytes: UInt64
    var hiddenSize: Int
}

enum ExecutionMode: String, Codable, Sendable {
    case singleDevice
    case pipeline
}

struct LayerRange: Codable, Hashable, Sendable {
    var start: Int
    var endExclusive: Int

    var count: Int {
        max(0, endExclusive - start)
    }
}

struct ShardPlan: Codable, Hashable, Sendable {
    var rank: Int
    var deviceID: DeviceID
    var layers: LayerRange
}

struct ExecutionPlan: Codable, Hashable, Sendable {
    var modelID: String
    var mode: ExecutionMode
    var shards: [ShardPlan]
    var prefillShardRanks: [Int]
    var decodeShardRanks: [Int]
}
