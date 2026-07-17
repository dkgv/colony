import Foundation

enum DeviceRole: String, Codable, CaseIterable, Identifiable, Sendable {
    case coordinator
    case worker

    var id: Self { self }

    var displayName: String {
        switch self {
        case .coordinator: return "Coordinator"
        case .worker: return "Worker"
        }
    }

    var summary: String {
        switch self {
        case .coordinator:
            return "Run chats on this device. Use peer workers when available."
        case .worker:
            return "Lend this device's compute to coordinators on your network."
        }
    }

    var systemImage: String {
        switch self {
        case .coordinator: return "brain.head.profile"
        case .worker: return "antenna.radiowaves.left.and.right"
        }
    }
}

struct RuntimeConfiguration: Codable, Equatable, Sendable {
    var selectedModelID: String
    var selectedWorkerIDs: [DeviceID]
    var hasCompletedSetup: Bool
    var role: DeviceRole
    var hasPickedRole: Bool
    /// Maximum tokens to generate per response. `nil` means unlimited (stop only on EOS).
    var maxTokens: Int?

    static let `default` = RuntimeConfiguration(
        selectedModelID: "mlx-community/Llama-3.2-1B-Instruct-4bit",
        selectedWorkerIDs: [],
        hasCompletedSetup: false,
        role: .coordinator,
        hasPickedRole: false,
        maxTokens: nil
    )

    init(
        selectedModelID: String,
        selectedWorkerIDs: [DeviceID] = [],
        hasCompletedSetup: Bool,
        role: DeviceRole,
        hasPickedRole: Bool,
        maxTokens: Int? = nil
    ) {
        self.selectedModelID = selectedModelID
        self.selectedWorkerIDs = selectedWorkerIDs
        self.hasCompletedSetup = hasCompletedSetup
        self.role = role
        self.hasPickedRole = hasPickedRole
        self.maxTokens = maxTokens
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        selectedModelID = try c.decodeIfPresent(String.self, forKey: .selectedModelID)
            ?? RuntimeConfiguration.default.selectedModelID
        selectedWorkerIDs = try c.decodeIfPresent([DeviceID].self, forKey: .selectedWorkerIDs) ?? []
        hasCompletedSetup = try c.decodeIfPresent(Bool.self, forKey: .hasCompletedSetup) ?? false
        role = try c.decodeIfPresent(DeviceRole.self, forKey: .role) ?? .coordinator
        hasPickedRole = try c.decodeIfPresent(Bool.self, forKey: .hasPickedRole) ?? false
        maxTokens = try c.decodeIfPresent(Int.self, forKey: .maxTokens)
    }

    func selectedWorkerProfiles(from discoveredWorkers: [DeviceProfile], onlyEligible: Bool = false) -> [DeviceProfile] {
        guard !selectedWorkerIDs.isEmpty else { return [] }
        let selected = Set(selectedWorkerIDs)
        return discoveredWorkers.filter { profile in
            selected.contains(profile.id) && (!onlyEligible || profile.isEligibleForInference)
        }
    }
}
