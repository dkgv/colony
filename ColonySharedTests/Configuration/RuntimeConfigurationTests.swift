import Foundation
import Testing
@testable import ColonyMac

struct RuntimeConfigurationTests {
    @Test func defaultConfigurationRoundTripsThroughJSON() throws {
        let original = RuntimeConfiguration.default
        let data = try JSONEncoder().encode(original)
        let decoded = try JSONDecoder().decode(RuntimeConfiguration.self, from: data)

        #expect(decoded == original)
    }

    @Test func decodesLegacyConfigurationWithoutSelectedWorkers() throws {
        let data = try #require("""
        {
          "selectedModelID": "local/test-model",
          "hasCompletedSetup": true,
          "role": "coordinator",
          "hasPickedRole": true,
          "maxTokens": 128
        }
        """.data(using: .utf8))

        let decoded = try JSONDecoder().decode(RuntimeConfiguration.self, from: data)

        #expect(decoded.selectedModelID == "local/test-model")
        #expect(decoded.selectedWorkerIDs == [])
        #expect(decoded.maxTokens == 128)
    }

    @Test func selectedWorkerProfilesHonorsSelectionAndEligibility() {
        let selectedEligible = device("selected-eligible", mlxAvailable: true)
        let unselectedEligible = device("unselected-eligible", mlxAvailable: true)
        let selectedIneligible = device("selected-ineligible", mlxAvailable: false)
        let configuration = RuntimeConfiguration(
            selectedModelID: "local/test-model",
            selectedWorkerIDs: [selectedEligible.id, selectedIneligible.id],
            hasCompletedSetup: true,
            role: .coordinator,
            hasPickedRole: true
        )
        let discovered = [selectedEligible, unselectedEligible, selectedIneligible]

        #expect(configuration.selectedWorkerProfiles(from: discovered).map(\.id) == [
            selectedEligible.id,
            selectedIneligible.id
        ])
        #expect(configuration.selectedWorkerProfiles(from: discovered, onlyEligible: true).map(\.id) == [
            selectedEligible.id
        ])
    }

    @MainActor
    @Test func storePersistsConfiguration() throws {
        let suiteName = "RuntimeConfigurationTests-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suiteName))
        defer {
            defaults.removePersistentDomain(forName: suiteName)
        }

        let store = RuntimeConfigurationStore(userDefaults: defaults)
        store.configuration.selectedModelID = "local/test-model"

        let reloaded = RuntimeConfigurationStore(userDefaults: defaults)
        #expect(reloaded.configuration.selectedModelID == "local/test-model")
    }

    private func device(_ id: String, mlxAvailable: Bool) -> DeviceProfile {
        DeviceProfile(
            id: DeviceID(id),
            displayName: id,
            platform: .macOS,
            role: .worker,
            host: "\(id).local",
            controlPort: 8787,
            dataPort: 8788,
            fileServerPort: 8789,
            mlxAvailable: mlxAvailable,
            usableMemoryBytes: 1024,
            computeScore: 1,
            thermalScore: 1,
            batteryScore: 1
        )
    }
}
