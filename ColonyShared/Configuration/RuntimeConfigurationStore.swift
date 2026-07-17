import Combine
import Foundation

@MainActor
final class RuntimeConfigurationStore: ObservableObject {
    @Published var configuration: RuntimeConfiguration {
        didSet {
            save()
        }
    }

    private let userDefaults: UserDefaults
    private let key: String

    init(
        userDefaults: UserDefaults = .standard,
        key: String = "colony.runtimeConfiguration"
    ) {
        self.userDefaults = userDefaults
        self.key = key
        self.configuration = Self.load(userDefaults: userDefaults, key: key)
    }

    func reset() {
        configuration = .default
    }

    private func save() {
        guard let data = try? JSONEncoder().encode(configuration) else {
            return
        }
        userDefaults.set(data, forKey: key)
    }

    private static func load(userDefaults: UserDefaults, key: String) -> RuntimeConfiguration {
        guard let data = userDefaults.data(forKey: key),
              let configuration = try? JSONDecoder().decode(RuntimeConfiguration.self, from: data) else {
            return .default
        }
        return configuration
    }
}
