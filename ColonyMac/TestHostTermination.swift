import AppKit
import Darwin
import Foundation

enum TestHostTerminationScheduler {
    private static var armed = false

    static func armIfRunningTests() {
        guard ProcessInfo.processInfo.isRunningTests else { return }
        guard !armed else { return }
        armed = true

        let timeout = ProcessInfo.processInfo.testHostTimeout
        DispatchQueue.main.asyncAfter(deadline: .now() + timeout) {
            terminateNow(reason: "hard timeout (\(timeout)s) elapsed")
        }
    }

    static func terminateNow(reason: String) {
        FileHandle.standardError.write(Data("[ColonyMac] test host terminating: \(reason)\n".utf8))
        NSApp?.terminate(nil)
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.0) {
            exit(EXIT_SUCCESS)
        }
    }
}

extension ProcessInfo {
    var isRunningTests: Bool {
        environment["XCTestConfigurationFilePath"] != nil
    }

    var testHostTimeout: TimeInterval {
        guard
            let rawValue = environment["COLONY_TEST_HOST_TIMEOUT_SECONDS"],
            let value = TimeInterval(rawValue),
            value > 0
        else { return 30 }
        return value
    }
}
