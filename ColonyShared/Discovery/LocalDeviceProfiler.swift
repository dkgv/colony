import Foundation
#if os(iOS)
import UIKit
#elseif os(macOS)
import IOKit.ps
#endif

struct LocalDeviceProfiler {
    private static let deviceIDKey = "colony.deviceID"

    func makeProfile(controlPort: UInt16, dataPort: UInt16, fileServerPort: UInt16 = 8789) -> DeviceProfile {
        let processInfo = ProcessInfo.processInfo
        let physicalMemory = processInfo.physicalMemory
        let usableMemory = UInt64(Double(physicalMemory) * 0.6)
        let processorCount = max(1, processInfo.activeProcessorCount)
        let thermalState = currentThermalState(processInfo.thermalState)
        let batteryLevel = currentBatteryLevel()

        return DeviceProfile(
            id: stableDeviceID(),
            displayName: localDisplayName(processInfo),
            platform: currentPlatform(),
            role: .worker,
            host: processInfo.hostName,
            controlPort: controlPort,
            dataPort: dataPort,
            fileServerPort: fileServerPort,
            mlxAvailable: true,
            usableMemoryBytes: usableMemory,
            computeScore: Double(processorCount),
            thermalScore: thermalScore(processInfo.thermalState),
            batteryScore: batteryLevel ?? 1,
            thermalState: thermalState,
            batteryLevel: batteryLevel
        )
    }

    private func stableDeviceID() -> DeviceID {
        if let stored = UserDefaults.standard.string(forKey: Self.deviceIDKey) {
            return DeviceID(stored)
        }

        let id = DeviceID(UUID().uuidString)
        UserDefaults.standard.set(id.rawValue, forKey: Self.deviceIDKey)
        return id
    }

    private func currentPlatform() -> DevicePlatform {
        #if os(macOS)
        return .macOS
        #elseif os(iOS)
        return .iOS
        #else
        return .unknown
        #endif
    }

    private func localDisplayName(_ processInfo: ProcessInfo) -> String {
        #if os(macOS)
        return Host.current().localizedName ?? processInfo.hostName
        #elseif os(iOS)
        return UIDevice.current.name
        #else
        return processInfo.hostName
        #endif
    }

    private func thermalScore(_ state: ProcessInfo.ThermalState) -> Double {
        switch state {
        case .nominal:
            1.0
        case .fair:
            0.8
        case .serious:
            0.45
        case .critical:
            0.1
        @unknown default:
            0.5
        }
    }

    private func currentThermalState(_ state: ProcessInfo.ThermalState) -> DeviceThermalState {
        switch state {
        case .nominal:
            .nominal
        case .fair:
            .fair
        case .serious:
            .serious
        case .critical:
            .critical
        @unknown default:
            .unknown
        }
    }

    private func currentBatteryLevel() -> Double? {
        #if os(iOS)
        let device = UIDevice.current
        device.isBatteryMonitoringEnabled = true
        guard device.batteryLevel >= 0 else {
            return nil
        }
        return clampedBatteryLevel(Double(device.batteryLevel))
        #elseif os(macOS)
        guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let sources = IOPSCopyPowerSourcesList(info)?.takeRetainedValue() as? [CFTypeRef] else {
            return nil
        }

        let currentCapacityKey = kIOPSCurrentCapacityKey as String
        let maxCapacityKey = kIOPSMaxCapacityKey as String

        for source in sources {
            guard let description = IOPSGetPowerSourceDescription(info, source)?
                .takeUnretainedValue() as? [String: Any],
                let currentCapacity = description[currentCapacityKey] as? Int,
                let maxCapacity = description[maxCapacityKey] as? Int,
                maxCapacity > 0 else {
                continue
            }
            return clampedBatteryLevel(Double(currentCapacity) / Double(maxCapacity))
        }

        return nil
        #else
        return nil
        #endif
    }

    private func clampedBatteryLevel(_ level: Double) -> Double {
        min(1, max(0, level))
    }
}
