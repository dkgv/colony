import Foundation
#if os(iOS)
import UIKit
import os
#elseif os(macOS)
import IOKit.ps
#endif

struct LocalDeviceProfiler {
    private static let deviceIDKey = "colony.deviceID"
    private static var cachedReadBytesPerSecond: UInt64?
    private static var hasBenchmarkedStorage = false

    func makeProfile(controlPort: UInt16, dataPort: UInt16, fileServerPort: UInt16 = 8789) -> DeviceProfile {
        let processInfo = ProcessInfo.processInfo
        let usableMemory = Self.usableMemoryBytes(processInfo)
        let processorCount = max(1, processInfo.activeProcessorCount)
        let thermalState = currentThermalState(processInfo.thermalState)
        let batteryLevel = currentBatteryLevel()
        let storage = localStorageProfile()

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
            batteryLevel: batteryLevel,
            availableStorageBytes: storage.availableBytes,
            localReadBytesPerSecond: storage.readBytesPerSecond,
            expertStreamingProtocolVersion: 1,
            supportsSparseFiles: true
        )
    }

    /// How much memory this device may plan to spend on a shard.
    ///
    /// On iOS the ceiling is jetsam's, not the machine's: an app is killed at a
    /// per-process limit well below physical RAM, and `os_proc_available_memory`
    /// is the only thing that reports it — it already accounts for the
    /// increased-memory-limit entitlement and for whatever the process has
    /// spent so far. Sizing a shard off `physicalMemory` instead is how a
    /// tablet accepts a plan it cannot survive.
    static func usableMemoryBytes(_ processInfo: ProcessInfo) -> UInt64 {
        #if os(iOS)
        let available = UInt64(max(0, os_proc_available_memory()))
        // A little is already spent by the time this runs; the headroom the
        // shard may claim is what is left, less a margin for the runtime's own
        // allocations outside the weights.
        let headroom = UInt64(Double(available) * 0.8)
        // A zero reading means the platform declined to answer (it returns 0
        // for unentitled or non-app processes); fall back rather than plan a
        // zero-byte shard.
        return headroom > 0 ? headroom : UInt64(Double(processInfo.physicalMemory) * 0.5)
        #else
        return UInt64(Double(processInfo.physicalMemory) * 0.6)
        #endif
    }

    private func localStorageProfile() -> (availableBytes: UInt64?, readBytesPerSecond: UInt64?) {
        guard let cacheDirectory = FileManager.default.urls(
            for: .cachesDirectory,
            in: .userDomainMask
        ).first else {
            return (nil, nil)
        }
        let available = try? cacheDirectory.resourceValues(
            forKeys: [.volumeAvailableCapacityForImportantUsageKey]
        ).volumeAvailableCapacityForImportantUsage.map(UInt64.init)
        if Self.hasBenchmarkedStorage {
            return (available, Self.cachedReadBytesPerSecond)
        }
        Self.hasBenchmarkedStorage = true

        let benchmarkURL = cacheDirectory.appendingPathComponent(
            "colony-storage-benchmark-\(UUID().uuidString).bin"
        )
        let sample = Data(repeating: 0xA5, count: 8 * 1024 * 1024)
        do {
            try sample.write(to: benchmarkURL, options: .atomic)
            defer { try? FileManager.default.removeItem(at: benchmarkURL) }

            let handle = try FileHandle(forReadingFrom: benchmarkURL)
            defer { try? handle.close() }
            _ = fcntl(handle.fileDescriptor, F_NOCACHE, 1)
            let started = ContinuousClock.now
            var bytesRead = 0
            while let chunk = try handle.read(upToCount: 1 << 20), !chunk.isEmpty {
                bytesRead += chunk.count
            }
            let elapsed = started.duration(to: .now)
            let seconds = max(0.000_001, Double(elapsed.components.seconds)
                + Double(elapsed.components.attoseconds) / 1e18)
            let readBytesPerSecond = UInt64(Double(bytesRead) / seconds)
            Self.cachedReadBytesPerSecond = readBytesPerSecond
            return (available, readBytesPerSecond)
        } catch {
            return (available, nil)
        }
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
