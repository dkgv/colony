import Foundation
import Testing
@testable import ColonyMac

struct DeviceProfileBonjourTests {
    @Test func roundTripsTXTRecord() throws {
        let profile = DeviceProfile(
            id: DeviceID("device-1"),
            displayName: "Mac Studio",
            platform: .macOS,
            role: .worker,
            host: "mac.local",
            controlPort: 8787,
            dataPort: 8788,
            fileServerPort: 8789,
            mlxAvailable: true,
            usableMemoryBytes: 42,
            computeScore: 12,
            thermalScore: 1,
            batteryScore: 0.9,
            thermalState: .fair,
            batteryLevel: 0.42,
            availableStorageBytes: 123_456,
            localReadBytesPerSecond: 789_000,
            expertStreamingProtocolVersion: 1,
            supportsSparseFiles: true
        )
        let service = NetService(
            domain: DeviceProfileBonjour.serviceDomain,
            type: DeviceProfileBonjour.serviceType,
            name: "test",
            port: Int32(profile.controlPort)
        )
        service.setTXTRecord(DeviceProfileBonjour.txtRecord(for: profile))

        let decoded = try #require(DeviceProfileBonjour.profile(from: service))

        #expect(decoded.id == profile.id)
        #expect(decoded.displayName == profile.displayName)
        #expect(decoded.platform == profile.platform)
        #expect(decoded.controlPort == profile.controlPort)
        #expect(decoded.dataPort == profile.dataPort)
        #expect(decoded.fileServerPort == profile.fileServerPort)
        #expect(decoded.usableMemoryBytes == profile.usableMemoryBytes)
        #expect(decoded.thermalState == profile.thermalState)
        #expect(decoded.batteryLevel == profile.batteryLevel)
        #expect(decoded.availableStorageBytes == profile.availableStorageBytes)
        #expect(decoded.localReadBytesPerSecond == profile.localReadBytesPerSecond)
        #expect(decoded.expertStreamingProtocolVersion == 1)
        #expect(decoded.supportsSparseFiles == true)
    }

    @Test func decodesLegacyTXTRecordWithoutOptionalHealthReadings() throws {
        let fields: [String: Data] = [
            "id": Data("device-1".utf8),
            "name": Data("Mac Studio".utf8),
            "platform": Data(DevicePlatform.macOS.rawValue.utf8),
            "role": Data(WorkerRole.worker.rawValue.utf8),
            "control": Data("8787".utf8),
            "data": Data("8788".utf8),
            "fileport": Data("8789".utf8),
            "mlx": Data("1".utf8),
            "mem": Data("42".utf8),
            "compute": Data("12".utf8),
            "thermal": Data("0.8".utf8),
            "battery": Data("1".utf8)
        ]
        let service = NetService(
            domain: DeviceProfileBonjour.serviceDomain,
            type: DeviceProfileBonjour.serviceType,
            name: "test",
            port: 8787
        )
        service.setTXTRecord(NetService.data(fromTXTRecord: fields))

        let decoded = try #require(DeviceProfileBonjour.profile(from: service))

        #expect(decoded.thermalState == .fair)
        #expect(decoded.batteryLevel == nil)
    }

    @Test func prefersLanIPv4OverLinkLocalIPv4() {
        let host = DeviceProfileBonjour.preferredHost(from: [
            "169.254.92.4",
            "192.168.0.51",
            "fe80::1%awdl0"
        ])

        #expect(host == "192.168.0.51")
    }

    @Test func prefersScopedIPv6LinkLocalOverRawIPv4LinkLocal() {
        let host = DeviceProfileBonjour.preferredHost(from: [
            "169.254.92.4",
            "fe80::1%awdl0",
            "fe80::2"
        ])

        #expect(host == "fe80::1%awdl0")
    }
}
