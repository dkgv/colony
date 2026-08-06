import Darwin
import Foundation
import Network

enum DeviceProfileBonjour {
    static let serviceType = "_colony-worker._tcp."
    static let serviceDomain = "local."

    static func txtRecord(for profile: DeviceProfile) -> Data {
        var fields: [String: Data] = [
            "id": Data(profile.id.rawValue.utf8),
            "name": Data(profile.displayName.utf8),
            "platform": Data(profile.platform.rawValue.utf8),
            "role": Data(profile.role.rawValue.utf8),
            "control": Data(String(profile.controlPort).utf8),
            "data": Data(String(profile.dataPort).utf8),
            "fileport": Data(String(profile.fileServerPort).utf8),
            "mlx": Data(profile.mlxAvailable ? "1".utf8 : "0".utf8),
            "mem": Data(String(profile.usableMemoryBytes).utf8),
            "compute": Data(String(profile.computeScore).utf8),
            "thermal": Data(String(profile.thermalScore).utf8),
            "battery": Data(String(profile.batteryScore).utf8),
            "streamproto": Data(String(profile.expertStreamingProtocolVersion ?? 0).utf8),
            "sparse": Data(profile.supportsSparseFiles == true ? "1".utf8 : "0".utf8)
        ]
        if let availableStorageBytes = profile.availableStorageBytes {
            fields["storage"] = Data(String(availableStorageBytes).utf8)
        }
        if let localReadBytesPerSecond = profile.localReadBytesPerSecond {
            fields["readbps"] = Data(String(localReadBytesPerSecond).utf8)
        }
        if let thermalState = profile.thermalState {
            fields["thermalState"] = Data(thermalState.rawValue.utf8)
        }
        if let batteryLevel = profile.batteryLevel {
            fields["batteryLevel"] = Data(String(batteryLevel).utf8)
        }
        return NetService.data(fromTXTRecord: fields)
    }

    static func profile(from service: NetService) -> DeviceProfile? {
        guard let txtRecordData = service.txtRecordData() else {
            return nil
        }

        let fields = NetService.dictionary(fromTXTRecord: txtRecordData).compactMapValues { data in
            String(data: data, encoding: .utf8)
        }

        guard let id = fields["id"],
              let displayName = fields["name"],
              let platformRaw = fields["platform"],
              let platform = DevicePlatform(rawValue: platformRaw),
              let roleRaw = fields["role"],
              let role = WorkerRole(rawValue: roleRaw),
              let controlRaw = fields["control"],
              let controlPort = UInt16(controlRaw),
              let dataRaw = fields["data"],
              let dataPort = UInt16(dataRaw),
              let memoryRaw = fields["mem"],
              let usableMemoryBytes = UInt64(memoryRaw),
              let computeRaw = fields["compute"],
              let computeScore = Double(computeRaw),
              let thermalRaw = fields["thermal"],
              let thermalScore = Double(thermalRaw),
              let batteryRaw = fields["battery"],
              let batteryScore = Double(batteryRaw) else {
            return nil
        }

        let fileServerPort = fields["fileport"].flatMap(UInt16.init) ?? 8789
        let thermalState = fields["thermalState"]
            .flatMap(DeviceThermalState.init(rawValue:))
            ?? DeviceThermalState(score: thermalScore)
        let batteryLevel = fields["batteryLevel"]
            .flatMap(Double.init)
            .map(clampNormalized)

        return DeviceProfile(
            id: DeviceID(id),
            displayName: displayName,
            platform: platform,
            role: role,
            host: preferredHost(for: service) ?? service.hostName ?? "",
            controlPort: controlPort,
            dataPort: dataPort,
            fileServerPort: fileServerPort,
            mlxAvailable: fields["mlx"] == "1",
            usableMemoryBytes: usableMemoryBytes,
            computeScore: computeScore,
            thermalScore: thermalScore,
            batteryScore: batteryScore,
            thermalState: thermalState,
            batteryLevel: batteryLevel,
            availableStorageBytes: fields["storage"].flatMap(UInt64.init),
            localReadBytesPerSecond: fields["readbps"].flatMap(UInt64.init),
            expertStreamingProtocolVersion: fields["streamproto"].flatMap(Int.init),
            supportsSparseFiles: fields["sparse"].map { $0 == "1" }
        )
    }

    nonisolated private static func clampNormalized(_ value: Double) -> Double {
        min(1, max(0, value))
    }

    nonisolated private static func preferredHost(for service: NetService) -> String? {
        let hosts = service.addresses?.compactMap(hostString(from:)) ?? []
        let chosen = preferredHost(from: hosts)
        print("[DeviceProfileBonjour] \(service.name) addresses=\(hosts) chosen=\(chosen ?? "nil")")
        return chosen
    }

    nonisolated static func preferredHost(from hosts: [String]) -> String? {
        hosts.first(where: isPrivateIPv4Address)
            ?? hosts.first(where: isNonLinkLocalIPv4Address)
            ?? hosts.first(where: isScopedLinkLocalIPv6Address)
            ?? hosts.first(where: isLinkLocalIPv4Address)
            ?? hosts.first(where: isIPv6Address)
            ?? hosts.first
    }

    nonisolated private static func hostString(from data: Data) -> String? {
        data.withUnsafeBytes { rawBuffer in
            guard let baseAddress = rawBuffer.baseAddress else { return nil }
            let sockaddrPointer = baseAddress.assumingMemoryBound(to: sockaddr.self)
            let family = sockaddrPointer.pointee.sa_family

            switch Int32(family) {
            case AF_INET:
                let address = baseAddress.assumingMemoryBound(to: sockaddr_in.self).pointee.sin_addr
                return string(from: address)
            case AF_INET6:
                let address = baseAddress.assumingMemoryBound(to: sockaddr_in6.self).pointee
                return string(from: address.sin6_addr, scopeID: address.sin6_scope_id)
            default:
                return nil
            }
        }
    }

    nonisolated private static func string(from address: in_addr) -> String? {
        var address = address
        var buffer = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
        return inet_ntop(AF_INET, &address, &buffer, socklen_t(INET_ADDRSTRLEN))
            .map { String(cString: $0) }
    }

    nonisolated private static func string(from address: in6_addr, scopeID: UInt32) -> String? {
        var address = address
        var buffer = [CChar](repeating: 0, count: Int(INET6_ADDRSTRLEN))
        guard let host = inet_ntop(AF_INET6, &address, &buffer, socklen_t(INET6_ADDRSTRLEN))
            .map({ String(cString: $0) })
        else {
            return nil
        }
        guard scopeID != 0, isLinkLocalIPv6Address(host) else {
            return host
        }
        let scope = interfaceName(for: scopeID) ?? String(scopeID)
        return "\(host)%\(scope)"
    }

    nonisolated private static func isIPv4Address(_ host: String) -> Bool {
        host.contains(".")
    }

    nonisolated private static func isIPv6Address(_ host: String) -> Bool {
        host.contains(":")
    }

    nonisolated private static func isLinkLocalIPv4Address(_ host: String) -> Bool {
        host.hasPrefix("169.254.")
    }

    nonisolated private static func isNonLinkLocalIPv4Address(_ host: String) -> Bool {
        isIPv4Address(host) && !isLinkLocalIPv4Address(host)
    }

    nonisolated private static func isLinkLocalIPv6Address(_ host: String) -> Bool {
        host.lowercased().hasPrefix("fe80:")
    }

    nonisolated private static func isScopedLinkLocalIPv6Address(_ host: String) -> Bool {
        isLinkLocalIPv6Address(host) && host.contains("%")
    }

    nonisolated private static func isPrivateIPv4Address(_ host: String) -> Bool {
        host.hasPrefix("10.")
            || host.hasPrefix("192.168.")
            || is172PrivateAddress(host)
    }

    nonisolated private static func is172PrivateAddress(_ host: String) -> Bool {
        let parts = host.split(separator: ".")
        guard parts.count == 4, parts[0] == "172", let second = Int(parts[1]) else {
            return false
        }
        return (16...31).contains(second)
    }

    nonisolated private static func interfaceName(for index: UInt32) -> String? {
        var buffer = [CChar](repeating: 0, count: Int(IF_NAMESIZE))
        return buffer.withUnsafeMutableBufferPointer { pointer in
            guard let baseAddress = pointer.baseAddress,
                  if_indextoname(index, baseAddress) != nil else {
                return nil
            }
            return String(cString: baseAddress)
        }
    }
}
