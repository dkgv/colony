import Combine
import Foundation

@MainActor
final class BonjourWorkerDirectory: NSObject, ObservableObject {
    @Published private(set) var localProfile: DeviceProfile
    @Published private(set) var discoveredWorkers: [DeviceProfile] = []
    @Published private(set) var isRunning = false
    @Published private(set) var lastError: String?
    @Published private(set) var discoveredServiceNames: [String] = []
    @Published private(set) var unresolvedServiceNames: [String] = []
    @Published private(set) var lastResolvedServiceName: String?
    @Published private(set) var lastTXTRecordFailure: String?

    private let controlPort: UInt16
    private let dataPort: UInt16
    private let fileServerPort: UInt16
    private var publishedService: NetService?
    private var browser: NetServiceBrowser?
    private var resolvingServices: [NetService] = []
    private var resolvedServices: [String: NetService] = [:]
    private var servicePresenceCounts: [String: Int] = [:]
    private var profileRefreshTimer: Timer?

    init(
        controlPort: UInt16 = 8787,
        dataPort: UInt16 = 8788,
        fileServerPort: UInt16 = 8789
    ) {
        self.controlPort = controlPort
        self.dataPort = dataPort
        self.fileServerPort = fileServerPort == 0 ? 8789 : fileServerPort
        self.localProfile = LocalDeviceProfiler().makeProfile(
            controlPort: controlPort,
            dataPort: dataPort,
            fileServerPort: fileServerPort == 0 ? 8789 : fileServerPort
        )
        super.init()
    }

    func start() {
        guard !isRunning else { return }
        lastError = nil
        refreshLocalProfile()
        publish()
        browse()
        startProfileRefreshTimer()
        isRunning = true
    }

    func stop() {
        profileRefreshTimer?.invalidate()
        profileRefreshTimer = nil
        publishedService?.stop()
        publishedService = nil
        browser?.stop()
        browser = nil
        resolvingServices.forEach { $0.stop() }
        resolvingServices.removeAll()
        resolvedServices.removeAll()
        servicePresenceCounts.removeAll()
        discoveredServiceNames.removeAll()
        unresolvedServiceNames.removeAll()
        lastResolvedServiceName = nil
        lastTXTRecordFailure = nil
        discoveredWorkers.removeAll()
        isRunning = false
    }

    private func publish() {
        let serviceName = "colony-\(localProfile.displayName)-\(localProfile.id.rawValue.prefix(8))"
        let service = NetService(
            domain: DeviceProfileBonjour.serviceDomain,
            type: DeviceProfileBonjour.serviceType,
            name: serviceName,
            port: Int32(controlPort)
        )
        service.includesPeerToPeer = true
        service.delegate = self
        service.setTXTRecord(DeviceProfileBonjour.txtRecord(for: localProfile))
        publishedService = service
        service.publish(options: [])
    }

    private func browse() {
        let browser = NetServiceBrowser()
        browser.includesPeerToPeer = true
        browser.delegate = self
        self.browser = browser
        browser.searchForServices(
            ofType: DeviceProfileBonjour.serviceType,
            inDomain: DeviceProfileBonjour.serviceDomain
        )
    }

    private func upsert(_ profile: DeviceProfile) {
        guard profile.id != localProfile.id else { return }

        if let index = discoveredWorkers.firstIndex(where: { $0.id == profile.id }) {
            discoveredWorkers[index] = profile
        } else {
            discoveredWorkers.append(profile)
        }

        discoveredWorkers.sort { lhs, rhs in
            lhs.displayName.localizedCaseInsensitiveCompare(rhs.displayName) == .orderedAscending
        }
    }

    private func attemptProfileDecode(from service: NetService) {
        lastResolvedServiceName = service.name
        guard let profile = DeviceProfileBonjour.profile(from: service) else {
            lastTXTRecordFailure = "Resolved \(service.name), but profile TXT record is not available yet"
            return
        }

        lastTXTRecordFailure = nil
        upsert(profile)
    }

    private func refreshLocalProfile() {
        localProfile = LocalDeviceProfiler().makeProfile(
            controlPort: controlPort,
            dataPort: dataPort,
            fileServerPort: fileServerPort
        )
        publishedService?.setTXTRecord(DeviceProfileBonjour.txtRecord(for: localProfile))
    }

    private func startProfileRefreshTimer() {
        profileRefreshTimer?.invalidate()
        profileRefreshTimer = Timer.scheduledTimer(
            timeInterval: 30,
            target: self,
            selector: #selector(refreshLocalProfileTimerFired(_:)),
            userInfo: nil,
            repeats: true
        )
    }

    @objc private func refreshLocalProfileTimerFired(_ timer: Timer) {
        refreshLocalProfile()
    }
}

extension BonjourWorkerDirectory: NetServiceDelegate {
    nonisolated func netServiceDidPublish(_ sender: NetService) {}

    nonisolated func netService(_ sender: NetService, didNotPublish errorDict: [String: NSNumber]) {
        Task { @MainActor in
            lastError = "Bonjour publish failed: \(errorDict)"
        }
    }

    nonisolated func netServiceDidResolveAddress(_ sender: NetService) {
        // Capture only Sendable values outside the Task
        let name = sender.name
        nonisolated(unsafe) let resolvedSender = sender
        Task { @MainActor in
            // Remove any pending resolve for this service
            resolvingServices.removeAll { $0.name == name }
            // Keep a strong reference to the resolved service; prefer the latest instance if we still have it
            resolvedServices[name] = resolvedSender
            // Start monitoring on the resolved service instance we store
            resolvedServices[name]?.startMonitoring()
            // Attempt to decode the profile using the stored service
            if let service = resolvedServices[name] {
                attemptProfileDecode(from: service)
            } else {
                // Fallback: if not present for some reason, try with the provided name only
                lastTXTRecordFailure = "Resolved \(name), but could not store service for monitoring"
            }
        }
    }

    nonisolated func netService(_ sender: NetService, didNotResolve errorDict: [String: NSNumber]) {
        let name = sender.name
        Task { @MainActor in
            resolvingServices.removeAll { $0.name == name }
            unresolvedServiceNames.append(name)
            lastError = "Bonjour resolve failed: \(errorDict)"
        }
    }

    nonisolated func netService(_ sender: NetService, didUpdateTXTRecord data: Data) {
        let name = sender.name
        nonisolated(unsafe) let updatedSender = sender
        Task { @MainActor in
            if let service = resolvedServices[name] {
                attemptProfileDecode(from: service)
            } else {
                // Store the instance on the main actor and attempt decode
                resolvedServices[name] = updatedSender
                attemptProfileDecode(from: updatedSender)
            }
        }
    }
}

extension BonjourWorkerDirectory: NetServiceBrowserDelegate {
    nonisolated func netServiceBrowser(_ browser: NetServiceBrowser, didFind service: NetService, moreComing: Bool) {
        let name = service.name
        Task { @MainActor in
            servicePresenceCounts[name, default: 0] += 1
            if !discoveredServiceNames.contains(name) {
                discoveredServiceNames.append(name)
                discoveredServiceNames.sort()
            }
            // Recreate a NetService on the main actor to avoid capturing a non-Sendable instance across concurrency boundaries
            let resolved = NetService(
                domain: DeviceProfileBonjour.serviceDomain,
                type: DeviceProfileBonjour.serviceType,
                name: name,
                port: 0
            )
            resolved.includesPeerToPeer = true
            resolved.delegate = self
            resolvingServices.append(resolved)
            resolved.resolve(withTimeout: 5)
        }
    }

    nonisolated func netServiceBrowser(_ browser: NetServiceBrowser, didRemove service: NetService, moreComing: Bool) {
        let name = service.name
        Task { @MainActor in
            let remaining = max(0, servicePresenceCounts[name, default: 1] - 1)
            if remaining > 0 {
                servicePresenceCounts[name] = remaining
                return
            }
            servicePresenceCounts.removeValue(forKey: name)
            discoveredServiceNames.removeAll { $0 == name }
            unresolvedServiceNames.removeAll { $0 == name }
            resolvedServices[name]?.stopMonitoring()
            let removed = resolvedServices.removeValue(forKey: name)
            if let removedService = removed, let profile = DeviceProfileBonjour.profile(from: removedService) {
                discoveredWorkers.removeAll { $0.id == profile.id }
            }
            resolvingServices.removeAll { $0.name == name }
        }
    }

    nonisolated func netServiceBrowser(_ browser: NetServiceBrowser, didNotSearch errorDict: [String: NSNumber]) {
        Task { @MainActor in
            lastError = "Bonjour search failed: \(errorDict)"
        }
    }
}
