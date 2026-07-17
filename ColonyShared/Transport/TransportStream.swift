import Foundation

protocol ActivationTransportStream: Sendable {
    func send(_ frame: ActivationFrame) async throws
    func receive() async throws -> ActivationFrame
    func close() async
}

protocol ActivationTransportFactory: Sendable {
    func stream(to device: DeviceProfile) async throws -> any ActivationTransportStream
}
