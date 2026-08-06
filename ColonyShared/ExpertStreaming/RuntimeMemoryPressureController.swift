import Foundation
import MLX
#if os(iOS)
import UIKit
#endif

final class RuntimeMemoryPressureController: @unchecked Sendable {
    #if os(macOS)
    private var source: DispatchSourceMemoryPressure?
    #elseif os(iOS)
    private var observer: NSObjectProtocol?
    #endif

    func start() {
        #if os(macOS)
        guard source == nil else { return }
        let source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.warning, .critical],
            queue: DispatchQueue(label: "colony.memory-pressure", qos: .utility)
        )
        source.setEventHandler {
            Self.releaseCaches(critical: source.data.contains(.critical))
        }
        source.resume()
        self.source = source
        #elseif os(iOS)
        guard observer == nil else { return }
        observer = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: nil
        ) { _ in
            Self.releaseCaches(critical: true)
        }
        #endif
    }

    func stop() {
        #if os(macOS)
        source?.cancel()
        source = nil
        #elseif os(iOS)
        if let observer {
            NotificationCenter.default.removeObserver(observer)
        }
        observer = nil
        #endif
    }

    private static func releaseCaches(critical: Bool) {
        let divisor = critical ? 4 : 2
        Memory.cacheLimit = max(64 * 1024 * 1024, Memory.cacheLimit / divisor)
        Memory.clearCache()
    }
}
