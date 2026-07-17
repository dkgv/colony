import AppKit
import Testing
import XCTest
@testable import ColonyMac

private final class TestHostTerminationObserver: NSObject, XCTestObservation {
    static let shared = TestHostTerminationObserver()

    static let registered: Void = {
        XCTestObservationCenter.shared.addTestObserver(TestHostTerminationObserver.shared)
    }()

    func testBundleDidFinish(_ testBundle: Bundle) {
        DispatchQueue.main.async {
            TestHostTerminationScheduler.terminateNow(reason: "test bundle finished")
        }
    }
}

final class TestHostTerminationBootstrap: XCTestCase {
    override class var defaultTestSuite: XCTestSuite {
        _ = TestHostTerminationObserver.registered
        return super.defaultTestSuite
    }
}

struct TestHostTerminationObserverTests {
    @Test func installsHostTerminationObserver() {
        _ = TestHostTerminationObserver.registered
    }
}
