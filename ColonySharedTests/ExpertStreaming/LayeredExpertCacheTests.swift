import Foundation
import Testing
@testable import ColonyMac

struct LayeredExpertCacheTests {
    @Test func appliesIndependentLayerBudgets() throws {
        let cache = LayeredExpertCache<String>(byteBudget: 400, ownedLayers: [0, 1])
        let revision = "revision"

        for expert in 0..<3 {
            let key = ExpertKey(modelRevision: revision, layer: 0, expert: expert)
            _ = try cache.value(for: key) {
                ("layer0-\(expert)", 100)
            }
        }
        let layerOne = ExpertKey(modelRevision: revision, layer: 1, expert: 0)
        _ = try cache.value(for: layerOne) { ("layer1", 100) }
        _ = try cache.value(for: layerOne) {
            Issue.record("Layer 1 entry should remain cached")
            return ("unexpected", 100)
        }

        let snapshot = cache.snapshot()
        #expect(snapshot.bytesUsed == 300)
        #expect(snapshot.entryCount == 3)
        #expect(snapshot.evictions == 1)
        #expect(snapshot.hits == 1)
    }

    /// The forward pass reaches the cache from whichever thread MLX is
    /// evaluating on, and the three projections of a layer ask for the same
    /// experts back to back. Concurrent callers must coalesce onto one read
    /// rather than each paying for the same slice.
    @Test func concurrentCallersLoadEachExpertOnce() async throws {
        let cache = LayeredExpertCache<String>(byteBudget: 100_000, ownedLayers: [0])
        let counter = LoadCounter()

        await withTaskGroup(of: Void.self) { group in
            for _ in 0..<8 {
                group.addTask {
                    for expert in 0..<16 {
                        let key = ExpertKey(modelRevision: "revision", layer: 0, expert: expert)
                        _ = try? cache.value(for: key) {
                            counter.increment()
                            return ("expert-\(expert)", 100)
                        }
                    }
                }
            }
        }

        #expect(counter.value == 16)
        #expect(cache.snapshot().entryCount == 16)
    }

    private final class LoadCounter: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0

        var value: Int {
            lock.lock()
            defer { lock.unlock() }
            return count
        }

        func increment() {
            lock.lock()
            count += 1
            lock.unlock()
        }
    }
}
