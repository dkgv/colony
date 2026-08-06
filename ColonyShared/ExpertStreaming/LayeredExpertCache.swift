import Foundation

nonisolated struct ExpertCacheSnapshot: Equatable, Sendable {
    var byteBudget: UInt64
    var bytesUsed: UInt64
    var entryCount: Int
    var hits: UInt64
    var misses: UInt64
    var evictions: UInt64
}

nonisolated enum ExpertCacheError: Error, LocalizedError, Equatable {
    case valueExceedsLayerBudget(required: UInt64, available: UInt64)

    var errorDescription: String? {
        switch self {
        case .valueExceedsLayerBudget(let required, let available):
            "Expert requires \(required) bytes but its layer cache budget is \(available)."
        }
    }
}

/// Per-layer LRU over expert slices, sized so a shard's hot experts stay
/// resident while the rest are re-read from the staged checkpoint.
///
/// Lock-guarded rather than an actor: the only caller is the model's forward
/// pass, which is synchronous. An actor would force the gather to suspend
/// mid-layer, and there is nothing useful to run in the gap.
final class LayeredExpertCache<Value: Sendable>: @unchecked Sendable {
    private let lock = NSLock()

    private struct Entry: Sendable {
        var value: Value
        var byteCount: UInt64
    }

    private struct LayerState: Sendable {
        var entries: [ExpertKey: Entry] = [:]
        var probationary: [ExpertKey] = []
        var protected: [ExpertKey] = []
        var bytesUsed: UInt64 = 0
        var protectedBytes: UInt64 = 0
    }

    private var byteBudget: UInt64
    private let ownedLayers: [Int]
    private let protectedFraction: Double
    private var layers: [Int: LayerState] = [:]
    private var hits: UInt64 = 0
    private var misses: UInt64 = 0
    private var evictions: UInt64 = 0

    init(
        byteBudget: UInt64,
        ownedLayers: some Sequence<Int>,
        protectedFraction: Double = 0.75
    ) {
        self.byteBudget = byteBudget
        self.ownedLayers = Array(Set(ownedLayers)).sorted()
        self.protectedFraction = min(1, max(0, protectedFraction))
    }

    /// The cached value for `key`, calling `load` only on a miss.
    ///
    /// `load` runs under the cache lock, so concurrent callers asking for the
    /// same expert coalesce onto one read rather than racing to fetch it twice.
    func value(
        for key: ExpertKey,
        load: () throws -> (value: Value, byteCount: UInt64)
    ) throws -> Value {
        lock.lock()
        defer { lock.unlock() }

        if let value = promoteAndRead(key) {
            hits += 1
            return value
        }
        misses += 1

        let loaded = try load()
        try insert(loaded.value, byteCount: loaded.byteCount, for: key)
        return loaded.value
    }

    func resize(byteBudget: UInt64) {
        lock.lock()
        defer { lock.unlock() }
        self.byteBudget = byteBudget
        for layer in ownedLayers {
            evictToBudget(layer: layer)
        }
    }

    func removeAll() {
        lock.lock()
        defer { lock.unlock() }
        layers.removeAll(keepingCapacity: true)
    }

    func snapshot() -> ExpertCacheSnapshot {
        lock.lock()
        defer { lock.unlock() }
        return ExpertCacheSnapshot(
            byteBudget: byteBudget,
            bytesUsed: layers.values.reduce(0) { $0 + $1.bytesUsed },
            entryCount: layers.values.reduce(0) { $0 + $1.entries.count },
            hits: hits,
            misses: misses,
            evictions: evictions
        )
    }

    private var perLayerBudget: UInt64 {
        guard !ownedLayers.isEmpty else { return 0 }
        return byteBudget / UInt64(ownedLayers.count)
    }

    private func promoteAndRead(_ key: ExpertKey) -> Value? {
        guard var state = layers[key.layer], let entry = state.entries[key] else {
            return nil
        }

        if let index = state.protected.firstIndex(of: key) {
            state.protected.remove(at: index)
            state.protected.append(key)
        } else if let index = state.probationary.firstIndex(of: key) {
            state.probationary.remove(at: index)
            state.protected.append(key)
            state.protectedBytes += entry.byteCount
            demoteProtectedEntries(in: &state)
        }
        layers[key.layer] = state
        return entry.value
    }

    private func insert(_ value: Value, byteCount: UInt64, for key: ExpertKey) throws {
        let budget = perLayerBudget
        guard byteCount <= budget else {
            throw ExpertCacheError.valueExceedsLayerBudget(
                required: byteCount,
                available: budget
            )
        }

        var state = layers[key.layer] ?? LayerState()
        if let existing = state.entries[key] {
            state.bytesUsed -= existing.byteCount
            state.probationary.removeAll { $0 == key }
            if state.protected.contains(key) {
                state.protectedBytes -= existing.byteCount
                state.protected.removeAll { $0 == key }
            }
        }
        state.entries[key] = Entry(value: value, byteCount: byteCount)
        state.probationary.append(key)
        state.bytesUsed += byteCount
        layers[key.layer] = state
        evictToBudget(layer: key.layer)
    }

    private func demoteProtectedEntries(in state: inout LayerState) {
        let protectedBudget = UInt64(Double(perLayerBudget) * protectedFraction)
        while state.protectedBytes > protectedBudget, let key = state.protected.first {
            state.protected.removeFirst()
            if let entry = state.entries[key] {
                state.protectedBytes -= entry.byteCount
            }
            state.probationary.append(key)
        }
    }

    private func evictToBudget(layer: Int) {
        guard var state = layers[layer] else { return }
        demoteProtectedEntries(in: &state)
        while state.bytesUsed > perLayerBudget {
            let victim: ExpertKey?
            let victimWasProtected: Bool
            if let first = state.probationary.first {
                state.probationary.removeFirst()
                victim = first
                victimWasProtected = false
            } else if let first = state.protected.first {
                state.protected.removeFirst()
                victim = first
                victimWasProtected = true
            } else {
                victim = nil
                victimWasProtected = false
            }
            guard let victim, let entry = state.entries.removeValue(forKey: victim) else {
                break
            }
            state.bytesUsed -= entry.byteCount
            if victimWasProtected {
                state.protectedBytes -= entry.byteCount
            }
            evictions += 1
        }
        layers[layer] = state
    }
}
