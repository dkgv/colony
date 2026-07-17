import Foundation

struct ShardMetadata: Equatable, Sendable {
    var startLayer: Int
    var endLayer: Int
    var deviceRank: Int
    var worldSize: Int
    var useTensorParallel: Bool
    var supportsTensor: Bool
}

extension ShardMetadata {
    init(plan: ShardPlan, executionPlan: ExecutionPlan) {
        self.startLayer = plan.layers.start
        self.endLayer = plan.layers.endExclusive
        self.deviceRank = plan.rank
        self.worldSize = executionPlan.shards.count
        self.useTensorParallel = false
        self.supportsTensor = false
    }
}
