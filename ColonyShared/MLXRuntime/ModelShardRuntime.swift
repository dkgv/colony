import Foundation

protocol ModelShardRuntime: Sendable {
    func load(plan: ShardPlan) async throws
    func prefill(_ input: TensorEnvelope, session: SessionID) async throws -> TensorEnvelope
    func decode(_ input: TensorEnvelope, session: SessionID) async throws -> TensorEnvelope
    func reset(session: SessionID) async
}

struct DummyModelShardRuntime: ModelShardRuntime {
    func load(plan: ShardPlan) async throws {}

    func prefill(_ input: TensorEnvelope, session: SessionID) async throws -> TensorEnvelope {
        input
    }

    func decode(_ input: TensorEnvelope, session: SessionID) async throws -> TensorEnvelope {
        input
    }

    func reset(session: SessionID) async {}
}
