import Foundation
import MLX
import MLXLMCommon

/// Serves Qwen3.6 expert slices to the model's MoE gathers by reading them out
/// of the staged sparse checkpoint.
///
/// A shard's stacked expert tensors are the bulk of its weight bytes — roughly
/// 453 MB per layer at 4-bit, against 57 MB for everything else in that layer.
/// Holding them resident is what puts a twenty-layer shard past a tablet's
/// memory limit. This provider keeps none of them resident: each forward pass
/// asks for the experts its router actually picked, and only those are
/// assembled into the gather's operand.
///
/// Reads are cached per `(layer, expert)` under a byte budget, which is what
/// makes decode viable: successive tokens re-route to overlapping experts, so
/// most requests are served without touching the disk again.
final class SparseExpertWeightProvider: ExpertWeightProviding, @unchecked Sendable {
    /// One expert's bytes across every component of its layer.
    ///
    /// The three projections of a layer are gathered with the same roster, so
    /// the first one to ask pays for the read and the other two hit the cache.
    private struct ExpertSlices: Sendable {
        var components: [ExpertComponent: Data]
        var byteCount: UInt64
    }

    private struct StackedTensorKey: Hashable {
        var layer: Int
        var component: ExpertComponent
    }

    private let revision: String
    private let ownedLayers: [Int]
    private let records: [StackedTensorKey: TensorRecord]
    private let descriptors: [String: Int32]
    private let cache: LayeredExpertCache<ExpertSlices>

    /// - Parameters:
    ///   - directory: The snapshot directory holding the staged safetensor
    ///     files.
    ///   - catalogs: Headers for those files, giving each tensor's offset.
    ///   - identity: The checkpoint this shard staged; keys the cache so a
    ///     revision change cannot serve stale bytes.
    ///   - ownedLayers: The layers this shard runs. Only their experts are
    ///     ever requested, and the cache budget is divided across them.
    ///   - cacheBudgetBytes: Total bytes of expert slices to retain.
    init(
        directory: URL,
        catalogs: [SafeTensorCatalog],
        identity: CheckpointIdentity,
        ownedLayers: [Int],
        cacheBudgetBytes: UInt64
    ) throws {
        self.revision = identity.revision
        self.ownedLayers = ownedLayers
        self.cache = LayeredExpertCache(
            byteBudget: cacheBudgetBytes,
            ownedLayers: ownedLayers
        )

        // Indexed by the layout adapter's own classification rather than by
        // rebuilt tensor names, so the provider and the planner agree on what
        // counts as a streamed expert by construction.
        let owned = Set(ownedLayers)
        let classifier = Qwen36ExpertLayoutAdapter()
        var records: [StackedTensorKey: TensorRecord] = [:]
        for catalog in catalogs {
            for (name, record) in catalog.tensors {
                guard case .stackedExperts(let layer, let component) =
                    classifier.classify(tensorName: name), owned.contains(layer)
                else {
                    continue
                }
                records[StackedTensorKey(layer: layer, component: component)] = record
            }
        }
        self.records = records

        // One descriptor per file, held open for the shard's lifetime: a
        // forward pass issues hundreds of reads and cannot afford an open()
        // apiece.
        var descriptors: [String: Int32] = [:]
        for file in Set(records.values.map(\.sourceFile)) {
            let url = try PeerFilePathValidator.resolveSafePath(name: file, in: directory)
            let fd = open(url.path, O_RDONLY)
            guard fd >= 0 else {
                descriptors.values.forEach { close($0) }
                throw SparseExpertWeightProviderError.cannotOpen(file, errno: errno)
            }
            descriptors[file] = fd
        }
        self.descriptors = descriptors
    }

    deinit {
        descriptors.values.forEach { close($0) }
    }

    // MARK: - ExpertWeightProviding

    /// Confirms every stacked tensor this shard can be asked for is present and
    /// its bytes are readable at both ends of the expert axis.
    ///
    /// Coverage of the sparse file is established when the stage is prepared;
    /// what this catches is a checkpoint whose tensor names or layout do not
    /// match what the shard expects, and a file truncated after staging —
    /// either of which would otherwise surface as silent garbage mid-generation.
    func preflight() throws {
        for layer in ownedLayers {
            for component in ExpertComponent.allCases {
                let record = try record(layer: layer, component: component)
                let experts = Int(record.shape.first ?? 0)
                guard experts > 0 else {
                    throw SparseExpertWeightProviderError.emptyExpertAxis(record.name)
                }
                for expert in [0, experts - 1] {
                    _ = try readSlice(record: record, expert: expert)
                }
            }
        }
    }

    func stackedExperts(path: String, experts: [Int]) -> StackedExpertWeights {
        do {
            return try makeStackedExperts(path: path, experts: experts)
        } catch {
            // The forward pass cannot propagate this. preflight() has already
            // shown every range readable, so reaching here means the staged
            // file changed underneath a live shard; continuing would multiply
            // by whatever bytes came back.
            fatalError("expert streaming failed for \(path): \(error)")
        }
    }

    // MARK: - Assembly

    private func makeStackedExperts(
        path: String, experts: [Int]
    ) throws -> StackedExpertWeights {
        guard let layer = Qwen36ExpertLayoutAdapter.layerNumber(in: path),
            let projection = Projection(path: path)
        else {
            throw SparseExpertWeightProviderError.unrecognizedPath(path)
        }

        let slices = try experts.map { expert in
            try cache.value(for: ExpertKey(modelRevision: revision, layer: layer, expert: expert)) {
                let loaded = try loadExpert(layer: layer, expert: expert)
                return (loaded, loaded.byteCount)
            }
        }

        return StackedExpertWeights(
            weight: try stack(slices, component: projection.weight, layer: layer),
            scales: try stack(slices, component: projection.scales, layer: layer),
            biases: try stack(slices, component: projection.biases, layer: layer)
        )
    }

    /// Concatenates one component across the roster into a single array shaped
    /// like the original stacked tensor, but only `slices.count` experts deep.
    private func stack(
        _ slices: [ExpertSlices], component: ExpertComponent, layer: Int
    ) throws -> MLXArray {
        let record = try record(layer: layer, component: component)
        var bytes = Data()
        bytes.reserveCapacity(
            slices.count * Int(record.byteCount / max(1, record.shape.first ?? 1)))
        for slice in slices {
            guard let part = slice.components[component] else {
                throw SparseExpertWeightProviderError.missingComponent(component, layer: layer)
            }
            bytes.append(part)
        }

        let shape = [slices.count] + record.shape.dropFirst().map(Int.init)
        return MLXArray(bytes, shape, dtype: try record.dtype.mlxDType)
    }

    /// Reads every component of one expert. All three projections need this
    /// expert if any of them does, so they are fetched together and cached as a
    /// unit.
    private func loadExpert(layer: Int, expert: Int) throws -> ExpertSlices {
        var components: [ExpertComponent: Data] = [:]
        var byteCount: UInt64 = 0
        for component in ExpertComponent.allCases {
            let data = try readSlice(
                record: try record(layer: layer, component: component),
                expert: expert
            )
            components[component] = data
            byteCount += UInt64(data.count)
        }
        return ExpertSlices(components: components, byteCount: byteCount)
    }

    private func readSlice(record: TensorRecord, expert: Int) throws -> Data {
        let range = try record.sliceAlongFirstDimension(index: expert)
        guard let fd = descriptors[range.sourceFile] else {
            throw SparseExpertWeightProviderError.cannotOpen(range.sourceFile, errno: 0)
        }
        guard range.length <= UInt64(Int.max) else {
            throw SparseExpertWeightProviderError.sliceTooLarge(record.name)
        }

        let count = Int(range.length)
        var data = Data(count: count)
        let read = data.withUnsafeMutableBytes { buffer -> Int in
            guard let base = buffer.baseAddress else { return -1 }
            return pread(fd, base, count, off_t(range.offset))
        }
        guard read == count else {
            throw SparseExpertWeightProviderError.shortRead(
                record.name, expected: count, actual: read
            )
        }
        return data
    }

    private func record(layer: Int, component: ExpertComponent) throws -> TensorRecord {
        guard let record = records[StackedTensorKey(layer: layer, component: component)] else {
            throw SparseExpertWeightProviderError.missingTensor(
                "layer \(layer) \(component.rawValue)")
        }
        return record
    }

    /// The three components one `SwitchLinear` reads, keyed off its module path.
    private struct Projection {
        let weight: ExpertComponent
        let scales: ExpertComponent
        let biases: ExpertComponent

        init?(path: String) {
            if path.hasSuffix(".gate_proj") {
                self.init(weight: .gateWeight, scales: .gateScales, biases: .gateBiases)
            } else if path.hasSuffix(".up_proj") {
                self.init(weight: .upWeight, scales: .upScales, biases: .upBiases)
            } else if path.hasSuffix(".down_proj") {
                self.init(weight: .downWeight, scales: .downScales, biases: .downBiases)
            } else {
                return nil
            }
        }

        private init(weight: ExpertComponent, scales: ExpertComponent, biases: ExpertComponent) {
            self.weight = weight
            self.scales = scales
            self.biases = biases
        }
    }
}

extension SafeTensorDType {
    var mlxDType: DType {
        get throws {
            switch self {
            case .bool: .bool
            case .uint8: .uint8
            case .int8: .int8
            case .uint16: .uint16
            case .int16: .int16
            case .float16: .float16
            case .bfloat16: .bfloat16
            case .uint32: .uint32
            case .int32: .int32
            case .float32: .float32
            case .uint64: .uint64
            case .int64: .int64
            case .float64: throw SparseExpertWeightProviderError.unsupportedDType(rawValue)
            }
        }
    }
}

nonisolated enum SparseExpertWeightProviderError: Error, LocalizedError, Equatable {
    case cannotOpen(String, errno: Int32)
    case missingTensor(String)
    case missingComponent(ExpertComponent, layer: Int)
    case unrecognizedPath(String)
    case emptyExpertAxis(String)
    case sliceTooLarge(String)
    case shortRead(String, expected: Int, actual: Int)
    case unsupportedDType(String)

    var errorDescription: String? {
        switch self {
        case .cannotOpen(let file, let code):
            "Cannot open staged checkpoint file \(file) (errno \(code))."
        case .missingTensor(let name):
            "The staged checkpoint has no tensor named \(name)."
        case .missingComponent(let component, let layer):
            "Expert slice for layer \(layer) is missing component \(component.rawValue)."
        case .unrecognizedPath(let path):
            "\(path) is not a Qwen3.6 expert projection."
        case .emptyExpertAxis(let name):
            "Tensor \(name) declares no experts."
        case .sliceTooLarge(let name):
            "An expert slice of \(name) exceeds the platform read limit."
        case .shortRead(let name, let expected, let actual):
            "Reading an expert slice of \(name) returned \(actual) of \(expected) bytes."
        case .unsupportedDType(let raw):
            "Expert tensors of type \(raw) are not supported."
        }
    }
}
