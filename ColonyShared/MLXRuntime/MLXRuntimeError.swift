import Foundation

enum MLXRuntimeError: Error, LocalizedError {
    case unsupportedModelFamily
    case modelNotLoaded
    case shardNotLoaded

    var errorDescription: String? {
        switch self {
        case .unsupportedModelFamily: "Model family not supported for pipeline splitting (add it to ModelSplitter.swift)"
        case .modelNotLoaded: "Model has not been loaded yet"
        case .shardNotLoaded: "Model shard has not been loaded yet"
        }
    }
}
