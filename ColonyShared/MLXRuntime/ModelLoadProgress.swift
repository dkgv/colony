import Foundation

struct ModelLoadProgress: Codable, Sendable, Equatable {
    var fraction: Double
    var completedBytes: Int64
    var totalBytes: Int64

    nonisolated init(fraction: Double, completedBytes: Int64, totalBytes: Int64) {
        self.fraction = min(1, max(0, fraction))
        self.completedBytes = max(0, completedBytes)
        self.totalBytes = max(0, totalBytes)
    }

    nonisolated init(_ progress: Progress) {
        self.init(
            fraction: progress.fractionCompleted,
            completedBytes: progress.completedUnitCount,
            totalBytes: progress.totalUnitCount
        )
    }

    static let zero = ModelLoadProgress(fraction: 0, completedBytes: 0, totalBytes: 0)
    static let complete = ModelLoadProgress(fraction: 1, completedBytes: 1, totalBytes: 1)
}
