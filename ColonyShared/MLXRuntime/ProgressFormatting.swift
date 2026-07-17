import Foundation

enum DownloadProgressUserInfo {
    private static let receivedBytesThisSessionKey = ProgressUserInfoKey("ColonyReceivedBytesThisSession")

    nonisolated static func setReceivedBytesThisSession(_ bytes: Int64, on progress: Progress) {
        progress.setUserInfoObject(NSNumber(value: max(0, bytes)), forKey: receivedBytesThisSessionKey)
    }

    nonisolated static func receivedBytesThisSession(from progress: Progress) -> Int64? {
        (progress.userInfo[receivedBytesThisSessionKey] as? NSNumber)?.int64Value
    }
}

enum ProgressFormatting {
    nonisolated static func percent(_ value: Double) -> String {
        value.formatted(.percent.precision(.fractionLength(value < 0.01 ? 2 : 1)))
    }

    nonisolated static func byteProgress(completed: Int64, total: Int64) -> String {
        let completedText = ByteCountFormatter.string(fromByteCount: completed, countStyle: .file)
        guard total > 0 else {
            return completedText
        }
        let totalText = ByteCountFormatter.string(fromByteCount: total, countStyle: .file)
        return "\(completedText) / \(totalText)"
    }

    nonisolated static func gigabyteProgress(completed: Int64, total: Int64) -> String? {
        guard total > 0 else { return nil }
        let completedGB = Double(max(0, completed)) / 1_000_000_000
        let totalGB = Double(total) / 1_000_000_000
        return "\(formatGB(completedGB)) / \(formatGB(totalGB)) GB"
    }

    private nonisolated static func formatGB(_ value: Double) -> String {
        if value < 10 {
            return value.formatted(.number.precision(.fractionLength(2)))
        }
        return value.formatted(.number.precision(.fractionLength(1)))
    }
}
