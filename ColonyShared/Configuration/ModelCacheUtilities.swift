import Foundation
import HuggingFace

enum ModelCacheUtilities {
    nonisolated static var cacheDirectory: URL {
        HubCache.default.cacheDirectory
    }

    nonisolated static func cacheSizeBytes() -> Int64 {
        directorySize(at: cacheDirectory)
    }

    nonisolated static func formattedCacheSize(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }

    nonisolated static func directorySize(at directory: URL) -> Int64 {
        let fileManager = FileManager.default
        guard fileManager.fileExists(atPath: directory.path),
              let enumerator = fileManager.enumerator(
                at: directory,
                includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
                options: [.skipsHiddenFiles]
              )
        else {
            return 0
        }

        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            guard let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  values.isRegularFile == true,
                  let fileSize = values.fileSize
            else {
                continue
            }
            total += Int64(fileSize)
        }
        return total
    }
}
