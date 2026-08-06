import Foundation

// Wire protocol for the peer file-transfer port. One request per connection.
//
//   client -> server: <PeerFileRequest as JSON><LF>
//   server -> client: <PeerFileResponse as JSON><LF>
//                     <`length` raw bytes if status == .ok>
//   server closes connection.
//
// Kept JSON-line for consistency with the control plane and so we can read the
// header without committing to a binary framing format. The body that follows
// is opaque bytes so the server can splice large files without per-frame
// overhead.

nonisolated struct PeerFileRequest: Codable, Equatable, Sendable {
    var repo: String
    var revision: String
    var name: String
    // Starting byte offset within the source file.
    var offset: Int64
    // Number of bytes to send. `-1` means "rest of the file from `offset`".
    var length: Int64
    // When true, sparse files are served only if this exact range is verified.
    var requiresVerifiedSparseRange: Bool?

    init(
        repo: String,
        revision: String,
        name: String,
        offset: Int64 = 0,
        length: Int64 = -1,
        requiresVerifiedSparseRange: Bool? = nil
    ) {
        self.repo = repo
        self.revision = revision
        self.name = name
        self.offset = offset
        self.length = length
        self.requiresVerifiedSparseRange = requiresVerifiedSparseRange
    }
}

nonisolated struct PeerFileResponse: Codable, Equatable, Sendable {
    enum Status: String, Codable, Sendable {
        case ok
        case notFound
        case badRequest
        case error
    }

    var status: Status
    // Size of the body in bytes that follows this header on success; 0 otherwise.
    var length: Int64
    // Total file size on disk (independent of `offset`/`length`) — lets the
    // client cross-check against its manifest before reading any bytes.
    var totalSize: Int64
    // SHA-256 of the response body. Optional for compatibility with older peers.
    var sha256: String?
    var message: String?

    static func ok(length: Int64, totalSize: Int64, sha256: String? = nil) -> PeerFileResponse {
        PeerFileResponse(
            status: .ok,
            length: length,
            totalSize: totalSize,
            sha256: sha256,
            message: nil
        )
    }

    static func notFound(_ message: String) -> PeerFileResponse {
        PeerFileResponse(status: .notFound, length: 0, totalSize: 0, sha256: nil, message: message)
    }

    static func badRequest(_ message: String) -> PeerFileResponse {
        PeerFileResponse(status: .badRequest, length: 0, totalSize: 0, sha256: nil, message: message)
    }

    static func error(_ message: String) -> PeerFileResponse {
        PeerFileResponse(status: .error, length: 0, totalSize: 0, sha256: nil, message: message)
    }
}

nonisolated enum PeerFileError: Error, LocalizedError {
    case invalidPort(UInt16)
    case invalidRequest(String)
    case unsafePath(String)
    case fileNotFound(String)
    case rangeOutOfBounds(offset: Int64, length: Int64, fileSize: Int64)
    case remote(PeerFileResponse.Status, String?)
    case truncated(expected: Int64, received: Int64)
    case checksumMismatch(expected: String, actual: String)
    case ioError(String)
    case connectionFailed
    case unverifiedSparseRange(String)

    var errorDescription: String? {
        switch self {
        case .invalidPort(let port):
            "Invalid peer file port \(port)"
        case .invalidRequest(let message):
            "Invalid peer file request: \(message)"
        case .unsafePath(let name):
            "Refused unsafe file path: \(name)"
        case .fileNotFound(let name):
            "Peer does not have file \(name)"
        case .rangeOutOfBounds(let offset, let length, let fileSize):
            "Requested range [\(offset), \(offset + length)) exceeds file size \(fileSize)"
        case .remote(let status, let message):
            "Peer responded \(status.rawValue): \(message ?? "no detail")"
        case .truncated(let expected, let received):
            "Peer file transfer truncated: expected \(expected) bytes, got \(received)"
        case .checksumMismatch(let expected, let actual):
            "Peer file checksum mismatch: expected \(expected), got \(actual)"
        case .ioError(let message):
            message
        case .connectionFailed:
            "Peer file connection failed"
        case .unverifiedSparseRange(let name):
            "Peer has not verified the requested sparse range for \(name)"
        }
    }
}

nonisolated enum PeerFilePathValidator {
    // Resolves a relative file `name` under a snapshot directory while
    // rejecting anything that would escape the directory (absolute paths,
    // `..` components, symlinks pointing outside).
    static func resolveSafePath(name: String, in snapshotDirectory: URL) throws -> URL {
        guard !name.isEmpty else {
            throw PeerFileError.unsafePath(name)
        }
        if name.hasPrefix("/") {
            throw PeerFileError.unsafePath(name)
        }
        let components = name.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        for component in components {
            if component.isEmpty || component == ".." || component == "." {
                throw PeerFileError.unsafePath(name)
            }
        }

        let candidate = snapshotDirectory.appendingPathComponent(name).standardizedFileURL
        let base = snapshotDirectory.standardizedFileURL.path
        guard candidate.path == base || candidate.path.hasPrefix(base + "/") else {
            throw PeerFileError.unsafePath(name)
        }
        return candidate
    }
}
