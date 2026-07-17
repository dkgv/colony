import Foundation

enum ChatCompletion {
    struct Message: Decodable {
        let role: Role
        let content: Content?
        let name: String?
        let tool_call_id: String?
        let tool_calls: [ToolCall]?

        struct ToolCall: Decodable {
            let id: String?
            let type: String?
            let function: Function?

            struct Function: Decodable {
                let name: String
                let arguments: String
            }
        }

        enum Role: Equatable, Decodable {
            case system
            case developer
            case user
            case assistant
            case tool
            case function
            case unknown(String)

            init(from decoder: Decoder) throws {
                let value = try decoder.singleValueContainer().decode(String.self)
                switch value {
                case "system": self = .system
                case "developer": self = .developer
                case "user": self = .user
                case "assistant": self = .assistant
                case "tool": self = .tool
                case "function": self = .function
                default: self = .unknown(value)
                }
            }

            var promptLabel: String {
                switch self {
                case .system: return "System"
                case .developer: return "Developer"
                case .user: return "User"
                case .assistant: return "Assistant"
                case .tool: return "Tool"
                case .function: return "Function"
                case .unknown(let value): return value.capitalized
                }
            }
        }

        enum ContentItem: Decodable {
            case text(String)
            case image(String)

            private struct RawPart: Decodable {
                let type: String
                let text: String?
                let image_url: ImageURL?
                struct ImageURL: Decodable { let url: String }
            }

            init(from decoder: Decoder) throws {
                let raw = try RawPart(from: decoder)
                switch raw.type {
                case "image_url":
                    self = .image(raw.image_url?.url ?? "")
                case "input_text", "output_text", "text":
                    self = .text(raw.text ?? "")
                default:
                    self = .text(raw.text ?? "")
                }
            }
        }

        enum Content: Decodable {
            case text(String)
            case mixed([ContentItem])

            init(from decoder: Decoder) throws {
                let container = try decoder.singleValueContainer()
                if let text = try? container.decode(String.self) {
                    self = .text(text)
                } else if let parts = try? container.decode([ContentItem].self) {
                    self = .mixed(parts)
                } else {
                    self = .text("")
                }
            }
        }
    }
}
