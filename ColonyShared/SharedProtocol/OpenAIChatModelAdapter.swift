import Foundation

struct OpenAIChatRequest: Decodable {
    let model: String
    let messages: [ChatCompletion.Message]
    let max_tokens: Int?
    let max_completion_tokens: Int?
    let stream: Bool?
    let stream_options: OpenAIStreamOptions?
    let tools: [OpenAIChatTool]?
    let tool_choice: JSONValue?
    let parallel_tool_calls: Bool?
}

struct OpenAIStreamOptions: Decodable {
    let include_usage: Bool?
}

extension OpenAIChatRequest {
    var historyText: String {
        let userMessages = messages
            .filter { $0.role == .user }
            .map { $0.promptString.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }

        if let lastUserMessage = userMessages.last {
            return lastUserMessage
        }

        let fullRequest = messages.compactMap { message -> String? in
            let content = message.promptString.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !content.isEmpty else { return nil }
            return "\(message.role.promptLabel): \(content)"
        }.joined(separator: "\n")

        return fullRequest.isEmpty ? "(empty request)" : fullRequest
    }
}

struct OpenAIChatTool: Decodable {
    let type: String
    let function: Function

    struct Function: Decodable {
        let name: String
        let description: String?
        let parameters: JSONValue?
        let strict: Bool?
    }

    var promptObject: [String: Any] {
        var fn: [String: Any] = ["name": function.name]
        if let description = function.description { fn["description"] = description }
        if let parameters = function.parameters { fn["parameters"] = parameters.jsonObject }
        if let strict = function.strict { fn["strict"] = strict }
        return ["type": type, "function": fn]
    }
}

enum ModelAdapterOutput {
    case text(String)
    case toolCalls([OpenAIToolCall])
}

protocol OpenAIChatModelAdapter {
    func prompt(for request: OpenAIChatRequest) -> String
    func output(from generatedText: String, request: OpenAIChatRequest) -> ModelAdapterOutput
}

struct GenericToolCallingAdapter: OpenAIChatModelAdapter {
    func prompt(for request: OpenAIChatRequest) -> String {
        var lines: [String] = []
        let tools = activeTools(for: request)

        if !tools.isEmpty {
            lines.append(toolInstruction(for: request, tools: tools))
        }

        for message in request.messages {
            let content = message.promptString.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !content.isEmpty else { continue }
            lines.append("\(message.role.promptLabel): \(content)")
        }

        lines.append("Assistant:")
        return lines.joined(separator: "\n")
    }

    func output(from generatedText: String, request: OpenAIChatRequest) -> ModelAdapterOutput {
        let tools = activeTools(for: request)
        guard !tools.isEmpty else {
            return .text(generatedText)
        }

        let allowedNames = Set(tools.map(\.function.name))
        switch ToolCallParser.parse(generatedText, allowedToolNames: allowedNames) {
        case .success(let toolCalls):
            return .toolCalls(toolCalls)
        case .failure:
            return .text(generatedText)
        }
    }

    private func activeTools(for request: OpenAIChatRequest) -> [OpenAIChatTool] {
        let tools = request.tools?.filter { $0.type == "function" } ?? []
        guard !tools.isEmpty else { return [] }

        if request.tool_choice?.stringValue == "none" {
            return []
        }

        if let forcedName = request.tool_choice?.forcedFunctionName {
            return tools.filter { $0.function.name == forcedName }
        }

        return tools
    }

    private func toolInstruction(for request: OpenAIChatRequest, tools: [OpenAIChatTool]) -> String {
        let toolObjects = tools.map { $0.promptObject }
        let toolJSON = JSONValue.compactJSONString(fromJSONObject: toolObjects) ?? "[]"

        var instruction = """
        System: Tool calling protocol:
        If a tool is needed, respond with exactly one tool call and no prose.
        Use this exact wrapper:
        <tool_call>{"name":"tool_name","arguments":{"key":"value"}}</tool_call>
        `arguments` must be a JSON object. Available tools:
        \(toolJSON)
        """

        switch request.tool_choice?.stringValue {
        case "required":
            instruction += "\nSystem: You must call one of the available tools."
        case "auto", nil:
            break
        default:
            if let forcedName = request.tool_choice?.forcedFunctionName {
                instruction += "\nSystem: You must call the tool named \(forcedName)."
            }
        }

        if request.parallel_tool_calls == false {
            instruction += "\nSystem: Do not call more than one tool."
        }

        return instruction
    }
}

enum JSONValue: Decodable {
    case string(String)
    case number(Double)
    case bool(Bool)
    case object([String: JSONValue])
    case array([JSONValue])
    case null

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Double.self) {
            self = .number(value)
        } else if let value = try? container.decode(String.self) {
            self = .string(value)
        } else if let value = try? container.decode([JSONValue].self) {
            self = .array(value)
        } else {
            self = .object(try container.decode([String: JSONValue].self))
        }
    }

    var jsonObject: Any {
        switch self {
        case .string(let value): return value
        case .number(let value): return value
        case .bool(let value): return value
        case .object(let value): return value.mapValues(\.jsonObject)
        case .array(let value): return value.map(\.jsonObject)
        case .null: return NSNull()
        }
    }

    var stringValue: String? {
        if case .string(let value) = self { return value }
        return nil
    }

    var forcedFunctionName: String? {
        guard case .object(let object) = self,
              case .string("function") = object["type"],
              case .object(let function) = object["function"],
              case .string(let name) = function["name"],
              !name.isEmpty
        else { return nil }
        return name
    }

    var compactJSONString: String {
        JSONValue.compactJSONString(fromJSONObject: jsonObject) ?? {
            switch self {
            case .string(let value): return value
            case .number(let value): return String(value)
            case .bool(let value): return String(value)
            case .null: return "null"
            default: return ""
            }
        }()
    }

    static func compactJSONString(fromJSONObject object: Any) -> String? {
        guard JSONSerialization.isValidJSONObject(object),
              let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]),
              let text = String(data: data, encoding: .utf8)
        else { return nil }
        return text
    }
}

struct OpenAIToolCall {
    let id: String
    let name: String
    let arguments: String

    var responseObject: [String: Any] {
        [
            "id": id,
            "type": "function",
            "function": [
                "name": name,
                "arguments": arguments
            ]
        ]
    }

    func streamingDeltaObject(index: Int) -> [String: Any] {
        [
            "index": index,
            "id": id,
            "type": "function",
            "function": [
                "name": name,
                "arguments": arguments
            ]
        ]
    }
}

enum ToolCallParseResult {
    case success([OpenAIToolCall])
    case failure(ToolCallParseError)
}

enum ToolCallParseError {
    case noToolCall
    case invalidJSON
    case emptyCall
    case unknownTool(String)
    case invalidArguments
}

enum ToolCallParser {
    static func parse(_ text: String, allowedToolNames: Set<String> = []) -> ToolCallParseResult {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return .failure(.noToolCall) }

        let candidate: String
        if let tagged = taggedValue(in: trimmed, tag: "tool_call") {
            candidate = tagged
        } else if let tagged = taggedValue(in: trimmed, tag: "tool_calls") {
            candidate = tagged
        } else if looksLikeStandaloneJSON(trimmed) {
            candidate = trimmed
        } else {
            return .failure(.noToolCall)
        }

        guard let data = candidate.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data)
        else {
            return .failure(.invalidJSON)
        }

        let calls = extractToolCallObjects(from: object)
        guard !calls.isEmpty else { return .failure(.emptyCall) }

        var parsed: [OpenAIToolCall] = []
        for call in calls {
            guard let toolCall = toolCall(from: call) else {
                return .failure(.emptyCall)
            }
            if !allowedToolNames.isEmpty, !allowedToolNames.contains(toolCall.name) {
                return .failure(.unknownTool(toolCall.name))
            }
            guard isJSONObjectString(toolCall.arguments) else {
                return .failure(.invalidArguments)
            }
            parsed.append(toolCall)
        }

        return parsed.isEmpty ? .failure(.emptyCall) : .success(parsed)
    }

    private static func taggedValue(in text: String, tag: String) -> String? {
        let open = "<\(tag)>"
        let close = "</\(tag)>"
        guard let openRange = text.range(of: open),
              let closeRange = text.range(of: close, range: openRange.upperBound..<text.endIndex)
        else { return nil }

        let prefix = text[..<openRange.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
        let suffix = text[closeRange.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
        guard prefix.isEmpty, suffix.isEmpty else { return nil }

        return String(text[openRange.upperBound..<closeRange.lowerBound])
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func looksLikeStandaloneJSON(_ text: String) -> Bool {
        (text.first == "{" && text.last == "}") || (text.first == "[" && text.last == "]")
    }

    private static func extractToolCallObjects(from object: Any) -> [[String: Any]] {
        if let array = object as? [[String: Any]] {
            return array
        }
        guard let dictionary = object as? [String: Any] else { return [] }
        if let calls = dictionary["tool_calls"] as? [[String: Any]] {
            return calls
        }
        if let call = dictionary["tool_call"] as? [String: Any] {
            return [call]
        }
        return [dictionary]
    }

    private static func toolCall(from object: [String: Any]) -> OpenAIToolCall? {
        let function = object["function"] as? [String: Any]
        let name = (function?["name"] as? String) ?? (object["name"] as? String)
        guard let name, !name.isEmpty else { return nil }

        let rawArguments = function?["arguments"] ?? object["arguments"] ?? [:]
        let arguments: String
        if let text = rawArguments as? String {
            arguments = text.trimmingCharacters(in: .whitespacesAndNewlines)
        } else if let text = JSONValue.compactJSONString(fromJSONObject: rawArguments) {
            arguments = text
        } else {
            return nil
        }

        let id = object["id"] as? String ?? "call_\(UUID().uuidString.replacingOccurrences(of: "-", with: ""))"
        return OpenAIToolCall(id: id, name: name, arguments: arguments)
    }

    private static func isJSONObjectString(_ text: String) -> Bool {
        guard let data = text.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data)
        else { return false }
        return object is [String: Any]
    }
}

extension ChatCompletion.Message {
    var contentString: String {
        switch content {
        case .text(let text):
            return text
        case .mixed(let items):
            return items.compactMap { item in
                switch item {
                case .text(let text): return text
                case .image: return nil
                }
            }.joined(separator: "\n")
        case .none:
            return ""
        }
    }

    var promptString: String {
        var parts: [String] = []
        let text = contentString.trimmingCharacters(in: .whitespacesAndNewlines)
        if !text.isEmpty {
            parts.append(text)
        }
        if let tool_call_id {
            parts.append("tool_call_id: \(tool_call_id)")
        }
        if let toolCalls = tool_calls, !toolCalls.isEmpty {
            let calls = toolCalls.map { call -> [String: Any] in
                [
                    "id": call.id ?? "",
                    "type": call.type ?? "function",
                    "function": [
                        "name": call.function?.name ?? "",
                        "arguments": call.function?.arguments ?? "{}"
                    ]
                ]
            }
            if let json = JSONValue.compactJSONString(fromJSONObject: calls) {
                parts.append("tool_calls: \(json)")
            }
        }
        return parts.joined(separator: "\n")
    }
}
