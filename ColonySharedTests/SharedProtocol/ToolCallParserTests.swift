import Testing
@testable import ColonyMac

struct ToolCallParserTests {
    @Test func parsesTaggedToolCallObject() throws {
        let result = ToolCallParser.parse(#"""
        <tool_call>{"name":"read_file","arguments":{"path":"README.md"}}</tool_call>
        """#, allowedToolNames: ["read_file"])

        guard case .success(let calls) = result else {
            Issue.record("Expected successful tool call parse")
            return
        }

        #expect(calls.count == 1)
        #expect(calls[0].name == "read_file")
        #expect(calls[0].arguments == #"{"path":"README.md"}"#)
    }

    @Test func parsesOpenAIStyleToolCallsObject() throws {
        let result = ToolCallParser.parse(#"""
        {
          "tool_calls": [
            {
              "id": "call_fixed",
              "type": "function",
              "function": {
                "name": "bash",
                "arguments": "{\"cmd\":\"pwd\"}"
              }
            }
          ]
        }
        """#, allowedToolNames: ["bash"])

        guard case .success(let calls) = result else {
            Issue.record("Expected successful tool call parse")
            return
        }

        #expect(calls.count == 1)
        #expect(calls[0].id == "call_fixed")
        #expect(calls[0].name == "bash")
        #expect(calls[0].arguments == #"{"cmd":"pwd"}"#)
    }

    @Test func ignoresPlainText() {
        guard case .failure(.noToolCall) = ToolCallParser.parse("Here is a normal response.") else {
            Issue.record("Expected noToolCall failure")
            return
        }
    }

    @Test func rejectsUnknownTools() {
        let result = ToolCallParser.parse(#"""
        <tool_call>{"name":"delete_everything","arguments":{}}</tool_call>
        """#, allowedToolNames: ["read_file"])

        guard case .failure(.unknownTool(let name)) = result else {
            Issue.record("Expected unknownTool failure")
            return
        }
        #expect(name == "delete_everything")
    }

    @Test func rejectsNonObjectArguments() {
        let result = ToolCallParser.parse(#"""
        <tool_call>{"name":"bash","arguments":"not json"}</tool_call>
        """#, allowedToolNames: ["bash"])

        guard case .failure(.invalidArguments) = result else {
            Issue.record("Expected invalidArguments failure")
            return
        }
    }

    @Test func rejectsToolCallEmbeddedInProse() {
        let result = ToolCallParser.parse(#"""
        I will call a tool.
        <tool_call>{"name":"bash","arguments":{"cmd":"pwd"}}</tool_call>
        """#, allowedToolNames: ["bash"])

        guard case .failure(.noToolCall) = result else {
            Issue.record("Expected noToolCall failure")
            return
        }
    }
}
