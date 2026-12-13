import Foundation
import Testing

@testable import WatershedNextCore

@Test func orderedJSONKeepsOrderAndPythonFormat() throws {
    let j = try #require(OrderedJSON.parse(#"{"b": 1.0, "a": ["x\n", true, null], "é": "ü\u0001"}"#))
    #expect(j.pythonDumps == #"{"b": 1.0, "a": ["x\n", true, null], "é": "ü\u0001"}"#)
    #expect(j.compact == #"{"b":1.0,"a":["x\n",true,null],"é":"ü\u0001"}"#)
    #expect(OrderedJSON.parse("\"\\ud83d\\ude00\"") == .string("😀"))
    #expect(OrderedJSON.parse("{") == nil)
}

@Test func toolCallExtraction() {
    var x = ToolCallExtractor()
    var out: [ToolCallExtractor.Piece] = []
    // Fed in awkward pieces, as streamed tokens arrive.
    for s in ["Let me check.", "<tool", "_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n",
        "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>", "trailing text"]
    {
        out += x.feed(s)
    }
    out += x.finish()
    #expect(out == [.content("Let me check."), .call(name: "get_weather", arguments: #"{"city":"Paris","days":3}"#)])
}

@Test func emptyToolCallParameters() {
    func call(_ params: String) -> ToolCallExtractor.Piece {
        ToolCallExtractor.parse("\n<function=edit>\n" + params + "</function>\n")
    }
    let foo = "<parameter=oldString>\nfoo\n</parameter>\n"
    let edit = #"{"newString":"","oldString":"foo"}"#
    // Empty, one newline, before another parameter: the reference pattern swallows oldString.
    #expect(call("<parameter=newString>\n</parameter>\n" + foo) == .call(name: "edit", arguments: edit))
    // Empty, one newline, as the last parameter: the reference pattern drops it.
    #expect(call(foo + "<parameter=newString>\n</parameter>\n")
        == .call(name: "edit", arguments: #"{"oldString":"foo","newString":""}"#))
    // The official encoder's blank-line form, and no newline at all.
    #expect(call("<parameter=newString>\n\n</parameter>\n" + foo) == .call(name: "edit", arguments: edit))
    #expect(call("<parameter=newString></parameter>\n" + foo) == .call(name: "edit", arguments: edit))
    // Unchanged: a value that starts with a blank line keeps it, and a value can span lines.
    #expect(call("<parameter=s>\n\nx\ny\n</parameter>\n") == .call(name: "edit", arguments: #"{"s":"\nx\ny"}"#))
}

@Test func unclosedToolCallBecomesText() {
    var x = ToolCallExtractor()
    var out = x.feed("<tool_call>\n<function=f>\n")
    out += x.finish()
    #expect(out == [.content("<tool_call>\n<function=f>\n")])
}

@Test func thinkingControls() throws {
    func effort(_ body: String) throws -> String {
        try ChatPrompt.resolveEffort(JSONDecoder().decode(ChatCompletionRequest.self, from: Data(body.utf8)))
    }
    let m = #""messages":[{"role":"user","content":"hi"}]"#
    #expect(try effort("{\(m)}") == "high")
    #expect(try effort(#"{\#(m),"chat_template_kwargs":{"enable_thinking":false}}"#) == "off")
    #expect(try effort(#"{\#(m),"reasoning_effort":"medium"}"#) == "high")
    #expect(try effort(#"{\#(m),"reasoning_effort":"minimal"}"#) == "off")
    #expect(try effort(#"{\#(m),"chat_template_kwargs":{"reasoning_effort":"xhigh"}}"#) == "xhigh")
    #expect(throws: EngineError.self) {
        try effort(#"{\#(m),"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"low"}"#)
    }
}

@Test func argumentsRenderAsTheOfficialEncoder() {
    let raw = OrderedJSON.parse(#""{\"q\": \"rain\", \"n\": 2, \"opts\": {\"z\": 1, \"a\": [1, 2]}}""#)
    #expect(ChatPrompt.arguments(raw, nil) == [["q", "rain"], ["n", "2"], ["opts", #"{"z": 1, "a": [1, 2]}"#]])
    #expect(ChatPrompt.arguments(.string("not json"), nil) == [["", "not json"]])
}

@Test func utf8Boundary() {
    let e = Array("é".utf8)  // 2 bytes
    #expect(TokenSink.completeUTF8Prefix([0x41] + [e[0]]) == 1)
    #expect(TokenSink.completeUTF8Prefix([0x41] + e) == 3)
}
