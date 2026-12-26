import pytest

from backend.ai_generator import AIGenerator


SEARCH_TOOL = {
    "name": "search_course_content",
    "description": "Search course content",
    "input_schema": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
}

OUTLINE_TOOL = {
    "name": "get_course_outline",
    "description": "Get course outline",
    "input_schema": {
        "type": "object",
        "properties": {"course_title": {"type": "string"}},
        "required": ["course_title"],
    },
}


def text_response(text):
    return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


def function_response(name, args):
    return {
        "candidates": [
            {"content": {"parts": [{"functionCall": {"name": name, "args": args}}]}}
        ]
    }


class ScriptedAIGenerator(AIGenerator):
    def __init__(self, responses):
        self.generation_config = {"temperature": 0}
        self.payloads = []
        self.responses = list(responses)

    def _post_generate_content(self, payload):
        self.payloads.append(payload)
        if not self.responses:
            raise AssertionError("Unexpected API call")
        return self.responses.pop(0)


class RecordingToolManager:
    def __init__(self, results=None, error=None):
        self.calls = []
        self.results = list(results or [])
        self.error = error

    def execute_tool(self, tool_name, **kwargs):
        self.calls.append((tool_name, kwargs))
        if self.error:
            raise self.error
        if self.results:
            return self.results.pop(0)
        return "tool result"


def test_generate_response_without_tool_call_returns_text_directly():
    generator = ScriptedAIGenerator([text_response("Direct answer.")])
    tool_manager = RecordingToolManager()

    result = generator.generate_response(
        "What is a neural network?",
        conversation_history="User: Earlier question\nAssistant: Earlier answer",
        tools=[SEARCH_TOOL],
        tool_manager=tool_manager,
    )

    assert result == "Direct answer."
    assert len(generator.payloads) == 1
    assert tool_manager.calls == []
    assert "Previous conversation:" in generator.payloads[0]["systemInstruction"]["parts"][0]["text"]


def test_generate_response_executes_one_tool_call_and_returns_final_text():
    generator = ScriptedAIGenerator(
        [
            function_response(
                "search_course_content",
                {
                    "query": "retrieval augmented generation",
                    "course_name": "Advanced Retrieval",
                    "lesson_number": 1,
                },
            ),
            text_response("RAG combines retrieval and generation."),
        ]
    )
    tool_manager = RecordingToolManager(results=["Retrieved course content."])

    result = generator.generate_response(
        "What is RAG?",
        tools=[SEARCH_TOOL],
        tool_manager=tool_manager,
    )

    assert result == "RAG combines retrieval and generation."
    assert len(generator.payloads) == 2
    assert "tools" in generator.payloads[0]
    assert "tools" in generator.payloads[1]
    assert tool_manager.calls == [
        (
            "search_course_content",
            {
                "query": "retrieval augmented generation",
                "course_name": "Advanced Retrieval",
                "lesson_number": 1,
            },
        )
    ]
    assert generator.payloads[1]["contents"][-2]["parts"][0]["functionCall"]["name"] == (
        "search_course_content"
    )
    assert generator.payloads[1]["contents"][-1]["parts"][0]["functionResponse"] == {
        "name": "search_course_content",
        "response": {"result": "Retrieved course content."},
    }


def test_generate_response_supports_two_sequential_tool_calls():
    generator = ScriptedAIGenerator(
        [
            function_response("get_course_outline", {"course_title": "Course X"}),
            function_response(
                "search_course_content",
                {"query": "same topic as lesson 4", "course_name": "Course Y"},
            ),
            text_response("Course Y discusses the same topic."),
        ]
    )
    tool_manager = RecordingToolManager(
        results=["Lesson 4: Prompt compression", "Course Y matching content"]
    )

    result = generator.generate_response(
        "Search for a course that discusses the same topic as lesson 4 of course X",
        tools=[SEARCH_TOOL, OUTLINE_TOOL],
        tool_manager=tool_manager,
    )

    assert result == "Course Y discusses the same topic."
    assert len(generator.payloads) == 3
    assert "tools" in generator.payloads[0]
    assert "tools" in generator.payloads[1]
    assert "tools" not in generator.payloads[2]
    assert tool_manager.calls == [
        ("get_course_outline", {"course_title": "Course X"}),
        (
            "search_course_content",
            {"query": "same topic as lesson 4", "course_name": "Course Y"},
        ),
    ]

    final_contents = generator.payloads[2]["contents"]
    function_calls = [
        part["functionCall"]["name"]
        for message in final_contents
        for part in message["parts"]
        if "functionCall" in part
    ]
    tool_results = [
        part["functionResponse"]["response"]["result"]
        for message in final_contents
        for part in message["parts"]
        if "functionResponse" in part
    ]
    assert function_calls == ["get_course_outline", "search_course_content"]
    assert tool_results == ["Lesson 4: Prompt compression", "Course Y matching content"]


def test_generate_response_stops_executing_tools_after_two_rounds():
    generator = ScriptedAIGenerator(
        [
            function_response("get_course_outline", {"course_title": "Course X"}),
            function_response("search_course_content", {"query": "lesson 4 topic"}),
            function_response("search_course_content", {"query": "third request"}),
        ]
    )
    tool_manager = RecordingToolManager(results=["outline", "content"])

    with pytest.raises(RuntimeError, match="no text response"):
        generator.generate_response(
            "Find related course content",
            tools=[SEARCH_TOOL, OUTLINE_TOOL],
            tool_manager=tool_manager,
        )

    assert len(generator.payloads) == 3
    assert "tools" not in generator.payloads[2]
    assert tool_manager.calls == [
        ("get_course_outline", {"course_title": "Course X"}),
        ("search_course_content", {"query": "lesson 4 topic"}),
    ]


def test_generate_response_wraps_tool_execution_errors():
    generator = ScriptedAIGenerator(
        [function_response("search_course_content", {"query": "RAG"})]
    )
    tool_manager = RecordingToolManager(error=ValueError("bad args"))

    with pytest.raises(
        RuntimeError,
        match="Tool execution failed for search_course_content: bad args",
    ):
        generator.generate_response(
            "What is RAG?",
            tools=[SEARCH_TOOL],
            tool_manager=tool_manager,
        )

    assert len(generator.payloads) == 1
    assert tool_manager.calls == [("search_course_content", {"query": "RAG"})]


def test_generate_response_requires_tool_manager_for_tool_calls():
    generator = ScriptedAIGenerator(
        [function_response("search_course_content", {"query": "RAG"})]
    )

    with pytest.raises(RuntimeError, match="no tool manager was provided"):
        generator.generate_response("What is RAG?", tools=[SEARCH_TOOL])

    assert len(generator.payloads) == 1
