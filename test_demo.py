from demo import Lessons, AIGenerator
import pytest


def test_retrieval():
    notes = Lessons()
    assert "[03]" in notes.execute_tool("search_course_content", query="recall")
    assert "No matching" in notes.execute_tool("search_course_content", query="moon")
    assert len(notes.execute_tool("get_course_outline").splitlines()) == 3
    with pytest.raises(ValueError):
        notes.execute_tool("unknown")


def test_key_is_not_in_url():
    assert "fake-value" not in AIGenerator("fake-value", "example").endpoint
