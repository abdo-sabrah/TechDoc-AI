
from types import SimpleNamespace

import pytest

from techdoc_ai.retrieval.query_rewriter import QueryRewriter


class FakeLLM:
    def __init__(self, content=""):
        self.content = content

    def invoke(self, prompt):
        return SimpleNamespace(content=self.content)


def test_rewrites_query():
    rewriter = QueryRewriter(
        llm=FakeLLM(
            "Pump maintenance instructions\n"
            "Pump servicing procedures"
        )
    )

    result = rewriter.rewrite("How do I maintain the pump?")

    assert len(result["rewritten_queries"]) == 2
    assert result["queries"][0] == "How do I maintain the pump?"
    assert result["rewrite_success"] is True


def test_preserves_original_query():
    rewriter = QueryRewriter(llm=FakeLLM(""))

    result = rewriter.rewrite("Pump maintenance")

    assert result["queries"] == ["Pump maintenance"]
    assert result["rewrite_success"] is False


def test_removes_duplicate_queries():
    rewriter = QueryRewriter(
        llm=FakeLLM(
            "Pump maintenance\n"
            "Pump maintenance"
        )
    )

    result = rewriter.rewrite("How to maintain a pump?")

    assert len(result["rewritten_queries"]) == 1


def test_removes_numbering():
    rewriter = QueryRewriter(
        llm=FakeLLM(
            "1. Pump maintenance\n"
            "2. Pump servicing"
        )
    )

    result = rewriter.rewrite("How to maintain a pump?")

    assert result["rewritten_queries"] == [
        "Pump maintenance",
        "Pump servicing",
    ]


def test_invalid_query():
    rewriter = QueryRewriter(llm=FakeLLM())

    with pytest.raises(ValueError):
        rewriter.rewrite("")


def test_invalid_max_rewrites():
    with pytest.raises(ValueError):
        QueryRewriter(llm=FakeLLM(), max_rewrites=0)


def test_fallback_when_llm_fails():
    class BrokenLLM:
        def invoke(self, prompt):
            raise RuntimeError("LLM unavailable")

    rewriter = QueryRewriter(llm=BrokenLLM())

    result = rewriter.rewrite("Pump maintenance")

    assert result["queries"] == ["Pump maintenance"]
    assert result["rewrite_success"] is False
    