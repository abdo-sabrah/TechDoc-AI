
from types import SimpleNamespace

from techdoc_ai.retrieval.query_rewriter import QueryRewriter


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.last_prompt = None

    def invoke(self, prompt):
        self.last_prompt = prompt
        return SimpleNamespace(content=self.response)


def test_rewrite_follow_up_using_history():
    llm = FakeLLM(
        "What is the stator part number of the 60 HP motor?"
    )
    rewriter = QueryRewriter(llm=llm)

    history = [
        {"role": "user", "content": "What is the voltage of the 60 HP motor?"},
        {"role": "assistant", "content": "460 V"},
    ]

    result = rewriter.rewrite_with_history(
        "What about its stator part number?",
        history,
    )

    assert result["rewrite_success"] is True
    assert result["context_used"] is True
    assert result["rewritten_query"] == (
        "What is the stator part number of the 60 HP motor?"
    )


def test_rewrite_without_history():
    rewriter = QueryRewriter(llm=FakeLLM("unused"))

    result = rewriter.rewrite_with_history(
        "What is the pump voltage?",
        [],
    )

    assert result["rewritten_query"] == "What is the pump voltage?"
    assert result["context_used"] is False


def test_rewrite_fallback_when_llm_fails():
    class BrokenLLM:
        def invoke(self, prompt):
            raise RuntimeError("LLM unavailable")

    rewriter = QueryRewriter(llm=BrokenLLM())

    result = rewriter.rewrite_with_history(
        "What about its voltage?",
        [{"role": "user", "content": "Tell me about the pump."}],
    )

    assert result["rewritten_query"] == "What about its voltage?"
    assert result["rewrite_success"] is False
