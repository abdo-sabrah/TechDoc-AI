
from techdoc_ai.workflows.conversational_rag import ConversationalRAG
from techdoc_ai.workflows.conversation_memory import ConversationMemory


class FakeRewriter:
    def rewrite_with_history(self, query, history):
        if history:
            return {
                "rewritten_query": "What is the stator part number of the 60 HP motor?",
                "context_used": True,
                "rewrite_success": True,
            }

        return {
            "rewritten_query": query,
            "context_used": False,
            "rewrite_success": False,
        }


class FakeRAGPipeline:
    def run(self, query, top_k=10, candidate_limit=None):
        return {
            "answer": f"Answer for: {query}",
            "sources": [],
            "status": "success",
        }


def test_conversational_rag_session_and_follow_up():
    conversational_rag = ConversationalRAG(
        rag_pipeline=FakeRAGPipeline(),
        memory=ConversationMemory(),
        query_rewriter=FakeRewriter(),
    )

    session_id = conversational_rag.create_session()

    first = conversational_rag.run(
        query="What is the pump voltage?",
        session_id=session_id,
    )

    second = conversational_rag.run(
        query="What about its stator part number?",
        session_id=session_id,
    )

    assert first["retrieval_query"] == "What is the pump voltage?"

    assert second["retrieval_query"] == (
        "What is the stator part number of the 60 HP motor?"
    )

    assert second["conversation"]["context_used"] is True

    history = conversational_rag.get_history(session_id)

    assert len(history) == 4
    assert history[2]["content"] == "What about its stator part number?"


def test_sessions_are_isolated():
    conversational_rag = ConversationalRAG(
        rag_pipeline=FakeRAGPipeline(),
        memory=ConversationMemory(),
        query_rewriter=FakeRewriter(),
    )

    session_a = conversational_rag.create_session()
    session_b = conversational_rag.create_session()

    conversational_rag.run("What is the pump voltage?", session_a)

    assert len(conversational_rag.get_history(session_a)) == 2
    assert conversational_rag.get_history(session_b) == []
