
from techdoc_ai.workflows.conversational_rag import ConversationalRAG
from techdoc_ai.workflows.conversation_memory import ConversationMemory
from techdoc_ai.workflows.conversational_graph import ConversationalGraph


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


def build_graph():
    conversational_rag = ConversationalRAG(
        rag_pipeline=FakeRAGPipeline(),
        memory=ConversationMemory(),
        query_rewriter=FakeRewriter(),
    )

    return ConversationalGraph(conversational_rag)


def test_graph_executes_and_preserves_session():
    graph = build_graph()
    session_id = graph.create_session()

    first = graph.run(
        "What is the pump voltage?",
        session_id=session_id,
    )

    second = graph.run(
        "What about its stator part number?",
        session_id=session_id,
    )

    assert first["session_id"] == session_id
    assert second["session_id"] == session_id

    assert second["retrieval_query"] == (
        "What is the stator part number of the 60 HP motor?"
    )

    assert second["conversation"]["context_used"] is True

    assert len(graph.get_history(session_id)) == 4


def test_graph_creates_session_automatically():
    graph = build_graph()

    response = graph.run("What is the pump voltage?")

    assert response["session_id"]
    assert response["original_query"] == "What is the pump voltage?"
