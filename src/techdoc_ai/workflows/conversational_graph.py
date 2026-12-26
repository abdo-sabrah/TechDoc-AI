
from typing import Any, TypedDict

from langgraph.graph import StateGraph, START, END

from techdoc_ai.workflows.conversational_rag import ConversationalRAG


class ConversationState(TypedDict, total=False):
    query: str
    session_id: str
    top_k: int
    candidate_limit: int | None

    history: list[dict[str, Any]]
    retrieval_query: str
    context_used: bool
    rewrite_success: bool

    response: dict[str, Any]


class ConversationalGraph:
    """LangGraph orchestration for conversational industrial RAG."""

    def __init__(self, conversational_rag: ConversationalRAG):
        if conversational_rag is None:
            raise ValueError("conversational_rag cannot be None.")

        self.conversational_rag = conversational_rag

        graph = StateGraph(ConversationState)

        graph.add_node("load_context", self.load_context)
        graph.add_node("rewrite_query", self.rewrite_query)
        graph.add_node("execute_rag", self.execute_rag)
        graph.add_node("save_response", self.save_response)

        graph.add_edge(START, "load_context")
        graph.add_edge("load_context", "rewrite_query")
        graph.add_edge("rewrite_query", "execute_rag")
        graph.add_edge("execute_rag", "save_response")
        graph.add_edge("save_response", END)

        self.graph = graph.compile()

    def load_context(self, state: ConversationState) -> dict:
        """Load the existing session history."""

        session_id = state.get("session_id")

        if not session_id:
            session_id = self.conversational_rag.create_session()

        history = self.conversational_rag.get_history(session_id)

        return {
            "session_id": session_id,
            "history": history,
        }

    def rewrite_query(self, state: ConversationState) -> dict:
        """Resolve follow-up questions using local Qwen."""

        result = self.conversational_rag.query_rewriter.rewrite_with_history(
            query=state["query"],
            history=state.get("history", []),
        )

        return {
            "retrieval_query": result["rewritten_query"],
            "context_used": result["context_used"],
            "rewrite_success": result["rewrite_success"],
        }

    def execute_rag(self, state: ConversationState) -> dict:
        """Execute the existing RAG pipeline."""

        response = self.conversational_rag.rag_pipeline.run(
            query=state["retrieval_query"],
            top_k=state.get("top_k", 10),
            candidate_limit=state.get("candidate_limit"),
        )

        return {"response": response}

    def save_response(self, state: ConversationState) -> dict:
        """Save the original question and generated answer."""

        response = state["response"]
        session_id = state["session_id"]

        if not isinstance(response, dict):
            raise TypeError("RAGPipeline must return a dictionary.")

        self.conversational_rag.memory.add_message(
            session_id=session_id,
            role="user",
            content=state["query"],
        )

        answer = response.get("answer", "")

        if isinstance(answer, str) and answer.strip():
            self.conversational_rag.memory.add_message(
                session_id=session_id,
                role="assistant",
                content=answer,
            )

        response["session_id"] = session_id
        response["original_query"] = state["query"]
        response["retrieval_query"] = state["retrieval_query"]

        response["conversation"] = {
            "context_used": state.get("context_used", False),
            "rewrite_success": state.get("rewrite_success", False),
        }

        return {"response": response}

    def run(
        self,
        query: str,
        session_id: str | None = None,
        top_k: int = 10,
        candidate_limit: int | None = None,
    ) -> dict[str, Any]:
        """Run the compiled conversational graph."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        result = self.graph.invoke({
            "query": query.strip(),
            "session_id": session_id or "",
            "top_k": top_k,
            "candidate_limit": candidate_limit,
        })

        return result["response"]

    def get_history(self, session_id: str) -> list[dict[str, Any]]:
        return self.conversational_rag.get_history(session_id)

    def create_session(self) -> str:
        return self.conversational_rag.create_session()

    def clear_session(self, session_id: str) -> None:
        self.conversational_rag.clear_session(session_id)

    def delete_session(self, session_id: str) -> None:
        self.conversational_rag.delete_session(session_id)
