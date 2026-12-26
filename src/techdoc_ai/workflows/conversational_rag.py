
from typing import Any

from techdoc_ai.retrieval.query_rewriter import QueryRewriter
from techdoc_ai.workflows.conversation_memory import ConversationMemory


class ConversationalRAG:
    """Add session memory and contextual follow-ups to the RAG pipeline."""

    def __init__(
        self,
        rag_pipeline,
        memory: ConversationMemory | None = None,
        query_rewriter: QueryRewriter | None = None,
    ):
        if rag_pipeline is None:
            raise ValueError("rag_pipeline cannot be None.")

        self.rag_pipeline = rag_pipeline
        self.memory = memory or ConversationMemory()
        self.query_rewriter = query_rewriter or QueryRewriter()

    def create_session(self) -> str:
        """Create a new conversation session."""
        return self.memory.create_session()

    def run(
        self,
        query: str,
        session_id: str | None = None,
        top_k: int = 10,
        candidate_limit: int | None = None,
    ) -> dict[str, Any]:
        """Run RAG using conversation history to resolve follow-ups."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        query = query.strip()

        # Create a session if the caller did not provide one.
        if session_id is None:
            session_id = self.create_session()

        # Retrieve previous conversation before adding the new question.
        history = self.memory.get_history(session_id)

        # Resolve references using local Qwen when history exists.
        rewrite_result = self.query_rewriter.rewrite_with_history(
            query=query,
            history=history,
        )

        retrieval_query = rewrite_result["rewritten_query"]

        # Reuse the existing RAG pipeline without duplicating its logic.
        response = self.rag_pipeline.run(
            query=retrieval_query,
            top_k=top_k,
            candidate_limit=candidate_limit,
        )

        if not isinstance(response, dict):
            raise TypeError("RAGPipeline must return a dictionary.")

        # Save the original user question, not the rewritten query.
        self.memory.add_message(
            session_id=session_id,
            role="user",
            content=query,
        )

        answer = response.get("answer", "")

        if isinstance(answer, str) and answer.strip():
            self.memory.add_message(
                session_id=session_id,
                role="assistant",
                content=answer,
            )

        # Preserve all original RAG response fields.
        response["session_id"] = session_id
        response["original_query"] = query
        response["retrieval_query"] = retrieval_query
        response["conversation"] = {
            "context_used": rewrite_result["context_used"],
            "rewrite_success": rewrite_result["rewrite_success"],
        }

        return response

    def get_history(self, session_id: str) -> list[dict[str, Any]]:
        """Get the conversation history."""
        return self.memory.get_history(session_id)

    def clear_session(self, session_id: str) -> None:
        """Clear messages without deleting the session."""
        self.memory.clear_session(session_id)

    def delete_session(self, session_id: str) -> None:
        """Delete a conversation session."""
        self.memory.delete_session(session_id)
