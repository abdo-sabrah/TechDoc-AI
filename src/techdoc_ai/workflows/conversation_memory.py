
from collections import deque
from typing import Any
from uuid import uuid4


class ConversationMemory:
    """Simple in-memory storage for conversational RAG sessions."""

    def __init__(self, max_messages: int = 10):
        if (
            not isinstance(max_messages, int)
            or isinstance(max_messages, bool)
            or max_messages <= 0
        ):
            raise ValueError("max_messages must be a positive integer.")

        self.max_messages = max_messages
        self.sessions: dict[str, deque[dict[str, Any]]] = {}

    def create_session(self) -> str:
        """Create a new conversation session."""
        session_id = str(uuid4())
        self.sessions[session_id] = deque(maxlen=self.max_messages)
        return session_id

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> None:
        """Add a user or assistant message to a session."""
        if session_id not in self.sessions:
            raise KeyError(f"Unknown session: {session_id}")

        if role not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'.")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be a non-empty string.")

        self.sessions[session_id].append({
            "role": role,
            "content": content.strip(),
        })

    def get_history(
        self,
        session_id: str,
    ) -> list[dict[str, Any]]:
        """Return conversation history."""
        if session_id not in self.sessions:
            raise KeyError(f"Unknown session: {session_id}")

        return list(self.sessions[session_id])

    def clear_session(self, session_id: str) -> None:
        """Clear one conversation session."""
        if session_id not in self.sessions:
            raise KeyError(f"Unknown session: {session_id}")

        self.sessions[session_id].clear()

    def delete_session(self, session_id: str) -> None:
        """Delete a conversation session."""
        if session_id not in self.sessions:
            raise KeyError(f"Unknown session: {session_id}")

        del self.sessions[session_id]

    def list_sessions(self) -> list[str]:
        """Return active session IDs."""
        return list(self.sessions)
