
import re
from typing import Any

from techdoc_ai.llm.local_llm import get_llm


class QueryRewriter:
    """Rewrite retrieval queries and resolve conversational follow-ups."""

    def __init__(self, llm=None, max_rewrites: int = 2):
        if (
            not isinstance(max_rewrites, int)
            or isinstance(max_rewrites, bool)
            or max_rewrites <= 0
        ):
            raise ValueError("max_rewrites must be a positive integer.")

        self.llm = llm if llm is not None else get_llm()
        self.max_rewrites = max_rewrites

    @staticmethod
    def _validate_query(query: str) -> str:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        return query.strip()

    @staticmethod
    def _extract_response(response: Any) -> str:
        content = getattr(response, "content", "")

        if isinstance(content, str):
            return content.strip()

        return str(content).strip()

    def rewrite(self, query: str) -> dict[str, Any]:
        """Generate alternative retrieval queries."""

        original_query = self._validate_query(query)

        prompt = f"""
You are a query rewriting assistant for industrial technical documents.

Rewrite the user's question into {self.max_rewrites} alternative
search queries that improve document retrieval.

RULES:
1. Preserve the original technical meaning.
2. Preserve model numbers, part numbers, identifiers, and numeric values exactly.
3. Do not invent technical details.
4. Use the same language as the original question.
5. Preserve mixed Arabic-English terminology.
6. Return only alternative queries, one per line.
7. Do not include numbering or explanations.

USER QUESTION:
{original_query}
"""

        try:
            response = self.llm.invoke(prompt)
            response_text = self._extract_response(response)

            rewritten_queries = []

            for line in response_text.splitlines():
                cleaned = re.sub(
                    r"^\s*(?:\d+[.)]\s*|[-•*]\s*)",
                    "",
                    line.strip(),
                ).strip()

                if cleaned and cleaned != original_query:
                    if cleaned not in rewritten_queries:
                        rewritten_queries.append(cleaned)

                if len(rewritten_queries) >= self.max_rewrites:
                    break

            return {
                "original_query": original_query,
                "rewritten_queries": rewritten_queries,
                "queries": [original_query] + rewritten_queries,
                "rewrite_success": bool(rewritten_queries),
            }

        except Exception:
            return {
                "original_query": original_query,
                "rewritten_queries": [],
                "queries": [original_query],
                "rewrite_success": False,
            }

    def rewrite_with_history(
        self,
        query: str,
        history: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Resolve a follow-up question using conversation history."""

        original_query = self._validate_query(query)

        if not isinstance(history, list):
            raise TypeError("history must be a list.")

        if not history:
            return {
                "original_query": original_query,
                "rewritten_query": original_query,
                "context_used": False,
                "rewrite_success": False,
            }

        conversation = []

        for message in history[-10:]:
            if not isinstance(message, dict):
                continue

            role = message.get("role")
            content = message.get("content")

            if role in {"user", "assistant"} and isinstance(content, str):
                conversation.append(f"{role}: {content}")

        if not conversation:
            return {
                "original_query": original_query,
                "rewritten_query": original_query,
                "context_used": False,
                "rewrite_success": False,
            }

        prompt = f"""
You are a conversational query resolver for an industrial document
intelligence assistant.

Use the conversation history to understand the user's latest question.

TASK:
Convert the latest question into ONE standalone retrieval question.

RULES:
1. Resolve references such as "it", "its", "that pump", and "the previous model".
2. Preserve the user's intended technical meaning.
3. Preserve all model numbers, part numbers, identifiers, and numeric values.
4. Never invent missing technical details.
5. Keep the language of the latest question.
6. If the question is already standalone, return it unchanged.
7. Return ONLY the standalone question. No explanations.

CONVERSATION HISTORY:
{chr(10).join(conversation)}

LATEST QUESTION:
{original_query}

STANDALONE QUESTION:
"""

        try:
            response = self.llm.invoke(prompt)
            rewritten_query = self._extract_response(response)

            rewritten_query = re.sub(
                r"^\s*(?:standalone question:\s*)",
                "",
                rewritten_query,
                flags=re.IGNORECASE,
            ).strip().strip('"').strip("'")

            if not rewritten_query:
                raise ValueError("Qwen returned an empty query.")

            return {
                "original_query": original_query,
                "rewritten_query": rewritten_query,
                "context_used": True,
                "rewrite_success": True,
            }

        except Exception:
            return {
                "original_query": original_query,
                "rewritten_query": original_query,
                "context_used": False,
                "rewrite_success": False,
            }
