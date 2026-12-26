
from typing import Any


class MultiRepresentationBuilder:
    """Create searchable summaries linked to original document chunks."""

    def __init__(self, llm, max_summary_length: int = 150):
        if llm is None:
            raise ValueError("An LLM instance is required.")

        if (
            not isinstance(max_summary_length, int)
            or isinstance(max_summary_length, bool)
            or max_summary_length <= 0
        ):
            raise ValueError("max_summary_length must be positive.")

        self.llm = llm
        self.max_summary_length = max_summary_length

    def summarize(self, chunk: dict[str, Any]) -> dict[str, Any]:
        """Generate a searchable summary for one original chunk."""

        if not isinstance(chunk, dict):
            raise ValueError("Chunk must be a dictionary.")

        content = chunk.get("content")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Chunk content must be non-empty.")

        chunk_id = chunk.get("chunk_id")

        if not chunk_id:
            raise ValueError("Chunk must have a chunk_id.")

        prompt = f"""
You are a technical document summarization assistant.

Create a concise search-oriented summary of the technical content below.

RULES:
1. Write in the same language as the source content.
2. Preserve all technical identifiers, model numbers, part numbers,
   measurements, units, and numerical values exactly.
3. Preserve important technical relationships and conditions.
4. Do not invent information or add outside knowledge.
5. Do not turn uncertain information into confirmed facts.
6. Focus on the information that would help retrieve this content
   when answering a technical question.
7. Keep the summary within approximately
   {self.max_summary_length} words.
8. Return only the summary.

DOCUMENT:
{chunk.get("document", "Unknown")}

PAGE:
{chunk.get("page_number", "Unknown")}

SOURCE CONTENT:
{content}
"""

        response = self.llm.invoke(prompt)
        summary = getattr(response, "content", "")

        if not isinstance(summary, str) or not summary.strip():
            raise ValueError(
                f"LLM returned an empty summary for {chunk_id}."
            )

        return {
            "chunk_id": f"{chunk_id}::summary",
            "content_type": "summary_representation",
            "content": summary.strip(),
            "original_chunk_id": chunk_id,
            "document": chunk.get("document"),
            "page_number": chunk.get("page_number"),
            "language": chunk.get("language"),
            "source": chunk.get("source"),
            "metadata": {
                "representation_type": "summary",
                "parent_chunk_id": chunk_id,
                "parent_content_id": (
                    chunk.get("metadata", {}).get("parent_content_id")
                ),
            },
        }

    def build(
        self,
        chunks: list[dict[str, Any]],
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Generate summaries for selected original chunks."""

        if not isinstance(chunks, list):
            raise ValueError("Chunks must be provided as a list.")

        if limit is not None and (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit <= 0
        ):
            raise ValueError("Limit must be a positive integer.")

        selected_chunks = [
            chunk for chunk in chunks
            if chunk.get("content_type") == "page_chunk"
            and isinstance(chunk.get("content"), str)
            and chunk["content"].strip()
        ]

        if limit is not None:
            selected_chunks = selected_chunks[:limit]

        summaries = []

        for index, chunk in enumerate(selected_chunks, start=1):
            print(
                f"Generating summary {index}/{len(selected_chunks)}: "
                f"{chunk['chunk_id']}"
            )

            summaries.append(self.summarize(chunk))

        return summaries
