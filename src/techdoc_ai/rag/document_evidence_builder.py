
from typing import Any


class DocumentEvidenceBuilder:
    """Builds traceable evidence from retrieved manual page chunks."""

    def build(
        self,
        retrieval_result: dict[str, Any],
    ) -> dict[str, Any]:
        if not isinstance(retrieval_result, dict):
            raise TypeError("retrieval_result must be a dictionary.")

        query = retrieval_result.get("query")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Retrieval result must contain a valid query.")

        results = retrieval_result.get("results", [])

        if not isinstance(results, list):
            raise ValueError("Retrieval results must be a list.")

        evidence = []
        seen_chunk_ids = set()

        for item in results:
            if not isinstance(item, dict):
                continue

            document = item.get("document")

            if not isinstance(document, dict):
                continue

            if document.get("content_type") != "page_chunk":
                continue

            content = document.get("content")

            if not isinstance(content, str) or not content.strip():
                continue

            chunk_id = document.get("chunk_id")

            if not isinstance(chunk_id, str) or not chunk_id.strip():
                continue

            # Prevent duplicate chunks in the evidence.
            if chunk_id in seen_chunk_ids:
                continue

            seen_chunk_ids.add(chunk_id)

            source = document.get("source") or {}
            metadata = document.get("metadata") or {}

            page_number = document.get("page_number")

            if page_number is None:
                page_number = source.get("page_number")

            evidence.append(
                {
                    "chunk_id": chunk_id,
                    "content": content.strip(),
                    "document": document.get("document")
                    or source.get("filename"),
                    "page_number": page_number,
                    "language": document.get("language"),
                    "source": source,
                    "metadata": metadata,
                    "retrieval": {
                        "rrf_score": item.get("rrf_score"),
                        "retriever_ranks": item.get("retriever_ranks", {}),
                        "retriever_scores": item.get("retriever_scores", {}),
                    },
                }
            )

        return {
            "query": query.strip(),
            "answerable": len(evidence) > 0,
            "evidence_count": len(evidence),
            "evidence": evidence,
            "retrieval": retrieval_result.get("retrieval", {}),
        }
