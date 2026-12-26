
from typing import Any


class ReciprocalRankFusion:
    """
    Combines ranked retrieval results using Reciprocal Rank Fusion.

    Expected result format:
    {
        "score": float,
        "document": dict
    }
    """

    def __init__(self, k: int = 60):
        if k <= 0:
            raise ValueError("k must be greater than zero.")

        self.k = k

    @staticmethod
    def _get_document_id(document: dict) -> str:
        """
        Extract a stable identity from a retrieved document.
        """

        metadata = document.get("metadata", {})

        record_id = metadata.get("record_id")

        if record_id:
            return str(record_id)

        chunk_id = document.get("chunk_id")

        if chunk_id:
            return str(chunk_id)

        raise ValueError(
            "Document has neither metadata.record_id nor chunk_id."
        )

    def fuse(
        self,
        ranked_lists: dict[str, list[dict[str, Any]]]
    ) -> list[dict[str, Any]]:

        fused_documents = {}

        for retriever_name, results in ranked_lists.items():

            for rank, result in enumerate(results, start=1):

                document = result["document"]
                document_id = self._get_document_id(document)

                if document_id not in fused_documents:

                    fused_documents[document_id] = {
                        "document": document,
                        "rrf_score": 0.0,
                        "retriever_ranks": {},
                        "retriever_scores": {}
                    }

                entry = fused_documents[document_id]

                entry["rrf_score"] += 1.0 / (self.k + rank)

                entry["retriever_ranks"][retriever_name] = rank
                entry["retriever_scores"][retriever_name] = result.get(
                    "score"
                )

        fused_results = list(fused_documents.values())

        fused_results.sort(
            key=lambda item: item["rrf_score"],
            reverse=True
        )

        return fused_results
