from typing import Any

import numpy as np
from sentence_transformers import CrossEncoder


class Reranker:
    """Rerank retrieved documents using a multilingual cross-encoder."""

    MODEL_NAME = "BAAI/bge-reranker-v2-m3"

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str = "cpu",
        batch_size: int = 8,
        max_length: int = 384,
        model=None,
    ) -> None:

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if max_length <= 0:
            raise ValueError("max_length must be positive.")

        self.batch_size = batch_size

        self.model = model if model is not None else CrossEncoder(
            model_name,
            device=device,
            max_length=max_length,
        )

    @staticmethod
    def _extract_text(result: dict[str, Any]) -> str:
        """Extract document text from a retrieval result."""

        document = result.get("document", result)

        if isinstance(document, str):
            return document.strip()

        if not isinstance(document, dict):
            raise ValueError(
                "Retrieved document must be a dictionary or string."
            )

        for field in ("content", "text", "page_content", "chunk_text"):
            value = document.get(field)

            if isinstance(value, str) and value.strip():
                return value.strip()

        raise ValueError(
            "Retrieved document contains no usable text."
        )

    def rerank(
        self,
        query: str,
        results: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Score and sort retrieved documents by query relevance."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if not isinstance(results, list):
            raise TypeError("Results must be a list.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        if not results:
            return []

        pairs = [
            [query.strip(), self._extract_text(result)]
            for result in results
        ]

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        scores = np.asarray(scores).reshape(-1)

        if len(scores) != len(results):
            raise ValueError(
                "The reranker returned an unexpected number of scores."
            )

        reranked_results = []

        for result, score in zip(results, scores):
            updated_result = dict(result)
            updated_result["rerank_score"] = float(score)
            reranked_results.append(updated_result)

        reranked_results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        return reranked_results[:top_k]