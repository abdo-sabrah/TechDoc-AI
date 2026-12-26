
from typing import Any


class RetrievalQualityEvaluator:
    """Evaluate retrieved evidence for a lightweight CRAG workflow."""

    def __init__(
        self,
        min_relevance_score: float | None = None,
    ):
        if min_relevance_score is not None:
            if (
                not isinstance(min_relevance_score, (int, float))
                or isinstance(min_relevance_score, bool)
            ):
                raise ValueError(
                    "min_relevance_score must be numeric or None."
                )

        self.min_relevance_score = min_relevance_score

    @staticmethod
    def _get_content(result: dict[str, Any]) -> str:
        document = result.get("document", result)

        if not isinstance(document, dict):
            return ""

        content = document.get("content", "")
        return content.strip() if isinstance(content, str) else ""

    def evaluate(
        self,
        retrieval_result: dict[str, Any],
    ) -> dict[str, Any]:
        """Classify retrieval quality and recommend the next action."""

        if not isinstance(retrieval_result, dict):
            raise TypeError("retrieval_result must be a dictionary.")

        results = retrieval_result.get("results", [])

        if not isinstance(results, list):
            raise ValueError("Retrieval results must be a list.")

        valid_results = [
            result for result in results
            if isinstance(result, dict)
            and self._get_content(result)
        ]

        if not valid_results:
            return {
                "status": "insufficient",
                "action": "abstain",
                "reason": "No usable evidence was retrieved.",
                "evidence_count": 0,
                "relevant_count": 0,
                "scores_available": False,
            }

        # Check reranker scores when a threshold is configured.
        scored_results = [
            result for result in valid_results
            if isinstance(result.get("rerank_score"), (int, float))
            and not isinstance(result.get("rerank_score"), bool)
        ]

        if self.min_relevance_score is None:
            return {
                "status": "sufficient",
                "action": "accept",
                "reason": (
                    "Usable evidence was retrieved. "
                    "No relevance threshold has been configured."
                ),
                "evidence_count": len(valid_results),
                "relevant_count": len(valid_results),
                "scores_available": bool(scored_results),
            }

        if not scored_results:
            return {
                "status": "needs_retry",
                "action": "retry",
                "reason": (
                    "Relevance scores are unavailable, "
                    "so evidence quality cannot be assessed."
                ),
                "evidence_count": len(valid_results),
                "relevant_count": 0,
                "scores_available": False,
            }

        relevant_results = [
            result for result in scored_results
            if result["rerank_score"] >= self.min_relevance_score
        ]

        if relevant_results:
            return {
                "status": "sufficient",
                "action": "accept",
                "reason": "Relevant evidence passed the score threshold.",
                "evidence_count": len(valid_results),
                "relevant_count": len(relevant_results),
                "scores_available": True,
            }

        return {
            "status": "needs_retry",
            "action": "retry",
            "reason": "Retrieved evidence did not pass the score threshold.",
            "evidence_count": len(valid_results),
            "relevant_count": 0,
            "scores_available": True,
        }
