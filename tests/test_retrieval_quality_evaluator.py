
import pytest

from techdoc_ai.rag.retrieval_quality_evaluator import (
    RetrievalQualityEvaluator,
)


def test_empty_results_abstain():
    evaluator = RetrievalQualityEvaluator()

    result = evaluator.evaluate({"results": []})

    assert result["status"] == "insufficient"
    assert result["action"] == "abstain"


def test_accepts_usable_evidence_without_threshold():
    evaluator = RetrievalQualityEvaluator()

    result = evaluator.evaluate({
        "results": [
            {
                "document": {"content": "Pump installation instructions."}
            }
        ]
    })

    assert result["status"] == "sufficient"
    assert result["action"] == "accept"


def test_accepts_relevant_scored_evidence():
    evaluator = RetrievalQualityEvaluator(
        min_relevance_score=0.5
    )

    result = evaluator.evaluate({
        "results": [
            {
                "document": {"content": "Motor specifications."},
                "rerank_score": 0.8,
            }
        ]
    })

    assert result["status"] == "sufficient"
    assert result["relevant_count"] == 1


def test_retries_weak_evidence():
    evaluator = RetrievalQualityEvaluator(
        min_relevance_score=0.5
    )

    result = evaluator.evaluate({
        "results": [
            {
                "document": {"content": "Unrelated content."},
                "rerank_score": 0.2,
            }
        ]
    })

    assert result["status"] == "needs_retry"
    assert result["action"] == "retry"


def test_retries_when_scores_are_missing():
    evaluator = RetrievalQualityEvaluator(
        min_relevance_score=0.5
    )

    result = evaluator.evaluate({
        "results": [
            {
                "document": {"content": "Technical content."}
            }
        ]
    })

    assert result["action"] == "retry"


def test_rejects_invalid_input():
    evaluator = RetrievalQualityEvaluator()

    with pytest.raises(TypeError):
        evaluator.evaluate(None)


def test_rejects_invalid_threshold():
    with pytest.raises(ValueError):
        RetrievalQualityEvaluator(min_relevance_score="high")
