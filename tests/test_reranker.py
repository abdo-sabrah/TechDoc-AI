import pytest

from techdoc_ai.retrieval.reranker import Reranker


class FakeCrossEncoder:
    """Fake cross-encoder for testing."""

    def __init__(self, scores):
        self.scores = scores
        self.received_pairs = None

    def predict(self, pairs, batch_size, show_progress_bar):
        self.received_pairs = pairs
        return self.scores


@pytest.fixture
def sample_results():
    return [
        {
            "document": {
                "content": "Pump maintenance safety precautions.",
                "content_type": "page_chunk",
            },
            "rrf_score": 0.03,
        },
        {
            "document": {
                "content": "Motor electrical specifications.",
                "content_type": "page_chunk",
            },
            "rrf_score": 0.02,
        },
        {
            "document": {
                "content": "Electrical isolation before pump maintenance.",
                "content_type": "page_chunk",
            },
            "rrf_score": 0.01,
        },
    ]


def test_reranker_sorts_by_relevance(sample_results):
    fake_model = FakeCrossEncoder([0.4, 0.2, 0.9])
    reranker = Reranker(model=fake_model)

    results = reranker.rerank(
        query="Pump maintenance safety",
        results=sample_results,
        top_k=3,
    )

    assert [item["rerank_score"] for item in results] == [
        0.9, 0.4, 0.2
    ]

    assert results[0]["document"]["content"].startswith("Electrical isolation")


def test_reranker_respects_top_k(sample_results):
    fake_model = FakeCrossEncoder([0.4, 0.2, 0.9])
    reranker = Reranker(model=fake_model)

    results = reranker.rerank(
        query="Pump maintenance safety",
        results=sample_results,
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["rerank_score"] == 0.9


def test_reranker_preserves_original_metadata(sample_results):
    fake_model = FakeCrossEncoder([0.8, 0.5, 0.3])
    reranker = Reranker(model=fake_model)

    results = reranker.rerank(
        query="Pump maintenance",
        results=sample_results,
        top_k=3,
    )

    assert results[0]["rrf_score"] == 0.03
    assert results[0]["document"]["content_type"] == "page_chunk"


def test_reranker_passes_query_and_documents(sample_results):
    fake_model = FakeCrossEncoder([0.8, 0.5, 0.3])
    reranker = Reranker(model=fake_model)

    reranker.rerank(
        query="Pump maintenance",
        results=sample_results,
    )

    assert fake_model.received_pairs[0] == [
        "Pump maintenance",
        "Pump maintenance safety precautions.",
    ]


def test_reranker_handles_empty_results():
    fake_model = FakeCrossEncoder([])
    reranker = Reranker(model=fake_model)

    results = reranker.rerank(
        query="Pump maintenance",
        results=[],
    )

    assert results == []


@pytest.mark.parametrize(
    "query",
    ["", "   ", None],
)
def test_reranker_rejects_invalid_query(query):
    reranker = Reranker(model=FakeCrossEncoder([]))

    with pytest.raises(ValueError):
        reranker.rerank(query=query, results=[])


def test_reranker_rejects_invalid_top_k():
    reranker = Reranker(model=FakeCrossEncoder([]))

    with pytest.raises(ValueError):
        reranker.rerank(
            query="Pump maintenance",
            results=[],
            top_k=0,
        )


def test_reranker_rejects_missing_document_text():
    reranker = Reranker(model=FakeCrossEncoder([0.5]))

    with pytest.raises(ValueError):
        reranker.rerank(
            query="Pump maintenance",
            results=[{"document": {"content_type": "page_chunk"}}],
        )