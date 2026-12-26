from techdoc_ai.retrieval.document_retrieval_pipeline import (
    DocumentRetrievalPipeline,
)


class FakeVectorStore:
    def search(self, query, top_k):
        return [
            {"document": {"content": "Pump safety", "content_type": "page_chunk"}},
            {"document": {"content": "Motor specifications", "content_type": "page_chunk"}},
        ]


class FakeBM25:
    def search(self, query, top_k):
        return [
            {"document": {"content": "Pump safety", "content_type": "page_chunk"}},
            {"document": {"content": "Electrical maintenance", "content_type": "page_chunk"}},
        ]


class FakeFusion:
    def fuse(self, ranked_lists):
        return [
            {"document": {"content": "Pump safety", "content_type": "page_chunk"}},
            {"document": {"content": "Motor specifications", "content_type": "page_chunk"}},
            {"document": {"content": "Electrical maintenance", "content_type": "page_chunk"}},
        ]


class FakeReranker:
    def rerank(self, query, results, top_k):
        return [
            {**results[2], "rerank_score": 0.9},
            {**results[0], "rerank_score": 0.8},
        ][:top_k]


def test_document_retrieval_uses_reranker():
    pipeline = DocumentRetrievalPipeline(
        FakeVectorStore(),
        FakeBM25(),
        FakeFusion(),
        reranker=FakeReranker(),
    )

    result = pipeline.retrieve("Pump maintenance", top_k=2)

    assert result["result_count"] == 2
    assert result["results"][0]["rerank_score"] == 0.9
    assert result["retrieval"]["reranked"] is True


def test_document_retrieval_without_reranker():
    pipeline = DocumentRetrievalPipeline(
        FakeVectorStore(),
        FakeBM25(),
        FakeFusion(),
    )

    result = pipeline.retrieve("Pump maintenance", top_k=2)

    assert result["result_count"] == 2
    assert "rerank_score" not in result["results"][0]
    assert result["retrieval"]["reranked"] is False