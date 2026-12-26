
import pytest

from techdoc_ai.retrieval.document_retrieval_pipeline import (
    DocumentRetrievalPipeline,
)


class FakeVectorStore:
    def search(self, query, top_k):
        return [
            {
                "score": 0.95,
                "document": {
                    "chunk_id": "page_chunk_1",
                    "content_type": "page_chunk",
                    "document": "manual.pdf",
                    "page_number": 5,
                    "content": "Pump installation instructions.",
                },
            },
            {
                "score": 0.90,
                "document": {
                    "record_id": "motor_1",
                    "content_type": "structured_record",
                    "attributes": {"horsepower": 100},
                },
            },
        ]


class FakeBM25Retriever:
    def search(self, query, top_k):
        return [
            {
                "score": 8.5,
                "document": {
                    "chunk_id": "page_chunk_1",
                    "content_type": "page_chunk",
                    "document": "manual.pdf",
                    "page_number": 5,
                    "content": "Pump installation instructions.",
                },
            },
            {
                "score": 7.0,
                "document": {
                    "record_id": "motor_2",
                    "content_type": "structured_record",
                },
            },
        ]


class FakeFusion:
    def fuse(self, retriever_results):
        documents = {}

        for retriever_name, results in retriever_results.items():
            for rank, result in enumerate(results, start=1):
                document = result["document"]
                chunk_id = document["chunk_id"]

                if chunk_id not in documents:
                    documents[chunk_id] = {
                        "document": document,
                        "rrf_score": 0.0,
                        "retriever_ranks": {},
                        "retriever_scores": {},
                    }

                documents[chunk_id]["rrf_score"] += 1 / (60 + rank)
                documents[chunk_id]["retriever_ranks"][retriever_name] = rank
                documents[chunk_id]["retriever_scores"][retriever_name] = (
                    result["score"]
                )

        return sorted(
            documents.values(),
            key=lambda item: item["rrf_score"],
            reverse=True,
        )


@pytest.fixture
def pipeline():
    return DocumentRetrievalPipeline(
        vector_store=FakeVectorStore(),
        bm25_retriever=FakeBM25Retriever(),
        fusion=FakeFusion(),
    )


def test_retrieves_only_page_chunks(pipeline):
    result = pipeline.retrieve("How do I install the pump?")

    assert result["result_count"] == 1
    assert result["results"][0]["document"]["content_type"] == "page_chunk"


def test_preserves_source_information(pipeline):
    result = pipeline.retrieve("How do I install the pump?")

    document = result["results"][0]["document"]

    assert document["document"] == "manual.pdf"
    assert document["page_number"] == 5
    assert document["chunk_id"] == "page_chunk_1"


def test_combines_faiss_and_bm25(pipeline):
    result = pipeline.retrieve("How do I install the pump?")

    fused = result["results"][0]

    assert "faiss" in fused["retriever_ranks"]
    assert "bm25" in fused["retriever_ranks"]


def test_returns_retrieval_diagnostics(pipeline):
    result = pipeline.retrieve("How do I install the pump?")

    assert result["retrieval"]["faiss_page_chunks"] == 1
    assert result["retrieval"]["bm25_page_chunks"] == 1
    assert result["retrieval"]["fused_page_chunks"] == 1


def test_respects_top_k(pipeline):
    result = pipeline.retrieve(
        "How do I install the pump?",
        top_k=1,
    )

    assert len(result["results"]) <= 1


@pytest.mark.parametrize(
    "query,top_k,candidate_limit",
    [
        ("", 5, None),
        ("installation", 0, None),
        ("installation", -1, None),
        ("installation", 5, 0),
        ("installation", 5, -1),
    ],
)
def test_rejects_invalid_arguments(
    pipeline, query, top_k, candidate_limit
):
    with pytest.raises(ValueError):
        pipeline.retrieve(query, top_k, candidate_limit)
