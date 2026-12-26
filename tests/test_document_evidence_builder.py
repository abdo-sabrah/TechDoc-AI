
import pytest

from techdoc_ai.rag.document_evidence_builder import (
    DocumentEvidenceBuilder,
)


@pytest.fixture
def builder():
    return DocumentEvidenceBuilder()


@pytest.fixture
def retrieval_result():
    return {
        "query": "How do I install the pump?",
        "results": [
            {
                "document": {
                    "chunk_id": "chunk_001",
                    "content_type": "page_chunk",
                    "content": "Disconnect the power before installation.",
                    "document": "pump_manual.pdf",
                    "page_number": 5,
                    "language": "english",
                    "source": {
                        "filename": "pump_manual.pdf",
                        "page_number": 5,
                    },
                    "metadata": {},
                },
                "rrf_score": 0.032,
                "retriever_ranks": {
                    "faiss": 1,
                    "bm25": 2,
                },
                "retriever_scores": {
                    "faiss": 0.95,
                    "bm25": 8.5,
                },
            }
        ],
        "retrieval": {
            "candidate_limit": 50,
            "faiss_page_chunks": 1,
            "bm25_page_chunks": 1,
            "fused_page_chunks": 1,
        },
    }


def test_builds_evidence(builder, retrieval_result):
    result = builder.build(retrieval_result)

    assert result["answerable"] is True
    assert result["evidence_count"] == 1
    assert result["evidence"][0]["content"] == (
        "Disconnect the power before installation."
    )


def test_preserves_source_information(builder, retrieval_result):
    result = builder.build(retrieval_result)
    evidence = result["evidence"][0]

    assert evidence["document"] == "pump_manual.pdf"
    assert evidence["page_number"] == 5
    assert evidence["chunk_id"] == "chunk_001"


def test_preserves_retrieval_scores(builder, retrieval_result):
    result = builder.build(retrieval_result)
    retrieval = result["evidence"][0]["retrieval"]

    assert retrieval["rrf_score"] == 0.032
    assert retrieval["retriever_ranks"]["faiss"] == 1
    assert retrieval["retriever_scores"]["bm25"] == 8.5


def test_removes_duplicate_chunks(builder, retrieval_result):
    retrieval_result["results"].append(
        retrieval_result["results"][0]
    )

    result = builder.build(retrieval_result)

    assert result["evidence_count"] == 1


def test_excludes_structured_records(builder, retrieval_result):
    retrieval_result["results"].append(
        {
            "document": {
                "record_id": "motor_001",
                "content_type": "structured_record",
                "content": "Horsepower: 100",
            }
        }
    )

    result = builder.build(retrieval_result)

    assert result["evidence_count"] == 1


def test_handles_empty_results(builder):
    result = builder.build(
        {
            "query": "How do I install the pump?",
            "results": [],
        }
    )

    assert result["answerable"] is False
    assert result["evidence_count"] == 0
    assert result["evidence"] == []


def test_handles_missing_content(builder, retrieval_result):
    retrieval_result["results"][0]["document"]["content"] = ""

    result = builder.build(retrieval_result)

    assert result["answerable"] is False
    assert result["evidence_count"] == 0


def test_supports_source_page_fallback(builder, retrieval_result):
    document = retrieval_result["results"][0]["document"]
    document.pop("page_number")
    
    result = builder.build(retrieval_result)

    assert result["evidence"][0]["page_number"] == 5


@pytest.mark.parametrize(
    "retrieval_result",
    [
        None,
        [],
        "invalid",
    ],
)
def test_rejects_invalid_retrieval_result(builder, retrieval_result):
    with pytest.raises(TypeError):
        builder.build(retrieval_result)


def test_rejects_missing_query(builder):
    with pytest.raises(ValueError):
        builder.build({"results": []})


def test_rejects_invalid_results_type(builder):
    with pytest.raises(ValueError):
        builder.build(
            {
                "query": "Installation instructions",
                "results": {},
            }
        )
