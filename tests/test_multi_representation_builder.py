
from types import SimpleNamespace

import pytest

from techdoc_ai.retrieval.multi_representation_builder import (
    MultiRepresentationBuilder,
)


class FakeLLM:
    def invoke(self, prompt):
        return SimpleNamespace(
            content="Pump model X100 uses a 460 V motor."
        )


@pytest.fixture
def chunk():
    return {
        "chunk_id": "doc1_page5_chunk_0001",
        "content_type": "page_chunk",
        "content": "The pump model X100 uses a 460 V motor.",
        "document": "pump_manual.pdf",
        "page_number": 5,
        "language": "en",
        "source": {"page": 5},
        "metadata": {"parent_content_id": "doc1_page5"},
    }


def test_generates_linked_summary(chunk):
    builder = MultiRepresentationBuilder(FakeLLM())

    result = builder.summarize(chunk)

    assert result["content_type"] == "summary_representation"
    assert result["original_chunk_id"] == chunk["chunk_id"]
    assert result["metadata"]["parent_chunk_id"] == chunk["chunk_id"]
    assert result["document"] == chunk["document"]
    assert result["page_number"] == chunk["page_number"]


def test_build_generates_summaries(chunk):
    builder = MultiRepresentationBuilder(FakeLLM())

    results = builder.build([chunk])

    assert len(results) == 1
    assert results[0]["original_chunk_id"] == chunk["chunk_id"]


def test_build_respects_limit(chunk):
    builder = MultiRepresentationBuilder(FakeLLM())

    results = builder.build([chunk, chunk], limit=1)

    assert len(results) == 1


def test_rejects_empty_content():
    builder = MultiRepresentationBuilder(FakeLLM())

    with pytest.raises(ValueError):
        builder.summarize({"chunk_id": "test", "content": "  "})


def test_rejects_missing_chunk_id():
    builder = MultiRepresentationBuilder(FakeLLM())

    with pytest.raises(ValueError):
        builder.summarize({"content": "Some technical content"})


def test_rejects_invalid_limit():
    builder = MultiRepresentationBuilder(FakeLLM())

    with pytest.raises(ValueError):
        builder.build([], limit=0)
