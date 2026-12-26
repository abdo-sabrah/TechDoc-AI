
import copy
import json
from pathlib import Path
import pytest
from techdoc_ai.retrieval.embedding_model import EmbeddingModel
from techdoc_ai.retrieval.vector_store import FaissVectorStore
from techdoc_ai.retrieval.bm25_retriever import BM25Retriever
from techdoc_ai.retrieval.rrf_fusion import ReciprocalRankFusion
from techdoc_ai.retrieval.structured_constraint_matcher import (
    StructuredConstraintMatcher,
)
from techdoc_ai.retrieval.retrieval_text_builder import (
    RetrievalTextBuilder,
)
from techdoc_ai.retrieval.hybrid_retrieval_pipeline import (
    HybridRetrievalPipeline,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunked_content_corpus.jsonl"
)

MOTOR_TABLES = {
    "page_8_table_4",
    "page_9_table_1",
    "page_9_table_2",
}

TOP_K = 20
CANDIDATE_LIMIT = 40


# ============================================================
# 1. DATA LOADING
# ============================================================

def load_motor_records():
    """Load the 120 structured motor configuration records."""

    records = []

    with CORPUS_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)

            if record.get("content_type") != "structured_record":
                continue

            if record.get("table_id") not in MOTOR_TABLES:
                continue

            records.append(record)

    return records


# ============================================================
# 2. PIPELINE CONSTRUCTION
# ============================================================

def build_pipeline(records):
    """Build temporary FAISS and BM25 indexes over the same records."""

    print("\nPreparing bilingual retrieval representations...")

    text_builder = RetrievalTextBuilder()

    retrieval_texts = [
        text_builder.build(record)
        for record in records
    ]

    # Keep original corpus records unchanged.
    faiss_documents = []

    for record, retrieval_text in zip(records, retrieval_texts):
        document = copy.deepcopy(record)
        document["content"] = retrieval_text
        faiss_documents.append(document)

    print("Loading embedding model...")

    embedding_model = EmbeddingModel()

    vector_store = FaissVectorStore(embedding_model)

    print("\nBuilding temporary FAISS index...")

    vector_store.build(faiss_documents)

    bm25_retriever = BM25Retriever()

    print("\nBuilding temporary BM25 index...")

    bm25_retriever.build(
        documents=records,
        texts=retrieval_texts,
    )

    fusion = ReciprocalRankFusion(k=60)

    matcher = StructuredConstraintMatcher()

    pipeline = HybridRetrievalPipeline(
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
        fusion=fusion,
        constraint_matcher=matcher,
    )

    return pipeline

@pytest.fixture(scope="session")
def pipeline():
    records = load_motor_records()

    assert len(records) == 120, (
        f"Expected 120 motor records, found {len(records)}"
    )

    return build_pipeline(records)
# ============================================================
# 3. RESULT DISPLAY HELPERS
# ============================================================

def print_result(title, result):
    """Print a readable pipeline result."""

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    print(f"Status: {result['status']}")

    retrieval = result["retrieval"]

    print("\nRetrieval statistics:")
    print(f"FAISS results: {retrieval['faiss_count']}")
    print(f"BM25 results: {retrieval['bm25_count']}")
    print(f"Fused results: {retrieval['fused_count']}")
    print(f"Retrieval candidates retained: {retrieval['candidate_count']}")


    print(
        f"Structured records checked: "
        f"{result['matching']['total_candidates']}"
    )

    print(f"\nConfirmed matches: {len(result['matches'])}")
    print(f"Uncertain candidates: {len(result['uncertain'])}")
    print(f"Rejected candidates: {len(result['rejected'])}")

    for item in result["matches"]:
        record = item["record"]
        attributes = record.get("attributes", {})

        print("\nMatched record:")
        print(f"Record ID: {item['record_id']}")
        print(f"Table: {record.get('table_id')}")
        print(f"Page: {record.get('page_number')}")
        print(f"Model: {attributes.get('model', 'N/A')}")

        print(
            "Stator: "
            f"{attributes.get('B1_stator_part_number', 'N/A')}"
        )

        print(
            "Impeller: "
            f"{attributes.get('impeller_part_number', 'N/A')}"
        )

        evidence = item.get("retrieval_evidence", {})

        print(f"RRF score: {evidence.get('rrf_score')}")


def get_match_ids(result):
    """Return the IDs of all confirmed matches."""

    return {
        item["record_id"]
        for item in result["matches"]
    }


# ============================================================
# 4. TEST 1 — ENGLISH UNIQUE CONFIGURATION
# ============================================================

def test_unique_stator_configuration(pipeline):
    """Test a unique stator configuration."""

    result = pipeline.retrieve(
        query=(
            "Find the stator part number for a 150 HP, "
            "575 V, 3-phase motor running at 1750 RPM."
        ),
        constraints={
            "horsepower": 150,
            "voltage": 575,
            "phase": 3,
            "rpm": 1750,
            "component": "stator",
        },
        top_k=TOP_K,
        candidate_limit=CANDIDATE_LIMIT,
    )

    print_result("TEST 1 — ENGLISH UNIQUE STATOR", result)

    assert result["status"] == "unique_match"

    assert get_match_ids(result) == {
        "page_8_table_4_row_40",
    }

    print("\nTEST 1 PASSED")


# ============================================================
# 5. TEST 2 — ENGLISH AMBIGUOUS CONFIGURATION
# ============================================================

def test_ambiguous_impeller_configuration(pipeline):
    """Test a configuration shared by four different models."""

    result = pipeline.retrieve(
        query=(
            "Find the impeller part number for a 75 HP, "
            "460 V, 3-phase motor running at 1750 RPM."
        ),
        constraints={
            "horsepower": 75,
            "voltage": 460,
            "phase": 3,
            "rpm": 1750,
            "component": "impeller",
        },
        top_k=TOP_K,
        candidate_limit=CANDIDATE_LIMIT,
    )

    print_result("TEST 2 — ENGLISH AMBIGUOUS IMPELLER", result)

    expected_ids = {
        "page_9_table_1_row_3",
        "page_9_table_1_row_11",
        "page_9_table_2_row_3",
        "page_9_table_2_row_12",
    }

    assert result["status"] == "multiple_matches"
    assert get_match_ids(result) == expected_ids

    print("\nTEST 2 PASSED")


# ============================================================
# 6. TEST 3 — NONEXISTENT CONFIGURATION
# ============================================================

def test_nonexistent_configuration(pipeline):
    """Test a configuration that does not exist."""

    result = pipeline.retrieve(
        query=(
            "Find the impeller part number for a "
            "999 HP, 999 V, 3-phase motor."
        ),
        constraints={
            "horsepower": 999,
            "voltage": 999,
            "phase": 3,
            "component": "impeller",
        },
        top_k=TOP_K,
        candidate_limit=CANDIDATE_LIMIT,
    )

    print_result("TEST 3 — NONEXISTENT CONFIGURATION", result)

    assert result["status"] == "no_match"
    assert len(result["matches"]) == 0
    assert len(result["uncertain"]) == 0

    print("\nTEST 3 PASSED")


# ============================================================
# 7. TEST 4 — ARABIC UNIQUE CONFIGURATION
# ============================================================

def test_arabic_unique_stator_configuration(pipeline):
    """Test Arabic retrieval for a unique stator configuration."""

    result = pipeline.retrieve(
        query=(
            "ما رقم الجزء الخاص بالعضو الساكن لمحرك قدرته "
            "100 حصان ويعمل بجهد 460 فولت ثلاثي الطور "
            "وبسرعة 1750 دورة في الدقيقة؟"
        ),
        constraints={
            "horsepower": 100,
            "voltage": 460,
            "phase": 3,
            "rpm": 1750,
            "component": "stator",
        },
        top_k=TOP_K,
        candidate_limit=CANDIDATE_LIMIT,
    )

    print_result("TEST 4 — ARABIC UNIQUE STATOR", result)

    assert result["status"] == "unique_match"

    assert get_match_ids(result) == {
        "page_8_table_4_row_35",
    }

    matched = result["matches"][0]

    assert (
        matched["record"]["attributes"]["B1_stator_part_number"]
        == "141570031"
    )

    print("\nTEST 4 PASSED")


# ============================================================
# 8. TEST 5 — ARABIC AMBIGUOUS CONFIGURATION
# ============================================================

def test_arabic_ambiguous_impeller(pipeline):
    """Test Arabic retrieval for an ambiguous impeller configuration."""

    result = pipeline.retrieve(
        query=(
            "ما رقم جزء المروحة لمحرك قدرته 75 حصان "
            "ويعمل بجهد 460 فولت ثلاثي الطور "
            "وبسرعة 1750 دورة في الدقيقة؟"
        ),
        constraints={
            "horsepower": 75,
            "voltage": 460,
            "phase": 3,
            "rpm": 1750,
            "component": "impeller",
        },
        top_k=TOP_K,
        candidate_limit=CANDIDATE_LIMIT,
    )

    print_result("TEST 5 — ARABIC AMBIGUOUS IMPELLER", result)

    expected_ids = {
        "page_9_table_1_row_3",
        "page_9_table_1_row_11",
        "page_9_table_2_row_3",
        "page_9_table_2_row_12",
    }

    assert result["status"] == "multiple_matches"
    assert get_match_ids(result) == expected_ids

    print("\nTEST 5 PASSED")


# ============================================================
# 9. TEST 6 — EXACT MODEL RETRIEVAL
# ============================================================

def test_exact_model_with_hybrid_retrieval(pipeline):
    """Test retrieval using an exact technical model number."""

    result = pipeline.retrieve(
        query=(
            "Find the impeller part number for model "
            "S8L10000M5-4."
        ),
        constraints={
            "model": "S8L10000M5-4",
            "component": "impeller",
        },
        top_k=TOP_K,
        candidate_limit=CANDIDATE_LIMIT,
    )

    print_result("TEST 6 — EXACT MODEL RETRIEVAL", result)

    assert result["status"] == "unique_match"

    assert get_match_ids(result) == {
        "page_9_table_2_row_15",
    }

    matched = result["matches"][0]

    assert (
        matched["record"]["attributes"]["impeller_part_number"]
        == "25252D558"
    )

    print("\nTEST 6 PASSED")


# ============================================================
# 10. TEST 7 — SOURCE TRACEABILITY
# ============================================================

def test_source_traceability(pipeline):
    """Verify that matched records retain source information."""

    result = pipeline.retrieve(
        query=(
            "Find the stator part number for a 150 HP, "
            "575 V, 3-phase motor running at 1750 RPM."
        ),
        constraints={
            "horsepower": 150,
            "voltage": 575,
            "phase": 3,
            "rpm": 1750,
            "component": "stator",
        },
        top_k=TOP_K,
        candidate_limit=CANDIDATE_LIMIT,
    )

    print_result("TEST 7 — SOURCE TRACEABILITY", result)

    assert result["status"] == "unique_match"

    matched = result["matches"][0]
    record = matched["record"]

    assert matched["record_id"] == "page_8_table_4_row_40"
    assert record.get("page_number") == 8
    assert record.get("table_id") == "page_8_table_4"

    source = record.get("source", {})

    assert source, "Source metadata is missing."

    evidence = matched.get("retrieval_evidence", {})

    assert evidence.get("rrf_score") is not None
    assert evidence.get("retriever_ranks")

    print("\nSource metadata:")
    print(json.dumps(source, indent=4, ensure_ascii=False))

    print("\nRetrieval evidence:")
    print(json.dumps(evidence, indent=4, ensure_ascii=False))

    print("\nTEST 7 PASSED")


def test_exhaustive_matching_independent_of_candidate_limit(pipeline):
    """Verify that matching checks all 120 records, even with candidate_limit=1."""

    result = pipeline.retrieve(
        query=(
            "Find the stator part number for a 150 HP, "
            "575 V, 3-phase motor running at 1750 RPM."
        ),
        constraints={
            "horsepower": 150,
            "voltage": 575,
            "phase": 3,
            "rpm": 1750,
            "component": "stator",
        },
        top_k=TOP_K,
        candidate_limit=1,
    )

    print_result(
        "TEST 8 — EXHAUSTIVE MATCHING WITH CANDIDATE LIMIT 1",
        result,
    )

    # Retrieval should retain only one candidate.
    assert result["retrieval"]["candidate_count"] == 1

    # Structured matching must still examine all 120 motor records.
    matching = result["matching"]

    assert matching["exhaustive"] is True
    assert matching["total_candidates"] == 120
    assert matching["matched_count"] == 1
    assert matching["uncertain_count"] == 0
    assert matching["rejected_count"] == 119

    # The correct configuration must still be found.
    assert result["status"] == "unique_match"

    assert get_match_ids(result) == {
        "page_8_table_4_row_40",
    }

    matched = result["matches"][0]

    assert (
        matched["record"]["attributes"]["B1_stator_part_number"]
        == "141566031"
    )

    print("\nExhaustive matching statistics:")
    print(f"Records checked: {matching['total_candidates']}")
    print(f"Confirmed matches: {matching['matched_count']}")
    print(f"Rejected records: {matching['rejected_count']}")
    print(f"Retrieval candidate limit: 1")

    print("\nTEST 8 PASSED")

# ============================================================
# 11. MAIN — RUN ALL INTEGRATION TESTS
# ============================================================

def main():
    print("=" * 75)
    print("HYBRID RETRIEVAL PIPELINE INTEGRATION TEST")
    print("=" * 75)

    records = load_motor_records()

    print(f"\nLoaded structured motor records: {len(records)}")

    assert len(records) == 120, (
        f"Expected 120 records, found {len(records)}"
    )

    pipeline = build_pipeline(records)

    tests = [
        (
            "Unique stator configuration",
            lambda: test_unique_stator_configuration(pipeline),
        ),
        (
            "Ambiguous impeller configuration",
            lambda: test_ambiguous_impeller_configuration(pipeline),
        ),
        (
            "Nonexistent configuration",
            lambda: test_nonexistent_configuration(pipeline),
        ),
        (
            "Arabic unique stator",
            lambda: test_arabic_unique_stator_configuration(pipeline),
        ),
        (
            "Arabic ambiguous impeller",
            lambda: test_arabic_ambiguous_impeller(pipeline),
        ),
        (
            "Exact model retrieval",
            lambda: test_exact_model_with_hybrid_retrieval(pipeline),
        ),
        (
            "Source traceability",
            lambda: test_source_traceability(pipeline),
        ),

        (
            "Exhaustive matching independent of candidate limit",
            lambda: test_exhaustive_matching_independent_of_candidate_limit(
                pipeline
            ),
        ),

    ]

    passed = 0
    failed = 0

    for name, test_function in tests:
        try:
            test_function()
            passed += 1

        except Exception as error:
            failed += 1

            print(f"\nTEST FAILED: {name}")
            print(f"Error type: {type(error).__name__}")
            print(f"Reason: {error}")

            raise

    print("\n" + "=" * 75)
    print("INTEGRATION TEST SUMMARY")
    print("=" * 75)
    print(f"Passed: {passed}/{len(tests)}")
    print(f"Failed: {failed}/{len(tests)}")


if __name__ == "__main__":
    main()
