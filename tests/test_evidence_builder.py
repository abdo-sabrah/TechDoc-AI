
from techdoc_ai.rag.evidence_builder import EvidenceBuilder


def create_retrieval_result(status="unique_match"):
    """Create a representative hybrid retrieval result."""

    record = {
        "content_type": "structured_record",
        "page_number": 8,
        "table_id": "page_8_table_4",
        "attributes": {
            "horsepower_raw": "100",
            "voltage": 460,
            "phase": 3,
            "rpm": 1750,
            "B1_stator_part_number": "141570031",
        },
        "source": {
            "document": "10_pentair_hydromatic_arabic_pump_manual.pdf",
            "page_number": 8,
            "table_id": "page_8_table_4",
            "table_row": 35,
        },
    }

    match = {
        "record_id": "page_8_table_4_row_35",
        "record": record,
        "retrieval_evidence": {
            "rrf_score": 0.032,
            "retriever_ranks": {
                "faiss": 1,
                "bm25": 1,
            },
        },
    }

    return {
        "query": "Find the stator part number for a 100 HP motor.",
        "status": status,
        "matches": [match] if status == "unique_match" else [],
        "uncertain": [],
        "rejected": [],
    }


def test_build_unique_match_evidence():
    builder = EvidenceBuilder()

    result = create_retrieval_result()

    evidence = builder.build(result)

    assert evidence["status"] == "unique_match"
    assert evidence["answerable"] is True
    assert evidence["evidence_count"] == 1

    record = evidence["evidence"][0]

    assert record["record_id"] == "page_8_table_4_row_35"

    assert (
        record["attributes"]["B1_stator_part_number"]
        == "141570031"
    )

    assert record["source"]["page_number"] == 8
    assert record["source"]["table_id"] == "page_8_table_4"

    print("Unique match evidence test passed.")


def test_rejected_records_are_excluded():
    builder = EvidenceBuilder()

    result = create_retrieval_result()

    result["rejected"] = [
        {
            "record_id": "rejected_record",
            "record": {
                "attributes": {
                    "B1_stator_part_number": "WRONG123"
                }
            },
        }
    ]

    evidence = builder.build(result)

    assert evidence["evidence_count"] == 1

    evidence_ids = {
        item["record_id"]
        for item in evidence["evidence"]
    }

    assert "rejected_record" not in evidence_ids

    print("Rejected records exclusion test passed.")


def test_no_match_produces_no_answer_evidence():
    builder = EvidenceBuilder()

    result = create_retrieval_result("no_match")

    evidence = builder.build(result)

    assert evidence["answerable"] is False
    assert evidence["evidence_count"] == 0
    assert evidence["evidence"] == []

    print("No-match evidence test passed.")


def test_multiple_matches_are_preserved():
    builder = EvidenceBuilder()

    result = create_retrieval_result("multiple_matches")

    second_match = {
        "record_id": "page_9_table_1_row_3",
        "record": {
            "attributes": {
                "model": "S8LA7500M4-4",
                "impeller_part_number": "135320052",
            },
            "source": {
                "document": "10_pentair_hydromatic_arabic_pump_manual.pdf",
                "page_number": 9,
                "table_id": "page_9_table_1",
                "table_row": 3,
            },
        },
        "retrieval_evidence": {},
    }

    first_match = {
        "record_id": "page_9_table_2_row_3",
        "record": {
            "attributes": {
                "model": "S4T7500M4-4",
                "impeller_part_number": "135321092",
            },
            "source": {
                "document": "10_pentair_hydromatic_arabic_pump_manual.pdf",
                "page_number": 9,
                "table_id": "page_9_table_2",
                "table_row": 3,
            },
        },
        "retrieval_evidence": {},
    }

    result["matches"] = [first_match, second_match]

    evidence = builder.build(result)

    assert evidence["answerable"] is True
    assert evidence["evidence_count"] == 2

    assert len(evidence["evidence"]) == 2

    print("Multiple matches evidence test passed.")


def test_uncertain_records_are_separate():
    builder = EvidenceBuilder()

    result = create_retrieval_result("uncertain")

    result["uncertain"] = [
        {
            "record_id": "uncertain_record",
            "record": {
                "attributes": {
                    "horsepower": 100,
                },
                "source": {
                    "page_number": 8,
                },
            },
        }
    ]

    evidence = builder.build(result)

    assert evidence["answerable"] is False
    assert evidence["evidence_count"] == 0
    assert evidence["uncertain_count"] == 1

    assert (
        evidence["uncertain_evidence"][0]["record_id"]
        == "uncertain_record"
    )

    print("Uncertain evidence separation test passed.")


def main():
    print("=" * 65)
    print("EVIDENCE BUILDER UNIT TESTS")
    print("=" * 65)

    tests = [
        test_build_unique_match_evidence,
        test_rejected_records_are_excluded,
        test_no_match_produces_no_answer_evidence,
        test_multiple_matches_are_preserved,
        test_uncertain_records_are_separate,
    ]

    passed = 0

    for test in tests:
        test()
        passed += 1

    print("\n" + "=" * 65)
    print(f"Passed: {passed}/{len(tests)}")
    print("Failed: 0")


if __name__ == "__main__":
    main()
