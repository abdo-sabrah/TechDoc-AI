
import json
from pathlib import Path

import pytest

from techdoc_ai.retrieval.structured_constraint_matcher import (
    StructuredConstraintMatcher,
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


# ============================================================
# PYTEST FIXTURES
# ============================================================

@pytest.fixture(scope="session")
def matcher():
    """Create one matcher instance for the test session."""
    return StructuredConstraintMatcher()


@pytest.fixture(scope="session")
def records():
    """Load all 120 structured motor configuration records."""
    loaded_records = []

    with CORPUS_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            if record.get("content_type") != "structured_record":
                continue

            if record.get("table_id") not in MOTOR_TABLES:
                continue

            loaded_records.append(record)

    assert len(loaded_records) == 120, (
        f"Expected 120 records, found {len(loaded_records)}"
    )

    return loaded_records


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_result(title, result):
    """Display matcher results."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    print(f"Total candidates: {result['total_candidates']}")
    print(f"Matches: {len(result['matches'])}")
    print(f"Rejected: {len(result['rejected'])}")
    print(f"Uncertain: {len(result['uncertain'])}")

    for item in result["matches"]:
        record = item["record"]
        record_id = record.get("metadata", {}).get("record_id")
        attributes = record.get("attributes", {})

        print(f"\nMatched record: {record_id}")
        print(f"Table: {record.get('table_id')}")
        print(f"Page: {record.get('page_number')}")
        print(f"Model: {attributes.get('model', 'N/A')}")

        print(
            "Part number: ",
            attributes.get("B1_stator_part_number")
            or attributes.get("impeller_part_number")
            or "N/A",
        )

        print(f"Constraint status: {item['constraint_status']}")


def get_matched_ids(result):
    """Return stable record IDs from matched results."""
    return {
        item["record"].get("metadata", {}).get("record_id")
        for item in result["matches"]
    }


# ============================================================
# TEST 1 — PAGE 8 STATOR CONFIGURATION
# ============================================================

def test_page8_stator(matcher, records):
    """Test exact 150 HP / 575 V stator configuration."""

    result = matcher.match(
        candidates=records,
        constraints={
            "horsepower": 150,
            "voltage": 575,
            "phase": 3,
            "component": "stator",
        },
    )

    print_result("TEST 1 — PAGE 8 STATOR CONFIGURATION", result)

    expected_ids = {
        "page_8_table_4_row_40",
    }

    assert get_matched_ids(result) == expected_ids

    print("TEST 1 PASSED")


# ============================================================
# TEST 2 — EXACT MODEL LOOKUP
# ============================================================

def test_exact_model(matcher, records):
    """Test exact Page 9 model lookup."""

    result = matcher.match(
        candidates=records,
        constraints={
            "model": "S8L10000M5-4",
        },
    )

    print_result("TEST 2 — EXACT MODEL CODE", result)

    expected_ids = {
        "page_9_table_2_row_15",
    }

    assert get_matched_ids(result) == expected_ids

    print("TEST 2 PASSED")


# ============================================================
# TEST 3 — AMBIGUOUS CONFIGURATION
# ============================================================

def test_ambiguous_impeller(matcher, records):
    """Return every model sharing the requested configuration."""

    result = matcher.match(
        candidates=records,
        constraints={
            "horsepower": 75,
            "voltage": 460,
            "phase": 3,
            "rpm": 1750,
            "component": "impeller",
        },
    )

    print_result("TEST 3 — AMBIGUOUS IMPELLER CONFIGURATION", result)

    expected_ids = {
        "page_9_table_1_row_3",
        "page_9_table_1_row_11",
        "page_9_table_2_row_3",
        "page_9_table_2_row_12",
    }

    actual_ids = get_matched_ids(result)

    assert actual_ids == expected_ids, (
        f"Expected {expected_ids}, received {actual_ids}"
    )

    print("TEST 3 PASSED")


# ============================================================
# TEST 4 — NONEXISTENT CONFIGURATION
# ============================================================

def test_nonexistent_configuration(matcher, records):
    """A nonexistent configuration must return no matches."""

    result = matcher.match(
        candidates=records,
        constraints={
            "horsepower": 999,
            "voltage": 999,
            "phase": 3,
            "component": "impeller",
        },
    )

    print_result("TEST 4 — NONEXISTENT CONFIGURATION", result)

    assert len(result["matches"]) == 0
    assert len(result["uncertain"]) == 0

    print("TEST 4 PASSED")


# ============================================================
# TEST 5 — MISSING ATTRIBUTE
# ============================================================

def test_missing_attribute(matcher):
    """Missing attributes must not be accepted as valid matches."""

    incomplete_record = {
        "metadata": {
            "record_id": "test_incomplete_record",
        },
        "table_id": "page_9_table_1",
        "attributes": {
            "horsepower": 75,
            "rpm": 1750,
            "model": "TEST-MODEL",
            "impeller_part_number": "123456",
        },
    }

    result = matcher.match(
        candidates=[incomplete_record],
        constraints={
            "horsepower": 75,
            "voltage": 460,
            "component": "impeller",
        },
    )

    print_result("TEST 5 — MISSING ATTRIBUTE", result)

    assert len(result["matches"]) == 0
    assert len(result["uncertain"]) == 1

    print("TEST 5 PASSED")
