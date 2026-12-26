
from techdoc_ai.rag.response_formatter import ResponseFormatter
import pytest

from techdoc_ai.rag.response_formatter import ResponseFormatter


@pytest.fixture
def formatter():
    return ResponseFormatter()

def create_evidence_package():
    return {
        "status": "unique_match",
        "evidence": [
            {
                "record_id": "page_8_table_4_row_35",
                "attributes": {
                    "horsepower_raw": "100",
                    "voltage": 460,
                    "phase": 3,
                    "rpm": 1750,
                    "B1_stator_part_number": "141570031",
                },
                "source": {
                    "document": "10_pentair_hydromatic_arabic_pump_manual.pdf",
                    "page": 8,
                    "table": 4,
                    "row": 35,
                },
            }
        ],
    }


def create_generation_result():
    return {
        "answer": (
            "The stator part number for a 100 HP, 460 V, "
            "3-phase motor running at 1750 RPM is 141570031."
        ),
        "language": "English",
        "used_evidence": True,
        "abstained": False,
    }


def test_successful_formatting(formatter):
    result = formatter.format(
        create_generation_result(),
        {"valid": True, "issues": [], "warnings": []},
        create_evidence_package(),
    )

    assert result["status"] == "success"
    assert result["validated"] is True
    assert result["abstained"] is False
    assert len(result["sources"]) == 1

    print("Successful formatting test passed.")


def test_validation_failure(formatter):
    validation = {
        "valid": False,
        "issues": ["Unsupported part number."],
        "warnings": [],
    }

    result = formatter.format(
        create_generation_result(),
        validation,
        create_evidence_package(),
    )

    assert result["status"] == "validation_failed"
    assert result["abstained"] is True
    assert result["sources"] == []

    print("Validation failure test passed.")


def test_no_match_abstention(formatter):
    package = {
        "status": "no_match",
        "evidence": [],
    }

    result = formatter.format(
        {
            "answer": "Some generated answer.",
            "language": "English",
            "abstained": False,
        },
        {"valid": False},
        package,
    )

    assert result["status"] == "abstained"
    assert result["sources"] == []

    print("No-match abstention test passed.")


def test_arabic_formatting(formatter):
    generation = {
        "answer": (
            "رقم الجزء الخاص بالعضو الساكن هو 141570031."
        ),
        "language": "Arabic",
        "used_evidence": True,
        "abstained": False,
    }

    result = formatter.format(
        generation,
        {"valid": True},
        create_evidence_package(),
    )

    assert result["language"] == "Arabic"
    assert result["answer"] == generation["answer"]
    assert result["validated"] is True

    print("Arabic formatting test passed.")


def test_duplicate_source_removal(formatter):
    package = create_evidence_package()

    duplicate = package["evidence"][0].copy()
    package["evidence"].append(duplicate)

    result = formatter.format(
        create_generation_result(),
        {"valid": True},
        package,
    )

    assert len(result["sources"]) == 1

    print("Duplicate source removal test passed.")


def main():
    print("=" * 65)
    print("RESPONSE FORMATTER TESTS")
    print("=" * 65)

    formatter = ResponseFormatter()

    tests = [
        test_successful_formatting,
        test_validation_failure,
        test_no_match_abstention,
        test_arabic_formatting,
        test_duplicate_source_removal,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test(formatter)
            passed += 1
        except Exception as error:
            failed += 1
            print(f"{test.__name__} failed: {error}")

    print("\n" + "=" * 65)
    print(f"Passed: {passed}/{len(tests)}")
    print(f"Failed: {failed}")
    print("=" * 65)


if __name__ == "__main__":
    main()
