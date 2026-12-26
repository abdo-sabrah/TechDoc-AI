
import pytest

from techdoc_ai.rag.answer_validator import AnswerValidator


@pytest.fixture
def validator():
    return AnswerValidator()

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


def test_supported_answer(validator):
    answer = (
        "The stator part number for a 100 HP, 460 V, "
        "3-phase motor running at 1750 RPM is 141570031."
    )

    result = validator.validate(
        answer,
        create_evidence_package(),
    )

    assert result["valid"] is True
    assert len(result["issues"]) == 0

    print("Supported answer test passed.")


def test_unsupported_part_number(validator):
    answer = (
        "The stator part number is 999999999."
    )

    result = validator.validate(
        answer,
        create_evidence_package(),
    )

    assert result["valid"] is False
    assert any(
        "Unsupported part-number" in issue
        for issue in result["issues"]
    )

    print("Unsupported part number test passed.")


def test_missing_evidence(validator):
    answer = "The stator part number is 141570031."

    package = {
        "status": "no_match",
        "evidence": [],
    }

    result = validator.validate(answer, package)

    assert result["valid"] is False

    print("Missing evidence test passed.")


def test_missing_source_reference(validator):
    package = create_evidence_package()

    package["evidence"][0]["source"] = {
        "document": "manual.pdf"
    }

    result = validator.validate(
        "The stator part number is 141570031.",
        package,
    )

    assert result["valid"] is False
    assert any(
        "page reference" in issue
        for issue in result["issues"]
    )

    print("Missing source reference test passed.")


def test_arabic_answer(validator):
    answer = (
        "رقم الجزء الخاص بالعضو الساكن هو 141570031 "
        "لمحرك قدرته 100 حصان وجهده 460 فولت "
        "ثلاثي الطور وسرعته 1750 دورة في الدقيقة."
    )

    result = validator.validate(
        answer,
        create_evidence_package(),
    )

    assert result["valid"] is True

    print("Arabic answer test passed.")


def main():
    print("=" * 65)
    print("ANSWER VALIDATOR TESTS")
    print("=" * 65)

    validator = AnswerValidator()

    tests = [
        test_supported_answer,
        test_unsupported_part_number,
        test_missing_evidence,
        test_missing_source_reference,
        test_arabic_answer,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test(validator)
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
