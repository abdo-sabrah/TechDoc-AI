
import pytest

from techdoc_ai.rag.answer_generator import AnswerGenerator


@pytest.fixture
def generator():
    return AnswerGenerator()


def create_evidence_package():
    """Create a realistic confirmed motor configuration."""

    return {
        "query": "Find the stator part number.",
        "status": "unique_match",
        "answerable": True,
        "evidence_count": 1,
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
                    "document": (
                        "10_pentair_hydromatic_arabic_pump_manual.pdf"
                    ),
                    "page_number": 8,
                    "table_id": "page_8_table_4",
                    "table_row": 35,
                },
                "retrieval_evidence": {
                    "rrf_score": 0.032,
                },
            }
        ],
        "uncertain_count": 0,
        "uncertain_evidence": [],
    }


def test_english_answer_generation(generator):
    """Test generation of an English technical answer."""

    question = (
        "What is the stator part number for a 100 HP, "
        "460 V, 3-phase motor running at 1750 RPM?"
    )

    result = generator.generate(
        question,
        create_evidence_package(),
    )

    print("\nENGLISH ANSWER")
    print("=" * 65)
    print(result["answer"])

    assert result["language"] == "English"
    assert result["used_evidence"] is True
    assert result["abstained"] is False

    print("\nEnglish generation test passed.")


def test_arabic_answer_generation(generator):
    """Test generation of an Arabic technical answer."""

    question = (
        "ما رقم الجزء الخاص بالعضو الساكن لمحرك قدرته "
        "100 حصان ويعمل بجهد 460 فولت ثلاثي الطور "
        "وبسرعة 1750 دورة في الدقيقة؟"
    )

    result = generator.generate(
        question,
        create_evidence_package(),
    )

    print("\nARABIC ANSWER")
    print("=" * 65)
    print(result["answer"])

    assert result["language"] == "Arabic"
    assert result["used_evidence"] is True
    assert result["abstained"] is False

    print("\nArabic generation test passed.")


def test_no_match_abstention(generator):
    """Verify that no-match results do not invoke generation."""

    evidence_package = {
        "query": "Find a nonexistent motor configuration.",
        "status": "no_match",
        "answerable": False,
        "evidence_count": 0,
        "evidence": [],
        "uncertain_count": 0,
        "uncertain_evidence": [],
    }

    result = generator.generate(
        "Find a 999 HP motor.",
        evidence_package,
    )

    print("\nNO-MATCH RESPONSE")
    print("=" * 65)
    print(result["answer"])

    assert result["abstained"] is True
    assert result["used_evidence"] is False

    print("\nNo-match abstention test passed.")


def main():
    print("=" * 65)
    print("ANSWER GENERATOR TESTS")
    print("=" * 65)

    print("\nInitializing local Qwen model...")

    generator = AnswerGenerator()

    tests = [
        ("English answer generation", test_english_answer_generation),
        ("Arabic answer generation", test_arabic_answer_generation),
        ("No-match abstention", test_no_match_abstention),
    ]

    passed = 0

    for name, test_function in tests:
        print(f"\nRunning: {name}")

        test_function(generator)

        passed += 1

    print("\n" + "=" * 65)
    print(f"Passed: {passed}/{len(tests)}")
    print("Failed: 0")


if __name__ == "__main__":
    main()
