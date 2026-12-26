
import pytest

from techdoc_ai.retrieval.constraint_extractor import ConstraintExtractor


@pytest.fixture
def extractor():
    return ConstraintExtractor()


def test_english_question(extractor):
    question = (
        "What is the stator part number for a 100 HP motor "
        "operating at 460 V, 3 phase, 1750 RPM?"
    )

    result = extractor.extract(question)

    assert result == {
        "horsepower": 100,
        "voltage": 460,
        "phase": 3,
        "rpm": 1750,
        "component": "stator",
    }


def test_arabic_question(extractor):
    question = (
        "ما رقم الجزء الخاص بالعضو الساكن لمحرك قدرته "
        "100 حصان ويعمل بجهد 460 فولت وثلاثة أطوار؟"
    )

    result = extractor.extract(question)

    assert result == {
        "horsepower": 100,
        "voltage": 460,
        "phase": 3,
        "component": "stator",
    }


def test_arabic_digits(extractor):
    question = (
        "محرك قدرته ١٠٠ حصان وجهده ٤٦٠ فولت "
        "وسرعته ١٧٥٠ دورة في الدقيقة"
    )

    result = extractor.extract(question)

    assert result["horsepower"] == 100
    assert result["voltage"] == 460
    assert result["rpm"] == 1750


def test_partial_constraints(extractor):
    result = extractor.extract("Find the impeller part number.")

    assert result == {"component": "impeller"}


def test_model_extraction(extractor):
    result = extractor.extract(
        "Find the configuration for model S8L10000M5-4"
    )

    assert result["model"] == "S8L10000M5-4"


def test_empty_question(extractor):
    with pytest.raises(ValueError):
        extractor.extract("")


