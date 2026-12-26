
import pytest

from techdoc_ai.retrieval.question_router import QuestionRouter


@pytest.fixture
def router():
    return QuestionRouter()


@pytest.mark.parametrize(
    "query",
    [
        "What is the stator part number?",
        "Find the impeller number for this motor.",
        "What is the voltage of this configuration?",
        "How many horsepower does this motor have?",
        "ما رقم الجزء الخاص بالعضو الساكن؟",
        "ما رقم المروحة؟",
        "المحرك يعمل بجهد كام فولت؟",
    ],
)
def test_structured_lookup(router, query):
    assert router.route(query) == "structured_lookup"


@pytest.mark.parametrize(
    "query",
    [
        "How do I install this pump?",
        "What maintenance does the pump require?",
        "How can I troubleshoot excessive vibration?",
        "Explain the operating instructions.",
        "كيف أقوم بتركيب المضخة؟",
        "ما أسباب الاهتزاز الزائد؟",
        "كيف أقوم بصيانة المضخة؟",
    ],
)
def test_document_qa(router, query):
    assert router.route(query) == "document_qa"


def test_constraints_force_structured_lookup(router):
    constraints = {"horsepower": 100, "voltage": 460}

    assert router.route(
        "Find the relevant motor configuration.",
        constraints,
    ) == "structured_lookup"


def test_empty_query_raises_error(router):
    with pytest.raises(ValueError):
        router.route("   ")
