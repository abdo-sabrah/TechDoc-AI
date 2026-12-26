
from types import SimpleNamespace

import pytest

from techdoc_ai.rag.document_answer_generator import (
    DocumentAnswerGenerator,
)


class FakeLLM:
    def __init__(self, response="Disconnect the power before installation."):
        self.response = response
        self.last_prompt = None
        self.call_count = 0

    def invoke(self, prompt):
        self.last_prompt = prompt
        self.call_count += 1
        return SimpleNamespace(content=self.response)


@pytest.fixture
def evidence_package():
    return {
        "query": "How do I install the pump?",
        "answerable": True,
        "evidence_count": 1,
        "evidence": [
            {
                "chunk_id": "chunk_001",
                "content": "Disconnect the power before installation.",
                "document": "pump_manual.pdf",
                "page_number": 5,
                "language": "english",
            }
        ],
    }


def test_generates_answer(evidence_package):
    llm = FakeLLM()
    generator = DocumentAnswerGenerator(llm=llm)

    result = generator.generate(
        "How do I install the pump?",
        evidence_package,
    )

    assert result["answer"] == (
        "Disconnect the power before installation."
    )
    assert result["used_evidence"] is True
    assert result["abstained"] is False


def test_detects_english(evidence_package):
    generator = DocumentAnswerGenerator(llm=FakeLLM())

    result = generator.generate(
        "How do I install the pump?",
        evidence_package,
    )

    assert result["language"] == "English"


def test_detects_arabic(evidence_package):
    generator = DocumentAnswerGenerator(llm=FakeLLM())

    result = generator.generate(
        "كيف أقوم بتركيب المضخة؟",
        evidence_package,
    )

    assert result["language"] == "Arabic"


def test_includes_document_evidence_in_prompt(evidence_package):
    llm = FakeLLM()
    generator = DocumentAnswerGenerator(llm=llm)

    generator.generate(
        "How do I install the pump?",
        evidence_package,
    )

    assert "pump_manual.pdf" in llm.last_prompt
    assert "Page: 5" in llm.last_prompt
    assert "Disconnect the power before installation." in llm.last_prompt


def test_includes_grounding_rules(evidence_package):
    llm = FakeLLM()
    generator = DocumentAnswerGenerator(llm=llm)

    generator.generate(
        "How do I install the pump?",
        evidence_package,
    )

    assert "Never invent technical values" in llm.last_prompt
    assert "using ONLY" in llm.last_prompt


def test_abstains_without_evidence():
    llm = FakeLLM()
    generator = DocumentAnswerGenerator(llm=llm)

    result = generator.generate(
        "How do I install the pump?",
        {"evidence": []},
    )

    assert result["abstained"] is True
    assert result["used_evidence"] is False
    assert llm.call_count == 0


def test_abstains_with_empty_content():
    llm = FakeLLM()
    generator = DocumentAnswerGenerator(llm=llm)

    result = generator.generate(
        "How do I install the pump?",
        {
            "evidence": [
                {
                    "content": "   ",
                    "document": "pump_manual.pdf",
                }
            ]
        },
    )

    assert result["abstained"] is True
    assert llm.call_count == 0


def test_arabic_abstention():
    generator = DocumentAnswerGenerator(llm=FakeLLM())

    result = generator.generate(
        "كيف أقوم بتركيب المضخة؟",
        {"evidence": []},
    )

    assert result["language"] == "Arabic"
    assert "المعلومات المتاحة" in result["answer"]


def test_rejects_empty_question():
    generator = DocumentAnswerGenerator(llm=FakeLLM())

    with pytest.raises(ValueError):
        generator.generate(" ", {"evidence": []})


def test_rejects_invalid_evidence_package():
    generator = DocumentAnswerGenerator(llm=FakeLLM())

    with pytest.raises(TypeError):
        generator.generate("Installation instructions", None)


def test_rejects_invalid_evidence_type():
    generator = DocumentAnswerGenerator(llm=FakeLLM())

    with pytest.raises(ValueError):
        generator.generate(
            "Installation instructions",
            {"evidence": {}},
        )


def test_rejects_empty_llm_response(evidence_package):
    generator = DocumentAnswerGenerator(llm=FakeLLM(""))

    with pytest.raises(ValueError):
        generator.generate(
            "How do I install the pump?",
            evidence_package,
        )
