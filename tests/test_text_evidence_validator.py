
import pytest

from techdoc_ai.rag.text_evidence_validator import (
    TextEvidenceValidator,
)


@pytest.fixture
def validator():
    return TextEvidenceValidator()


@pytest.fixture
def evidence_package():
    return {
        "evidence": [
            {
                "chunk_id": "chunk_001",
                "content": (
                    "The pump operates at 460 V. "
                    "The model is S8LA7500M4-4. "
                    "Disconnect the power before maintenance."
                ),
                "document": "pump_manual.pdf",
                "page_number": 5,
            }
        ]
    }


def test_accepts_supported_answer(validator, evidence_package):
    answer = {
        "answer": (
            "The pump operates at 460 V. "
            "Source: pump_manual.pdf, page 5."
        ),
        "abstained": False,
    }

    result = validator.validate(answer, evidence_package)

    assert result["valid"] is True
    assert result["issues"] == []


def test_rejects_unsupported_number(validator, evidence_package):
    answer = {
        "answer": "The pump operates at 480 V. "
                  "Source: pump_manual.pdf, page 5.",
        "abstained": False,
    }

    result = validator.validate(answer, evidence_package)

    assert result["valid"] is False
    assert any("numeric values" in issue for issue in result["issues"])


def test_rejects_unsupported_identifier(validator, evidence_package):
    answer = {
        "answer": (
            "The motor model is S12L7500M4-4. "
            "Source: pump_manual.pdf, page 5."
        ),
        "abstained": False,
    }

    result = validator.validate(answer, evidence_package)

    assert result["valid"] is False
    assert any("identifiers" in issue for issue in result["issues"])


def test_rejects_unknown_page(validator, evidence_package):
    answer = {
        "answer": "Source: pump_manual.pdf, page 99.",
        "abstained": False,
    }

    result = validator.validate(answer, evidence_package)

    assert result["valid"] is False
    assert any("page citation" in issue for issue in result["issues"])


def test_accepts_known_page(validator, evidence_package):
    answer = {
        "answer": "See pump_manual.pdf, page 5.",
        "abstained": False,
    }

    result = validator.validate(answer, evidence_package)

    assert result["valid"] is True


def test_warns_when_citation_is_missing(validator, evidence_package):
    answer = {
        "answer": "Disconnect the power before maintenance.",
        "abstained": False,
    }

    result = validator.validate(answer, evidence_package)

    assert result["valid"] is True
    assert any("citation" in warning for warning in result["warnings"])


def test_rejects_answer_without_evidence(validator):
    answer = {
        "answer": "The pump operates at 460 V.",
        "abstained": False,
    }

    result = validator.validate(answer, {"evidence": []})

    assert result["valid"] is False


def test_accepts_abstention_without_evidence(validator):
    answer = {
        "answer": "The available evidence is insufficient.",
        "abstained": True,
    }

    result = validator.validate(answer, {"evidence": []})

    assert result["valid"] is True


def test_rejects_abstention_with_available_evidence(
    validator,
    evidence_package,
):
    answer = {
        "answer": "The available evidence is insufficient.",
        "abstained": True,
    }

    result = validator.validate(answer, evidence_package)

    assert result["valid"] is False


def test_rejects_empty_answer(validator, evidence_package):
    answer = {
        "answer": " ",
        "abstained": False,
    }

    result = validator.validate(answer, evidence_package)

    assert result["valid"] is False


def test_rejects_invalid_answer_type(validator, evidence_package):
    with pytest.raises(TypeError):
        validator.validate(None, evidence_package)


def test_rejects_invalid_evidence_type(validator):
    with pytest.raises(ValueError):
        validator.validate(
            {"answer": "Test answer", "abstained": False},
            {"evidence": {}},
        )
