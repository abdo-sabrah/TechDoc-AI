
import re
from typing import Any


class TextEvidenceValidator:
    """Validate document answers against retrieved page evidence."""

    IDENTIFIER_PATTERN = re.compile(
        r"(?<![A-Z0-9])"
        r"(?=[A-Z0-9./_-]*[A-Z])"
        r"(?=[A-Z0-9./_-]*\d)"
        r"[A-Z0-9][A-Z0-9./_-]{3,}"
        r"(?![A-Z0-9])",
        re.IGNORECASE,
    )

    NUMBER_PATTERN = re.compile(
        r"(?<![A-Z0-9])\d+(?:[.,]\d+)?"
        r"(?:\s*(?:%|V|kV|W|kW|HP|RPM|°C|°F))?"
        r"(?![A-Z0-9])",
        re.IGNORECASE,
    )

    @staticmethod
    def _remove_list_numbering(answer: str) -> str:
        return re.sub(
            r"(?m)^\s*\d{1,3}[.)]\s+",
            "",
            answer,
        )

    @staticmethod
    def _remove_source_footer(answer: str) -> str:
        return re.sub(
            r"(?im)^\s*Sources?\s*:.*$",
            "",
            answer,
        )

    @staticmethod
    def _remove_citations(
        answer: str,
        known_documents: set[str],
    ) -> str:
        """Remove document and page references before factual checks."""

        cleaned = answer

        # Remove explicit Source: / Sources: citations, including inline ones.
        cleaned = re.sub(
            r"\bSources?\s*:\s*[^.\n]*(?:\.)?",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )

        # Remove known document filenames.
        for document in known_documents:
            cleaned = re.sub(
                re.escape(document),
                "",
                cleaned,
                flags=re.IGNORECASE,
            )

        # Remove page citation phrases, not unrelated factual numbers.
        cleaned = re.sub(
            r"\b(?:page|p\.?)\s*\d+\b",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )

        return cleaned

    def validate(
        self,
        answer_result: dict[str, Any],
        evidence_package: dict[str, Any],
    ) -> dict[str, Any]:

        if not isinstance(answer_result, dict):
            raise TypeError("answer_result must be a dictionary.")

        if not isinstance(evidence_package, dict):
            raise TypeError("evidence_package must be a dictionary.")

        answer = answer_result.get("answer")

        if not isinstance(answer, str) or not answer.strip():
            return self._result(
                False,
                ["Answer is empty or invalid."],
                [],
                0,
            )

        evidence = evidence_package.get("evidence", [])

        if not isinstance(evidence, list):
            raise ValueError("Evidence must be a list.")

        valid_evidence = [
            item
            for item in evidence
            if isinstance(item, dict)
            and isinstance(item.get("content"), str)
            and item["content"].strip()
        ]

        abstained = answer_result.get("abstained", False)

        if abstained:
            return self._result(
                valid=not valid_evidence,
                issues=(
                    ["Answer abstained despite available evidence."]
                    if valid_evidence else []
                ),
                warnings=[],
                evidence_count=len(valid_evidence),
            )

        if not valid_evidence:
            return self._result(
                False,
                ["A non-abstaining answer has no supporting evidence."],
                [],
                0,
            )

        issues = []
        warnings = []

        combined_evidence = "\n".join(
            item["content"] for item in valid_evidence
        )

        known_documents = {
            str(item.get("document")).casefold()
            for item in valid_evidence
            if item.get("document")
        }

        known_pages = {
            str(item.get("page_number"))
            for item in valid_evidence
            if item.get("page_number") is not None
        }

        cited_pages = self._extract_cited_pages(answer)

        for page in cited_pages:
            if page not in known_pages:
                issues.append(f"Unsupported page citation: {page}")

        cited_documents = {
            document
            for document in known_documents
            if document in answer.casefold()
        }

        # Remove citation metadata before checking factual content.
        answer_for_checks = self._remove_source_footer(answer)
        answer_for_checks = self._remove_citations(
            answer_for_checks,
            known_documents,
        )
        answer_for_checks = self._remove_list_numbering(
            answer_for_checks
        )

        answer_identifiers = {
            token.casefold()
            for token in self.IDENTIFIER_PATTERN.findall(
                answer_for_checks
            )
        }

        evidence_identifiers = {
            token.casefold()
            for token in self.IDENTIFIER_PATTERN.findall(
                combined_evidence
            )
        }

        unsupported_identifiers = (
            answer_identifiers - evidence_identifiers
        )

        if unsupported_identifiers:
            issues.append(
                "Unsupported technical identifiers: "
                + ", ".join(sorted(unsupported_identifiers))
            )

        answer_numbers = set(
            self.NUMBER_PATTERN.findall(answer_for_checks)
        )

        evidence_numbers = set(
            self.NUMBER_PATTERN.findall(combined_evidence)
        )

        unsupported_numbers = answer_numbers - evidence_numbers

        if unsupported_numbers:
            issues.append(
                "Unsupported numeric values: "
                + ", ".join(sorted(unsupported_numbers))
            )

        if not cited_documents and not cited_pages:
            warnings.append(
                "The answer does not contain an explicit document/page citation."
            )

        return self._result(
            valid=not issues,
            issues=issues,
            warnings=warnings,
            evidence_count=len(valid_evidence),
        )

    @staticmethod
    def _extract_cited_pages(answer: str) -> set[str]:
        matches = re.findall(
            r"\b(?:page|p\.?)\s*(\d+)\b",
            answer,
            flags=re.IGNORECASE,
        )

        return set(matches)

    @staticmethod
    def _result(
        valid: bool,
        issues: list[str],
        warnings: list[str],
        evidence_count: int,
    ) -> dict[str, Any]:

        return {
            "valid": valid,
            "issues": issues,
            "warnings": warnings,
            "evidence_count": evidence_count,
        }
