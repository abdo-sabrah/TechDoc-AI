import re
import unicodedata
from typing import Any


class AnswerValidator:
    """
    Deterministic validation of generated answers against retrieved evidence.

    Checks:
    - Evidence availability
    - Unsupported part numbers
    - Unsupported technical numeric values
    - Source traceability
    - Retrieval-status consistency
    - Model identifier recognition

    This is an initial validation layer, not a complete semantic fact checker.
    """

    PART_NUMBER_FIELDS = {
        "stator_part_number",
        "b1_stator_part_number",
        "ring_spacer_part_number",
        "b2_ring_spacer_part_number",
        "terminal_box_part_number",
        "b3_terminal_box_part_number",
        "rotor_shaft_part_number",
        "b4_rotor_shaft_part_number",
        "impeller_part_number",
        "terminal_wire_part_number",
        "hazardous_location_wire_cover_part_number",
    }

    MODEL_FIELDS = {
        "model",
        "model_number",
        "model_id",
    }

    TECHNICAL_FIELDS = {
        "horsepower",
        "horsepower_raw",
        "horsepower_min",
        "horsepower_max",
        "voltage",
        "phase",
        "rpm",
    }

    def validate(
        self,
        answer: str,
        evidence_package: dict[str, Any],
        generation_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate a generated answer against its evidence package."""

        issues = []
        warnings = []

        if not isinstance(answer, str) or not answer.strip():
            return self._result(
                valid=False,
                issues=["Generated answer is empty."],
                warnings=warnings,
                evidence_count=0,
            )

        if not isinstance(evidence_package, dict):
            return self._result(
                valid=False,
                issues=["Evidence package must be a dictionary."],
                warnings=warnings,
                evidence_count=0,
            )

        status = evidence_package.get("status")
        evidence = evidence_package.get("evidence", [])

        if not isinstance(evidence, list):
            return self._result(
                valid=False,
                issues=["Evidence must be a list."],
                warnings=warnings,
                evidence_count=0,
            )

        if status in {"no_match", "uncertain"} or not evidence:
            return self._result(
                valid=False,
                issues=[
                    "A confident answer cannot be validated without confirmed evidence."
                ],
                warnings=warnings,
                evidence_count=len(evidence),
            )

        if status not in {"unique_match", "multiple_matches"}:
            issues.append(f"Unsupported retrieval status: {status}")

        if generation_result is not None:
            if generation_result.get("abstained") is True:
                warnings.append(
                    "The generator abstained despite available evidence."
                )

        allowed_part_numbers = set()
        allowed_model_identifiers = set()
        allowed_numeric_values = set()

        # Inspect all evidence records.
        for item in evidence:

            if not isinstance(item, dict):
                issues.append("An evidence item has an invalid structure.")
                continue

            attributes = item.get("attributes", {})
            source = item.get("source", {})

            if not isinstance(attributes, dict):
                issues.append(
                    "An evidence item's attributes are invalid."
                )
                continue

            if not isinstance(source, dict):
                issues.append(
                    "An evidence item's source is invalid."
                )
                continue

            # Validate source traceability.
            if not source.get("document"):
                issues.append(
                    "An evidence item is missing its document reference."
                )

            if source.get("page") is None:
                issues.append(
                    "An evidence item is missing its page reference."
                )

            # Collect supported part numbers, model identifiers,
            # and technical values.
            for key, value in attributes.items():

                normalized_key = key.lower()

                if normalized_key in self.PART_NUMBER_FIELDS:
                    if value is not None:
                        value = str(value).strip()

                        if value and value not in {"—", "-", "None"}:
                            allowed_part_numbers.add(
                                self._normalize(value)
                            )

                if normalized_key in self.MODEL_FIELDS:
                    if value is not None:
                        value = str(value).strip()

                        if value:
                            allowed_model_identifiers.add(
                                self._normalize(value)
                            )

                if normalized_key in self.TECHNICAL_FIELDS:
                    allowed_numeric_values.update(
                        self._extract_numbers(value)
                    )

        # Identify part-number-like identifiers in the answer.
        answer_identifiers = self._extract_identifiers(answer)

        unsupported_identifiers = [
            identifier
            for identifier in answer_identifiers
            if (
                self._normalize(identifier) not in allowed_part_numbers
                and self._normalize(identifier) not in allowed_model_identifiers
            )
        ]

        if unsupported_identifiers:
            issues.append(
                "Unsupported part-number-like identifiers found: "
                + ", ".join(sorted(unsupported_identifiers))
            )

        # Extract technical numbers, excluding numbers already recognized
        # as part of identifiers. Part numbers and model numbers are not
        # treated as measurements.
        answer_numbers = self._extract_numbers(answer)

        identifier_numbers = set()

        for identifier in answer_identifiers:
            identifier_numbers.update(
                self._extract_numbers(identifier)
            )

        technical_numbers = answer_numbers - identifier_numbers

        unsupported_numbers = [
            number
            for number in technical_numbers
            if len(number) >= 3
            and number not in allowed_numeric_values
        ]

        if unsupported_numbers:
            warnings.append(
                "Numeric values require manual verification: "
                + ", ".join(sorted(unsupported_numbers))
            )

        # Multiple-match consistency.
        if status == "multiple_matches" and len(evidence) < 2:
            issues.append(
                "Multiple-match status requires at least two evidence records."
            )

        valid = len(issues) == 0

        return self._result(
            valid=valid,
            issues=issues,
            warnings=warnings,
            evidence_count=len(evidence),
        )

    @staticmethod
    def _normalize(value: str) -> str:
        """Normalize English and Arabic text for comparison."""

        value = unicodedata.normalize("NFKC", str(value))

        value = value.translate(
            str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
        )

        return value.upper().replace(" ", "").strip()

    @staticmethod
    def _extract_numbers(value: Any) -> set[str]:
        """Extract numeric values from a value."""

        if value is None:
            return set()

        value = str(value)

        value = value.translate(
            str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
        )

        return set(re.findall(r"\d+(?:\.\d+)?", value))

    @staticmethod
    def _extract_identifiers(answer: str) -> set[str]:
        """
        Extract likely part numbers and technical identifiers.

        Requires at least six digits to avoid treating ordinary
        values such as 460 V or 1750 RPM as part numbers.
        """

        answer = unicodedata.normalize("NFKC", answer)

        answer = answer.translate(
            str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
        )

        pattern = r"(?<![A-Z0-9])[A-Z0-9][A-Z0-9-]{5,}(?![A-Z0-9])"

        candidates = re.findall(pattern, answer.upper())

        return {
            item
            for item in candidates
            if sum(character.isdigit() for character in item) >= 6
        }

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
            "checked_evidence_count": evidence_count,
        }