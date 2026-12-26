
from typing import Any


class ResponseFormatter:
    """
    Format validated RAG results into a consistent user-facing response.

    Responsibilities:
    - Present generated answers.
    - Include source references.
    - Handle multiple evidence records.
    - Abstain when evidence or validation is insufficient.
    - Preserve Arabic or English response language.
    """

    ABSTENTION_MESSAGES = {
        "Arabic": (
            "لا يمكن تقديم إجابة موثوقة بناءً على الأدلة المتاحة."
        ),
        "English": (
            "A reliable answer cannot be provided "
            "based on the available evidence."
        ),
    }

    VALIDATION_FAILURE_MESSAGES = {
        "Arabic": (
            "تعذر التحقق من الإجابة مقابل الأدلة المتاحة. "
            "لذلك لن يتم تقديمها كإجابة مؤكدة."
        ),
        "English": (
            "The generated answer could not be verified "
            "against the available evidence. "
            "It will not be presented as a confirmed answer."
        ),
    }

    def format(
        self,
        generation_result: dict[str, Any],
        validation_result: dict[str, Any],
        evidence_package: dict[str, Any],
    ) -> dict[str, Any]:
        """Format the final response."""

        if not isinstance(generation_result, dict):
            raise TypeError("generation_result must be a dictionary.")

        if not isinstance(validation_result, dict):
            raise TypeError("validation_result must be a dictionary.")

        if not isinstance(evidence_package, dict):
            raise TypeError("evidence_package must be a dictionary.")

        language = generation_result.get("language", "English")

        if language not in {"Arabic", "English"}:
            language = "English"

        retrieval_status = evidence_package.get("status")
        evidence = evidence_package.get("evidence", [])

        if not isinstance(evidence, list):
            raise ValueError("Evidence must be a list.")

        # Handle missing evidence and generator abstention.
        if (
            retrieval_status in {"no_match", "uncertain"}
            or not evidence
            or generation_result.get("abstained") is True
        ):
            return self._build_response(
                answer=self.ABSTENTION_MESSAGES[language],
                sources=[],
                status="abstained",
                validated=False,
                abstained=True,
                language=language,
            )

        # Never expose an answer that failed validation.
        if validation_result.get("valid") is not True:
            return self._build_response(
                answer=self.VALIDATION_FAILURE_MESSAGES[language],
                sources=[],
                status="validation_failed",
                validated=False,
                abstained=True,
                language=language,
            )

        answer = generation_result.get("answer")

        if not isinstance(answer, str) or not answer.strip():
            return self._build_response(
                answer=self.ABSTENTION_MESSAGES[language],
                sources=[],
                status="abstained",
                validated=False,
                abstained=True,
                language=language,
            )

        sources = self._extract_sources(evidence)

        # A validated answer must have traceable sources.
        if not sources:
            return self._build_response(
                answer=self.VALIDATION_FAILURE_MESSAGES[language],
                sources=[],
                status="validation_failed",
                validated=False,
                abstained=True,
                language=language,
            )

        return self._build_response(
            answer=answer.strip(),
            sources=sources,
            status="success",
            validated=True,
            abstained=False,
            language=language,
        )

    @staticmethod
    def _extract_sources(
        evidence: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Extract unique source references from evidence."""

        sources = []
        seen = set()

        for item in evidence:

            if not isinstance(item, dict):
                continue

            source = item.get("source", {})

            if not isinstance(source, dict):
                continue

            document = source.get("document")
            page = source.get("page")

            if not document or page is None:
                continue

            table = source.get("table")
            row = source.get("row")

            source_key = (
                document,
                page,
                table,
                row,
            )

            if source_key in seen:
                continue

            seen.add(source_key)

            sources.append({
                "document": document,
                "page": page,
                "table": table,
                "row": row,
            })

        return sources

    @staticmethod
    def _build_response(
        answer: str,
        sources: list[dict[str, Any]],
        status: str,
        validated: bool,
        abstained: bool,
        language: str,
    ) -> dict[str, Any]:

        return {
            "answer": answer,
            "sources": sources,
            "status": status,
            "validated": validated,
            "abstained": abstained,
            "language": language,
        }
