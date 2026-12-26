
import re
from typing import Any


class QuestionRouter:
    """Routes questions to structured lookup or general document QA."""

    STRUCTURED_KEYWORDS = (
        # English
        "part number",
        "part no",
        "part #",
        "model number",
        "model no",
        "horsepower",
        "hp",
        "voltage",
        "volt",
        "phase",
        "rpm",
        "stator",
        "impeller",
        "rotor",
        "shaft",
        "terminal box",
        "ring spacer",
        "part code",
        "component number",

        # Arabic
        "رقم الجزء",
        "رقم القطعة",
        "رقم الموديل",
        "رقم المحرك",
        "القدرة",
        "حصان",
        "جهد",
        "فولت",
        "طور",
        "فاز",
        "لفة",
        "دورة",
        "العضو الساكن",
        "العضو الثابت",
        "المروحة",
        "عمود الدوران",
        "صندوق التوصيلات",
        "حلقة المباعدة",
    )

    def __init__(self) -> None:
        self._patterns = [
            re.compile(
                rf"(?<!\w){re.escape(keyword)}(?!\w)",
                re.IGNORECASE,
            )
            for keyword in self.STRUCTURED_KEYWORDS
        ]

    def route(
        self,
        query: str,
        constraints: dict[str, Any] | None = None,
    ) -> str:
        """
        Return:
            structured_lookup
            document_qa
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        # Extracted technical constraints are a strong
        # indication of a structured lookup.
        if constraints:
            return "structured_lookup"

        normalized_query = query.strip()

        # Detect component and configuration lookup terminology.
        if any(pattern.search(normalized_query) for pattern in self._patterns):
            return "structured_lookup"

        # General questions about manual content.
        return "document_qa"
