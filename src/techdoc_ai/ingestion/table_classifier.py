
import re
from typing import Any


PARTS_LIST_HEADERS = {
    "الكمية",
    "وصف الجزء",
    "رقم الجزء",
    "الرقم",
}

MOTOR_CONFIGURATION_MARKERS = {
    "b1",
    "b2",
    "b3",
    "b4",
    "حصان",
    "فولطية",
}


def normalize_header(value: str) -> str:
    """
    Normalize whitespace and Latin letter casing.

    Original header text remains unchanged in the input table.
    """

    value = re.sub(r"\s+", " ", value.strip())
    return value.casefold()


def classify_table(
    table: dict[str, Any],
) -> dict[str, Any]:
    """
    Classify a reconstructed table using its header labels.

    Confidence is a rule-based matching score, not a
    statistically calibrated probability.
    """

    rows = table.get("rows", [])

    if not rows:
        return {
            "table_type": "unknown",
            "confidence": 0.0,
            "matched_evidence": [],
            "unmatched_headers": [],
            "classification_method": "header_rules",
        }

    header_cells = sorted(
        rows[0].get("cells", []),
        key=lambda cell: cell["column_index"],
    )

    original_headers = [
        cell.get("text", "").strip()
        for cell in header_cells
    ]

    normalized_headers = [
        normalize_header(header)
        for header in original_headers
    ]

    # Rule 1: Parts list
    parts_headers = {
        normalize_header(header)
        for header in PARTS_LIST_HEADERS
    }

    parts_matches = [
        header
        for header in normalized_headers
        if header in parts_headers
    ]

    if (
        len(normalized_headers) == 4
        and set(normalized_headers) == parts_headers
    ):
        return {
            "table_type": "parts_list",
            "confidence": 1.0,
            "matched_evidence": parts_matches,
            "unmatched_headers": [],
            "original_headers": original_headers,
            "classification_method": "header_rules",
        }

    # Rule 2: Motor configuration
    motor_markers = {
        marker.casefold()
        for marker in MOTOR_CONFIGURATION_MARKERS
    }

    motor_matches = []

    for header in normalized_headers:

        if any(
            re.search(
                rf"(?<![a-z0-9]){re.escape(marker)}(?![a-z0-9])",
                header,
            )
            for marker in motor_markers
        ):
            motor_matches.append(header)

        elif any(
            marker in header
            for marker in ("حصان", "فولطية")
        ):
            motor_matches.append(header)

    required_motor_groups = (
        {"b1", "b2", "b3", "b4"},
        {"حصان"},
        {"فولطية"},
    )

    matched_groups = 0

    for group in required_motor_groups:

        group_found = any(
            any(
                marker in header
                for marker in group
            )
            for header in normalized_headers
        )

        if group_found:
            matched_groups += 1

    if (
        len(normalized_headers) == 6
        and matched_groups == 3
    ):
        return {
            "table_type": "motor_configuration",
            "confidence": 1.0,
            "matched_evidence": motor_matches,
            "unmatched_headers": [
                header
                for header in normalized_headers
                if header not in motor_matches
            ],
            "original_headers": original_headers,
            "classification_method": "header_rules",
        }

    # Rule 3: Unknown table
    recognized_headers = (
        parts_headers | motor_markers
    )

    return {
        "table_type": "unknown",
        "confidence": 0.0,
        "matched_evidence": [
            header
            for header in normalized_headers
            if header in recognized_headers
        ],
        "unmatched_headers": [
            header
            for header in normalized_headers
            if header not in recognized_headers
        ],
        "original_headers": original_headers,
        "classification_method": "header_rules",
    }
