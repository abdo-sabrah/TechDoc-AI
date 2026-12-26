
import re
from typing import Any


# Page 9 configuration table column mapping.
COLUMN_MAPPING = {
    "hazardous_location_wire_cover": 0,
    "terminal_wire": 1,
    "impeller": 2,
    "balance": 3,
    "voltage_phase": 4,
    "horsepower": 5,
    "model": 6,
}


def _get_cell_text(row: dict, column_index: int) -> str:
    """
    Safely retrieve text from a specific cell in a row.
    """

    cells = row.get("cells", [])

    for cell in cells:
        if cell.get("column_index") == column_index:
            return cell.get("text", "").strip()

    return ""


def _get_row_cells(row: dict) -> dict:
    """
    Return row cells indexed by column number.
    """

    return {
        cell["column_index"]: cell
        for cell in row.get("cells", [])
    }


def _detect_model_family(text: str) -> str | None:
    """
    Detect a model-family heading such as S8LA(X) or S12L(X).

    Returns the original extracted heading without modification.
    """

    text = text.strip()

    if re.fullmatch(r"[A-Z0-9]+\(X\)", text):
        return text

    return None


def _detect_rpm(text: str) -> int | None:
    """
    Detect RPM from an Arabic group heading.

    Example:
        دورة في الدقيقة 1750

    Returns:
        1750
    """

    text = text.strip()

    match = re.search(
        r"دورة\s+في\s+الدقيقة\s*(\d+)",
        text,
    )

    if match:
        return int(match.group(1))

    return None


def _is_group_heading(text: str) -> bool:
    """
    Determine whether a row contains a model or RPM heading.
    """

    return (
        _detect_model_family(text) is not None
        or _detect_rpm(text) is not None
    )


def _build_source_metadata(
    table_structure: dict,
    row: dict,
) -> dict:
    """
    Preserve the original table and row traceability.
    """

    return {
        "table_id": table_structure["table_id"],
        "page_number": table_structure["page_number"],
        "table_index": table_structure["table_index"],
        "row_index": row["row_index"],
        "row_number": row["row_index"] + 1,
        "row_cells": {
            str(cell["column_index"]): {
                "bbox": cell.get("bbox"),
                "text": cell.get("text", ""),
            }
            for cell in row.get("cells", [])
        },
    }


def parse_grouped_configuration_table(
    table_structure: dict,
) -> dict:
    """
    Parse a grouped industrial configuration table.

    The parser handles:
    - Model-family headings.
    - RPM group headings.
    - Configuration records.
    - Missing values.
    - Original extracted text.
    - Source row and cell geometry.

    It does not correct or infer extracted values.
    """

    records = []

    current_model_family = None
    current_rpm = None

    group_headings = []

    rows = table_structure.get("rows", [])

    for row in rows:

        model_text = _get_cell_text(row, 6)

        # 1. Check for a model-family heading.
        detected_family = _detect_model_family(model_text)

        if detected_family is not None:

            current_model_family = detected_family

            group_headings.append({
                "type": "model_family",
                "value": detected_family,
                "row_index": row["row_index"],
                "row_number": row["row_index"] + 1,
            })

            continue

        # 2. Check for an RPM heading.
        detected_rpm = _detect_rpm(model_text)

        if detected_rpm is not None:

            current_rpm = detected_rpm

            group_headings.append({
                "type": "rpm",
                "value": detected_rpm,
                "row_index": row["row_index"],
                "row_number": row["row_index"] + 1,
            })

            continue

        # 3. Skip rows without a model identifier.
        if not model_text:
            continue

        # 4. Extract all seven original cell values.
        cells = _get_row_cells(row)

        raw_values = {}

        for field, column_index in COLUMN_MAPPING.items():

            cell = cells.get(column_index)

            raw_values[field] = (
                cell.get("text", "").strip()
                if cell is not None
                else ""
            )

        # 5. Preserve the source information.
        source = _build_source_metadata(
            table_structure,
            row,
        )

        # 6. Build the configuration record.
        record = {
            "model_family": current_model_family,
            "rpm": current_rpm,
            "model": raw_values["model"],
            "horsepower": raw_values["horsepower"],
            "voltage_phase": raw_values["voltage_phase"],
            "balance": raw_values["balance"],
            "impeller": raw_values["impeller"],
            "terminal_wire": raw_values["terminal_wire"],
            "hazardous_location_wire_cover": (
                raw_values["hazardous_location_wire_cover"]
            ),
            "raw_values": raw_values,
            "source": source,
        }

        records.append(record)

    # 7. Return the parsed table.
    return {
        "table_id": table_structure["table_id"],
        "page_number": table_structure["page_number"],
        "table_index": table_structure["table_index"],
        "record_count": len(records),
        "group_heading_count": len(group_headings),
        "group_headings": group_headings,
        "records": records,
        "metadata": {
            "parser": "grouped_configuration_parser",
            "column_mapping": COLUMN_MAPPING,
            "values_normalized": False,
            "missing_values_inferred": False,
            "source_traceability_preserved": True,
        },
    }
