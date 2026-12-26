
from typing import Any

from techdoc_ai.ingestion.table_classifier import (
    classify_table,
)
from techdoc_ai.ingestion.parts_list_parser import (
    parse_parts_list,
)
from techdoc_ai.ingestion.parts_list_validator import (
    validate_parts_list,
)
from techdoc_ai.ingestion.motor_configuration_parser import (
    parse_motor_configuration,
)


def process_table(
    table: dict[str, Any],
) -> dict[str, Any]:
    """
    Automatically classify and semantically process
    a reconstructed table.

    Supported types:
        - parts_list
        - motor_configuration

    Unknown table types are returned without parsing.
    """

    classification = classify_table(table)
    table_type = classification["table_type"]

    result = {
        "table_id": table.get("table_id"),
        "page_number": table.get("page_number"),
        "classification": classification,
        "parsed_data": None,
        "validation": None,
        "processing_status": "unsupported",
    }

    if table_type == "parts_list":

        parsed_data = parse_parts_list(table)
        validation = validate_parts_list(parsed_data)

        result.update({
            "parsed_data": parsed_data,
            "validation": validation,
            "processing_status": "processed",
        })

    elif table_type == "motor_configuration":

        parsed_data = parse_motor_configuration(table)

        result.update({
            "parsed_data": parsed_data,
            "processing_status": "processed",
        })

    return result
