
import re
from typing import Any


MISSING_VALUES = {"", "—", "-", "–", "N/A", "n/a"}


def parse_motor_configuration(
    table: dict[str, Any],
) -> dict[str, Any]:
    """
    Convert the geometrically reconstructed motor table
    into structured configuration records.

    Original cell text and source references are preserved.
    No missing part numbers are inferred.
    """

    if table["column_count"] != 6:
        raise ValueError(
            "Expected a six-column motor configuration table."
        )

    records = []

    for row in table["rows"]:

        # The first row contains the table headings.
        if row["row_index"] == 0:
            continue

        cells = sorted(
            row["cells"],
            key=lambda cell: cell["column_index"],
        )

        if len(cells) != 6:
            raise ValueError(
                f"Row {row['row_index'] + 1} "
                "does not contain six cells."
            )

        values = [
            cell["text"].strip()
            for cell in cells
        ]

        (
            b4_raw,
            b3_raw,
            b2_raw,
            b1_raw,
            electrical_raw,
            horsepower_raw,
        ) = values

        # Parse voltage, phase, and RPM.
        electrical_match = re.fullmatch(
            r"\s*(\d+)\s*/\s*(\d+)\s*/\s*(\d+)\s*",
            electrical_raw,
        )

        if not electrical_match:
            raise ValueError(
                f"Invalid electrical configuration "
                f"at table row {row['row_index'] + 1}: "
                f"{electrical_raw!r}"
            )

        voltage = int(electrical_match.group(1))
        phase = int(electrical_match.group(2))
        rpm = int(electrical_match.group(3))

        # Parse horsepower while preserving its original notation.
        horsepower_match = re.fullmatch(
            r"\s*(\d+)\s*[–—-]\s*(\d+)\s*",
            horsepower_raw,
        )

        if horsepower_match:
            hp_first = int(horsepower_match.group(1))
            hp_second = int(horsepower_match.group(2))

            horsepower_min = min(hp_first, hp_second)
            horsepower_max = max(hp_first, hp_second)

            horsepower_type = "range"

        elif re.fullmatch(r"\s*\d+\s*", horsepower_raw):

            horsepower_value = int(horsepower_raw)

            horsepower_min = horsepower_value
            horsepower_max = horsepower_value

            horsepower_type = "single_value"

        else:
            raise ValueError(
                f"Invalid horsepower value "
                f"at table row {row['row_index'] + 1}: "
                f"{horsepower_raw!r}"
            )

        def clean_part_number(value: str):
            if value in MISSING_VALUES:
                return None
            return value

        record = {
            "horsepower_raw": horsepower_raw,
            "horsepower_min": horsepower_min,
            "horsepower_max": horsepower_max,
            "horsepower_type": horsepower_type,

            "voltage": voltage,
            "phase": phase,
            "rpm": rpm,

            "B1_stator_part_number": clean_part_number(
                b1_raw
            ),
            "B2_ring_spacer_part_number": clean_part_number(
                b2_raw
            ),
            "B3_terminal_box_part_number": clean_part_number(
                b3_raw
            ),
            "B4_rotor_shaft_part_number": clean_part_number(
                b4_raw
            ),

            "original_values": {
                "B4": b4_raw,
                "B3": b3_raw,
                "B2": b2_raw,
                "B1": b1_raw,
                "electrical_configuration": electrical_raw,
                "horsepower": horsepower_raw,
            },

            "source": {
                "page_number": table["page_number"],
                "table_id": table["table_id"],
                "table_row": row["row_index"] + 1,
                "cell_bboxes": [
                    cell["bbox"]
                    for cell in cells
                ],
            },
        }

        records.append(record)

    return {
        "document_type": "motor_configuration_table",
        "page_number": table["page_number"],
        "table_id": table["table_id"],
        "record_count": len(records),
        "records": records,
        "metadata": {
            "source_preserved": True,
            "missing_values_inferred": False,
            "semantic_parsing_method": "rule_based",
        },
    }
