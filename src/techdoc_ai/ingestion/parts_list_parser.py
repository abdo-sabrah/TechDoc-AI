
from typing import Any


EXPECTED_HEADERS = [
    "الكمية",
    "وصف الجزء",
    "رقم الجزء",
    "الرقم",
]


def parse_parts_list(
    table: dict[str, Any],
) -> dict[str, Any]:
    """
    Convert a four-column reconstructed table into
    structured parts-list records.

    Original text and source coordinates are preserved.
    Blank values are represented as None.
    No missing values are inferred.
    """

    if table["column_count"] != 4:
        raise ValueError(
            "Expected a four-column parts-list table."
        )

    rows = table["rows"]

    if not rows:
        raise ValueError("The table contains no rows.")

    header_cells = sorted(
        rows[0]["cells"],
        key=lambda cell: cell["column_index"],
    )

    actual_headers = [
        cell["text"].strip()
        for cell in header_cells
    ]

    if actual_headers != EXPECTED_HEADERS:
        raise ValueError(
            "Unexpected parts-list headers: "
            f"{actual_headers}"
        )

    records = []

    for row in rows[1:]:

        cells = sorted(
            row["cells"],
            key=lambda cell: cell["column_index"],
        )

        if len(cells) != 4:
            raise ValueError(
                f"Invalid cell count in row "
                f"{row['row_index'] + 1}."
            )

        values = [
            cell["text"].strip()
            for cell in cells
        ]

        quantity_raw, description_raw, part_number_raw, item_number_raw = values

        # Preserve a completely empty geometric row as a record
        # only if it contains some source text.
        if not any(values):
            continue

        record = {
            "quantity": quantity_raw or None,
            "description": description_raw or None,
            "part_number": part_number_raw or None,
            "item_number": item_number_raw or None,

            "original_values": {
                "quantity": quantity_raw,
                "description": description_raw,
                "part_number": part_number_raw,
                "item_number": item_number_raw,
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
        "document_type": "parts_list",
        "page_number": table["page_number"],
        "table_id": table["table_id"],
        "record_count": len(records),
        "records": records,
        "metadata": {
            "source_preserved": True,
            "missing_values_inferred": False,
            "semantic_parsing_method": "header_based",
        },
    }
