
from typing import Any


def build_table_structure(
    page_number: int,
    table_index: int,
    grid: dict,
    assigned_cells: list[dict],
) -> dict:
    """
    Build a structured representation of a reconstructed table.

    The function preserves geometric regions and extracted text.
    It does not infer missing values or merged cells.
    """

    expected_cell_count = (
        grid["row_count"] * grid["column_count"]
    )

    if len(assigned_cells) != expected_cell_count:
        raise ValueError(
            "Assigned cell count does not match the grid dimensions."
        )

    rows = []

    for row_index in range(grid["row_count"]):

        row_cells = [
            cell
            for cell in assigned_cells
            if cell["row_index"] == row_index
        ]

        row_cells.sort(
            key=lambda cell: cell["column_index"]
        )

        structured_cells = []

        for cell in row_cells:

            structured_cells.append({
                "row_index": cell["row_index"],
                "column_index": cell["column_index"],
                "bbox": cell["bbox"],
                "text": cell.get("text", "").strip(),
                "words": cell.get("words", []),
                "word_count": cell.get("word_count", 0),
                "contains_extracted_text": bool(
                    cell.get("text", "").strip()
                ),
            })

        rows.append({
            "row_index": row_index,
            "cells": structured_cells,
        })

    populated_regions = sum(
        cell["contains_extracted_text"]
        for row in rows
        for cell in row["cells"]
    )

    return {
        "table_id": f"page_{page_number}_table_{table_index}",
        "page_number": page_number,
        "table_index": table_index,
        "bbox": grid["bbox"],
        "row_count": grid["row_count"],
        "column_count": grid["column_count"],
        "geometric_region_count": expected_cell_count,
        "regions_with_extracted_text": populated_regions,
        "rows": rows,
        "metadata": {
            "structure_method": "vector_line_grid",
            "text_assignment_method": "word_center",
            "merged_cells_detected": False,
            "logical_cell_structure_verified": False,
        },
    }
