
from typing import Any


def reconstruct_table_grid(
    page: Any,
    bbox: tuple[float, float, float, float],
    horizontal_lines: list[dict],
    vertical_lines: list[dict],
    horizontal_boundaries: list[float] | None = None,
    vertical_boundaries: list[float] | None = None,
) -> dict:
    """
    Reconstruct a preliminary rectangular table grid.

    Explicit boundaries can be supplied when the caller has
    already inspected and selected the correct vector lines.

    A small tolerance is allowed for floating-point coordinate
    differences. Boundaries are never silently removed or clipped.

    This function does not infer merged cells.
    """

    x0, y0, x1, y1 = bbox
    tolerance = 1.0

    # --------------------------------------------------
    # 1. Collect horizontal boundaries
    # --------------------------------------------------

    if horizontal_boundaries is None:

        region_horizontal = [
            line
            for line in horizontal_lines
            if (
                x0 - tolerance <= line["start"]
                and line["end"] <= x1 + tolerance
                and y0 - tolerance <= line["coordinate"] <= y1 + tolerance
            )
        ]

        horizontal_boundaries = sorted({
            round(line["coordinate"], 2)
            for line in region_horizontal
        })

    else:
        horizontal_boundaries = sorted({
            round(float(value), 2)
            for value in horizontal_boundaries
        })

    # --------------------------------------------------
    # 2. Collect vertical boundaries
    # --------------------------------------------------

    if vertical_boundaries is None:

        region_vertical = [
            line
            for line in vertical_lines
            if (
                y0 - tolerance <= line["start"]
                and line["end"] <= y1 + tolerance
                and x0 - tolerance <= line["coordinate"] <= x1 + tolerance
            )
        ]

        vertical_boundaries = sorted({
            round(line["coordinate"], 2)
            for line in region_vertical
        })

    else:
        vertical_boundaries = sorted({
            round(float(value), 2)
            for value in vertical_boundaries
        })

    # --------------------------------------------------
    # 3. Validate boundary counts
    # --------------------------------------------------

    if len(horizontal_boundaries) < 2:
        raise ValueError(
            f"Not enough horizontal boundaries: "
            f"{len(horizontal_boundaries)}"
        )

    if len(vertical_boundaries) < 2:
        raise ValueError(
            f"Not enough vertical boundaries: "
            f"{len(vertical_boundaries)}"
        )

    # --------------------------------------------------
    # 4. Validate coordinates
    # --------------------------------------------------

    outside_horizontal = [
        value
        for value in horizontal_boundaries
        if value < y0 - tolerance or value > y1 + tolerance
    ]

    outside_vertical = [
        value
        for value in vertical_boundaries
        if value < x0 - tolerance or value > x1 + tolerance
    ]

    if outside_horizontal or outside_vertical:

        raise ValueError(
            "Grid boundaries fall outside the candidate bbox.\n"
            f"Candidate bbox: {bbox}\n"
            f"Horizontal boundaries outside bbox: {outside_horizontal}\n"
            f"Vertical boundaries outside bbox: {outside_vertical}"
        )

    # --------------------------------------------------
    # 5. Reconstruct rows
    # --------------------------------------------------

    rows = [
        {
            "row_index": index,
            "y0": horizontal_boundaries[index],
            "y1": horizontal_boundaries[index + 1],
        }
        for index in range(len(horizontal_boundaries) - 1)
    ]

    # --------------------------------------------------
    # 6. Reconstruct columns
    # --------------------------------------------------

    columns = [
        {
            "column_index": index,
            "x0": vertical_boundaries[index],
            "x1": vertical_boundaries[index + 1],
        }
        for index in range(len(vertical_boundaries) - 1)
    ]

    # --------------------------------------------------
    # 7. Construct cells
    # --------------------------------------------------

    cells = []

    for row in rows:
        for column in columns:

            cells.append({
                "row_index": row["row_index"],
                "column_index": column["column_index"],
                "bbox": (
                    column["x0"],
                    row["y0"],
                    column["x1"],
                    row["y1"],
                ),
            })

    # --------------------------------------------------
    # 8. Return reconstructed grid
    # --------------------------------------------------

    return {
        "bbox": bbox,
        "horizontal_boundaries": horizontal_boundaries,
        "vertical_boundaries": vertical_boundaries,
        "rows": rows,
        "columns": columns,
        "cells": cells,
        "row_count": len(rows),
        "column_count": len(columns),
        "cell_count": len(cells),
    }
