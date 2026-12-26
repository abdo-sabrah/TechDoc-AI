
def analyze_row_boundaries(
    row: dict,
    vertical_lines: list[dict],
    tolerance: float = 1.5,
) -> dict:
    """
    Analyze which vertical boundaries cross a specific row.

    A vertical boundary is considered present when its line
    overlaps the row's vertical interval.
    """

    y0 = row["y0"]
    y1 = row["y1"]

    boundaries = []

    for line in vertical_lines:

        line_y0 = line["start"]
        line_y1 = line["end"]
        x = line["coordinate"]

        overlap = (
            min(y1, line_y1) - max(y0, line_y0)
        )

        if overlap > tolerance:

            boundaries.append({
                "x": round(x, 2),
                "overlap": round(overlap, 2),
                "line_start": round(line_y0, 2),
                "line_end": round(line_y1, 2),
            })

    boundaries.sort(key=lambda item: item["x"])

    return {
        "row_index": row["row_index"],
        "y0": y0,
        "y1": y1,
        "vertical_boundaries": boundaries,
        "boundary_count": len(boundaries),
    }


def analyze_table_rows(
    rows: list[dict],
    vertical_lines: list[dict],
    tolerance: float = 1.5,
) -> list[dict]:
    """
    Analyze vertical boundary continuity across all rows.
    """

    results = []

    for row in rows:

        result = analyze_row_boundaries(
            row=row,
            vertical_lines=vertical_lines,
            tolerance=tolerance,
        )

        results.append(result)

    return results
