
from pathlib import Path

import pymupdf

from techdoc_ai.ingestion.grid_reconstructor import (
    reconstruct_table_grid,
)

from techdoc_ai.ingestion.row_structure_analyzer import (
    analyze_table_rows,
)

from techdoc_ai.ingestion.table_region_detector import (
    extract_axis_aligned_lines,
    detect_candidate_table_regions,
)


PDF_PATH = Path(
    "data/raw/arabic/10_pentair_hydromatic_arabic_pump_manual.pdf"
)

PAGE_NUMBER = 8
REGION_INDEX = 0


def main():

    with pymupdf.open(PDF_PATH) as pdf:

        page = pdf[PAGE_NUMBER - 1]

        candidates = detect_candidate_table_regions(page)
        region = candidates[REGION_INDEX]

        lines = extract_axis_aligned_lines(page)

        grid = reconstruct_table_grid(
            page=page,
            bbox=region["bbox"],
            horizontal_lines=lines["horizontal"],
            vertical_lines=lines["vertical"],
        )

        # Restrict vertical lines to this table.
        x0, y0, x1, y1 = region["bbox"]

        table_vertical_lines = [
            line
            for line in lines["vertical"]
            if (
                x0 <= line["coordinate"] <= x1
                and line["end"] > y0
                and line["start"] < y1
            )
        ]

        results = analyze_table_rows(
            rows=grid["rows"],
            vertical_lines=table_vertical_lines,
        )

        print("=" * 70)
        print("ROW STRUCTURE ANALYSIS")
        print("=" * 70)

        for result in results:

            print(
                f"\nRow {result['row_index'] + 1}: "
                f"Y={result['y0']} to {result['y1']}"
            )

            print(
                "Vertical boundary count:",
                result["boundary_count"],
            )

            print(
                "Boundary positions:",
                [
                    item["x"]
                    for item in result["vertical_boundaries"]
                ],
            )

            for boundary in result["vertical_boundaries"]:

                print(
                    f"  X={boundary['x']}, "
                    f"overlap={boundary['overlap']}"
                )


if __name__ == "__main__":
    main()
