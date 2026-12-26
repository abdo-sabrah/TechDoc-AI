
from pathlib import Path

import pymupdf

from techdoc_ai.ingestion.cell_text_assigner import (
    assign_words_to_cells,
)

from techdoc_ai.ingestion.grid_reconstructor import (
    reconstruct_table_grid,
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

        assigned_cells = assign_words_to_cells(
            page=page,
            cells=grid["cells"],
        )

        print("=" * 70)
        print("TABLE TEXT ASSIGNMENT")
        print("=" * 70)

        print(f"Page: {PAGE_NUMBER}")
        print(f"Region: {REGION_INDEX}")
        print(f"Rows: {grid['row_count']}")
        print(f"Columns: {grid['column_count']}")

        for cell in assigned_cells:

            print(
                f"\nRow {cell['row_index'] + 1}, "
                f"Column {cell['column_index'] + 1}"
            )

            print("Text:", cell["text"])
            print("Word count:", cell["word_count"])

            print("Bounding box:", cell["bbox"])


if __name__ == "__main__":
    main()
