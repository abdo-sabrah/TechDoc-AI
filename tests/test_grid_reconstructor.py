
from pathlib import Path

import pymupdf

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

    if not PDF_PATH.exists():
        raise FileNotFoundError(PDF_PATH)

    with pymupdf.open(PDF_PATH) as pdf:

        page = pdf[PAGE_NUMBER - 1]

        candidates = detect_candidate_table_regions(page)

        if REGION_INDEX >= len(candidates):
            raise IndexError(
                f"Region {REGION_INDEX} does not exist. "
                f"Found {len(candidates)} regions."
            )

        region = candidates[REGION_INDEX]

        lines = extract_axis_aligned_lines(page)

        grid = reconstruct_table_grid(
            page=page,
            bbox=region["bbox"],
            horizontal_lines=lines["horizontal"],
            vertical_lines=lines["vertical"],
        )

        print("=" * 65)
        print("TABLE GRID RECONSTRUCTION")
        print("=" * 65)

        print(f"PDF: {PDF_PATH.name}")
        print(f"Page: {PAGE_NUMBER}")
        print(f"Region: {REGION_INDEX}")
        print(f"Bounding box: {grid['bbox']}")

        print("\nGRID DIMENSIONS")
        print("-" * 65)

        print(f"Rows: {grid['row_count']}")
        print(f"Columns: {grid['column_count']}")
        print(f"Cells: {grid['cell_count']}")

        print("\nHORIZONTAL BOUNDARIES")
        print("-" * 65)

        for boundary in grid["horizontal_boundaries"]:
            print(boundary)

        print("\nVERTICAL BOUNDARIES")
        print("-" * 65)

        for boundary in grid["vertical_boundaries"]:
            print(boundary)

        print("\nCELL BOUNDING BOXES")
        print("-" * 65)

        for cell in grid["cells"]:

            print(
                f"Row {cell['row_index'] + 1}, "
                f"Column {cell['column_index'] + 1}: "
                f"{cell['bbox']}"
            )


if __name__ == "__main__":
    main()
