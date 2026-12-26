import json
from pathlib import Path

import pymupdf

from techdoc_ai.ingestion.table_region_detector import (
    detect_candidate_table_regions,
    extract_axis_aligned_lines,
)
from techdoc_ai.ingestion.grid_reconstructor import (
    reconstruct_table_grid,
)
from techdoc_ai.ingestion.cell_text_assigner import (
    assign_words_to_cells,
)
from techdoc_ai.ingestion.table_structure_builder import (
    build_table_structure,
)


PDF_PATH = Path(
    "data/raw/arabic/"
    "10_pentair_hydromatic_arabic_pump_manual.pdf"
)

OUTPUT_DIR = Path("data/processed")

PAGE_NUMBER = 8


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with pymupdf.open(PDF_PATH) as pdf:

        page = pdf[PAGE_NUMBER - 1]

        candidates = detect_candidate_table_regions(
            page
        )

        lines = extract_axis_aligned_lines(page)

        print("=" * 70)
        print("PAGE 8 — TABLE STRUCTURE EXTRACTION")
        print("=" * 70)

        print(f"Detected candidate regions: {len(candidates)}")

        for index, candidate in enumerate(
            candidates,
            start=1,
        ):

            grid = reconstruct_table_grid(
                page=page,
                bbox=candidate["bbox"],
                horizontal_lines=lines["horizontal"],
                vertical_lines=lines["vertical"],
            )

            assigned_cells = assign_words_to_cells(
                page,
                grid["cells"],
            )

            table = build_table_structure(
                page_number=PAGE_NUMBER,
                table_index=index,
                grid=grid,
                assigned_cells=assigned_cells,
            )

            output_path = (
                OUTPUT_DIR
                / f"page8_table_{index}_structure.json"
            )

            with output_path.open(
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    table,
                    file,
                    ensure_ascii=False,
                    indent=4,
                )

            print(f"\nTable {index}")
            print("-" * 40)
            print(f"Rows: {table['row_count']}")
            print(f"Columns: {table['column_count']}")
            print(
                "Geometric regions:",
                table["geometric_region_count"],
            )
            print(
                "Regions with text:",
                table["regions_with_extracted_text"],
            )
            print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()