
from pathlib import Path
import json

import pymupdf

from techdoc_ai.ingestion.table_region_detector import (
    extract_axis_aligned_lines,
    detect_candidate_table_regions,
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
    "data/raw/arabic/10_pentair_hydromatic_arabic_pump_manual.pdf"
)

OUTPUT_DIR = Path("data/processed")


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with pymupdf.open(PDF_PATH) as pdf:

        page = pdf[8]

        lines = extract_axis_aligned_lines(page)

        candidates = detect_candidate_table_regions(page)

        # Page 9 configuration tables.
        # Candidate indices are zero-based.
        selected_regions = [0, 1]

        results = []

        for table_index, region_index in enumerate(
            selected_regions,
            start=1,
        ):

            candidate = candidates[region_index]
            bbox = candidate["bbox"]

            horizontal = candidate["horizontal_coordinates"]
            vertical = candidate["vertical_coordinates"]

            grid = reconstruct_table_grid(
                page=page,
                bbox=bbox,
                horizontal_lines=lines["horizontal"],
                vertical_lines=lines["vertical"],
                horizontal_boundaries=horizontal,
                vertical_boundaries=vertical,
            )

            assigned_cells = assign_words_to_cells(
                page,
                grid,
            )

            structure = build_table_structure(
                page_number=9,
                table_index=table_index,
                grid=grid,
                assigned_cells=assigned_cells,
            )

            output_path = (
                OUTPUT_DIR
                / f"page9_table_{table_index}_structure.json"
            )

            with output_path.open(
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    structure,
                    file,
                    ensure_ascii=False,
                    indent=2,
                )

            print("\n" + "=" * 60)
            print(f"TABLE {table_index}")
            print("=" * 60)

            print("Bounding box:", bbox)
            print("Rows:", grid["row_count"])
            print("Columns:", grid["column_count"])
            print("Cells:", grid["cell_count"])

            print(
                "Populated cells:",
                structure["regions_with_extracted_text"],
            )

            print("Saved:", output_path)

            results.append(structure)

        print("\nPROCESSING SUMMARY")
        print("Tables processed:", len(results))

        for result in results:
            print(
                result["table_id"],
                result["row_count"],
                "rows",
                result["column_count"],
                "columns",
            )


if __name__ == "__main__":
    main()
