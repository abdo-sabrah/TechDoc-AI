
from pathlib import Path

from techdoc_ai.ingestion.table_region_detector import (
    inspect_table_regions,
)


PDF_PATH = Path(
    "data/raw/arabic/10_pentair_hydromatic_arabic_pump_manual.pdf"
)


def main():
    inspect_table_regions(
        file_path=PDF_PATH,
        page_numbers=[8, 9, 11],
    )


if __name__ == "__main__":
    main()
