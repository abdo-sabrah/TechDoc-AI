
from pathlib import Path

import pymupdf


PDF_PATH = Path(
    "data/raw/arabic/10_pentair_hydromatic_arabic_pump_manual.pdf"
)

PAGES_TO_TEST = [8, 9, 11]


def main():
    with pymupdf.open(PDF_PATH) as pdf:

        for page_number in PAGES_TO_TEST:
            page = pdf[page_number - 1]

            print("\n" + "=" * 80)
            print(f"PAGE {page_number}")
            print("=" * 80)

            try:
                tables = page.find_tables()

                print(f"Detected tables: {len(tables.tables)}")

                for table_number, table in enumerate(
                    tables.tables,
                    start=1,
                ):
                    extracted_rows = table.extract()

                    print(
                        f"\nTABLE {table_number} | "
                        f"Rows: {table.row_count} | "
                        f"Columns: {table.col_count}"
                    )

                    print(f"BBox: {table.bbox}")

                    for row in extracted_rows[:8]:
                        print(row)

                    if len(extracted_rows) > 8:
                        print("...")

            except Exception as error:
                print(f"Table detection failed: {error}")


if __name__ == "__main__":
    main()
