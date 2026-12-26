
from pathlib import Path

import pymupdf


PDF_PATH = Path(
    "data/raw/arabic/10_pentair_hydromatic_arabic_pump_manual.pdf"
)

PAGES_TO_TEST = [8, 9, 11]
STRATEGIES = ["lines", "text"]


def main():
    with pymupdf.open(PDF_PATH) as pdf:

        for page_number in PAGES_TO_TEST:
            page = pdf[page_number - 1]

            print("\n" + "=" * 80)
            print(f"PAGE {page_number}")
            print("=" * 80)

            for strategy in STRATEGIES:
                try:
                    result = page.find_tables(
                        strategy=strategy
                    )

                    print(f"\nStrategy: {strategy}")
                    print(f"Detected tables: {len(result.tables)}")

                    for index, table in enumerate(
                        result.tables,
                        start=1,
                    ):
                        print(
                            f"Table {index}: "
                            f"{table.row_count} rows × "
                            f"{table.col_count} columns"
                        )

                        print(
                            "Bounding box:",
                            tuple(round(value, 1) for value in table.bbox),
                        )

                except Exception as error:
                    print(
                        f"\nStrategy {strategy} failed: {error}"
                    )


if __name__ == "__main__":
    main()
