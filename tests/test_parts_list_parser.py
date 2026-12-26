
import json
from pathlib import Path

from techdoc_ai.ingestion.parts_list_parser import (
    parse_parts_list,
)


DATA_DIR = Path("data/processed")


def main():

    total_records = 0

    print("=" * 70)
    print("PARTS LIST SEMANTIC PARSING")
    print("=" * 70)

    for table_index in range(1, 4):

        input_path = DATA_DIR / (
            f"page8_table_{table_index}_structure.json"
        )

        with input_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            table = json.load(file)

        parsed = parse_parts_list(table)

        output_path = DATA_DIR / (
            f"page8_parts_table_{table_index}.json"
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                parsed,
                file,
                ensure_ascii=False,
                indent=4,
            )

        records = parsed["records"]

        missing_values = {
            field: sum(
                record[field] is None
                for record in records
            )
            for field in (
                "quantity",
                "description",
                "part_number",
                "item_number",
            )
        }

        print(f"\nTABLE {table_index}")
        print("-" * 50)
        print("Records:", len(records))
        print("Missing values:", missing_values)
        print("Saved:", output_path)

        print("\nFirst record:")
        print(
            json.dumps(
                records[0],
                ensure_ascii=False,
                indent=4,
            )
        )

        total_records += len(records)

    print("\n" + "=" * 70)
    print("TOTAL PARTS-LIST RECORDS:", total_records)
    print("=" * 70)

    if total_records != 39:
        raise SystemExit(
            "Validation failed: expected 39 records."
        )

    print("Basic record-count validation passed.")


if __name__ == "__main__":
    main()
