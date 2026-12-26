
import json
from pathlib import Path

from techdoc_ai.ingestion.parts_list_validator import (
    validate_parts_list,
)


DATA_DIR = Path("data/processed")


def main():

    print("=" * 70)
    print("PARTS LIST VALIDATION")
    print("=" * 70)

    all_reports = []

    for table_index in range(1, 4):

        path = DATA_DIR / (
            f"page8_parts_table_{table_index}.json"
        )

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            parsed_table = json.load(file)

        report = validate_parts_list(parsed_table)

        all_reports.append(report)

        print(f"\nTABLE {table_index}")
        print("-" * 50)

        print("Records:", report["record_count"])
        print(
            "Missing fields:",
            report["missing_field_counts"],
        )
        print(
            "Duplicate part numbers:",
            report["duplicate_part_numbers"],
        )
        print(
            "Source errors:",
            report["source_errors"],
        )
        print("Checks:", report["checks"])

    output_path = DATA_DIR / (
        "page8_parts_validation_report.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            all_reports,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("\n" + "=" * 70)
    print("Validation report saved:", output_path)
    print("=" * 70)


if __name__ == "__main__":
    main()
