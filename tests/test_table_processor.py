
import json
from pathlib import Path

from techdoc_ai.ingestion.table_processor import (
    process_table,
)


DATA_DIR = Path("data/processed")


def main():

    print("=" * 75)
    print("AUTOMATIC TABLE PROCESSING PIPELINE")
    print("=" * 75)

    processed_tables = []

    for table_index in range(1, 5):

        input_path = DATA_DIR / (
            f"page8_table_{table_index}_structure.json"
        )

        with input_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            table = json.load(file)

        result = process_table(table)

        processed_tables.append(result)

        print(f"\nTABLE {table_index}")
        print("-" * 60)
        print(
            "Detected type:",
            result["classification"]["table_type"],
        )
        print(
            "Processing status:",
            result["processing_status"],
        )

        if result["parsed_data"]:

            print(
                "Parsed records:",
                result["parsed_data"]["record_count"],
            )

        if result["validation"]:

            checks = result["validation"]["checks"]

            print("Validation checks:", checks)

        else:
            print(
                "Validation: Not yet implemented "
                "as a reusable validator for this type."
            )

    output_path = DATA_DIR / (
        "page8_automatically_processed_tables.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            processed_tables,
            file,
            ensure_ascii=False,
            indent=4,
        )

    successful = sum(
        result["processing_status"] == "processed"
        for result in processed_tables
    )

    print("\n" + "=" * 75)
    print(
        f"SUCCESSFULLY PROCESSED: "
        f"{successful}/{len(processed_tables)}"
    )
    print("Output:", output_path)
    print("=" * 75)

    if successful != 4:
        raise SystemExit(
            "Automatic table processing was incomplete."
        )


if __name__ == "__main__":
    main()
