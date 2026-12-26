
import json
from collections import Counter
from pathlib import Path

from techdoc_ai.ingestion.motor_configuration_parser import (
    parse_motor_configuration,
)


INPUT_PATH = Path(
    "data/processed/page8_table_4_structure.json"
)

OUTPUT_PATH = Path(
    "data/processed/page8_motor_configurations.json"
)

EXPECTED_VOLTAGES = {200, 230, 460, 575}
EXPECTED_PHASES = {3}
EXPECTED_RPMS = {870, 1150, 1750}


def validate_records(records):

    errors = []

    # 1. Record count
    if len(records) != 39:
        errors.append(
            f"Expected 39 records, found {len(records)}."
        )

    # 2. Validate electrical values
    for index, record in enumerate(records, start=1):

        if record["voltage"] not in EXPECTED_VOLTAGES:
            errors.append(
                f"Record {index}: unexpected voltage."
            )

        if record["phase"] not in EXPECTED_PHASES:
            errors.append(
                f"Record {index}: unexpected phase."
            )

        if record["rpm"] not in EXPECTED_RPMS:
            errors.append(
                f"Record {index}: unexpected RPM."
            )

    # 3. Check configuration uniqueness
    configuration_keys = [
        (
            record["horsepower_min"],
            record["horsepower_max"],
            record["voltage"],
            record["phase"],
            record["rpm"],
        )
        for record in records
    ]

    if len(configuration_keys) != len(set(configuration_keys)):
        errors.append(
            "Duplicate motor configurations detected."
        )

    # 4. Check missing B2 values
    missing_b2 = sum(
        record["B2_ring_spacer_part_number"] is None
        for record in records
    )

    if missing_b2 != 4:
        errors.append(
            f"Expected 4 missing B2 values, found {missing_b2}."
        )

    # 5. Check source traceability
    for index, record in enumerate(records, start=1):

        source = record.get("source", {})

        if source.get("page_number") != 8:
            errors.append(
                f"Record {index}: incorrect source page."
            )

        if source.get("table_id") != "page_8_table_4":
            errors.append(
                f"Record {index}: incorrect source table."
            )

        if len(source.get("cell_bboxes", [])) != 6:
            errors.append(
                f"Record {index}: missing cell coordinates."
            )

    return errors


def main():

    with INPUT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        table = json.load(file)

    parsed_table = parse_motor_configuration(table)
    records = parsed_table["records"]

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            parsed_table,
            file,
            ensure_ascii=False,
            indent=4,
        )

    errors = validate_records(records)

    print("=" * 65)
    print("MOTOR CONFIGURATION VALIDATION")
    print("=" * 65)

    print(f"Total records: {len(records)}")

    print(
        "Voltage distribution:",
        dict(Counter(r["voltage"] for r in records)),
    )

    print(
        "RPM distribution:",
        dict(Counter(r["rpm"] for r in records)),
    )

    print(
        "Horsepower distribution:",
        dict(Counter(r["horsepower_raw"] for r in records)),
    )

    print(
        "Missing B2 values:",
        sum(
            r["B2_ring_spacer_part_number"] is None
            for r in records
        ),
    )

    print("\nValidation results:")

    if errors:
        for error in errors:
            print("[FAIL]", error)
        raise SystemExit(1)

    print("[PASS] Record count")
    print("[PASS] Voltage values")
    print("[PASS] Phase values")
    print("[PASS] RPM values")
    print("[PASS] Configuration uniqueness")
    print("[PASS] Missing B2 values")
    print("[PASS] Source traceability")

    print("\nAll validation checks passed.")
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
