
import json
from collections import Counter
from pathlib import Path
from typing import Any


# ============================================================
# 1. CONFIGURATION
# ============================================================

PAGE8_FILE = Path(
    "data/processed/page8_motor_configurations.json"
)

PAGE9_FILE = Path(
    "data/processed/page9_motor_configurations.json"
)

OUTPUT_FILE = Path(
    "data/processed/motor_configuration_validation_report.json"
)

EXPECTED_RPM_VALUES = {870, 1150, 1750}

EXPECTED_RECORD_COUNTS = {
    "page8": 39,
    "page9": 81,
}

EXPECTED_PAGE_TABLE_COUNTS = {
    "page8": {
        "page_8_table_4": 39,
    },
    "page9": {
        "page_9_table_1": 40,
        "page_9_table_2": 41,
    },
}


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def load_json(file_path: Path) -> dict:
    """Load a JSON file."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def is_missing(value: Any) -> bool:
    """Check whether a value is missing."""

    if value is None:
        return True

    if isinstance(value, str):
        return value.strip() in ("", "—", "-", "–")

    return False


def normalize_value(value: Any) -> str:
    """Normalize a value for duplicate comparison."""

    if value is None:
        return ""

    return str(value).strip().casefold()


def get_first_available(
    record: dict,
    possible_keys: list[str]
) -> Any:
    """Return the first available field from a list of aliases."""

    for key in possible_keys:
        if key in record:
            return record[key]

    return None


def find_part_number_key(
    record: dict,
    prefix: str
) -> str | None:
    """
    Find a page 8 B1, B2, B3, or B4 part-number field.

    Supports different descriptive suffixes.
    """

    for key in record:
        normalized = key.lower().replace("-", "_")

        if normalized == prefix.lower():
            return key

        if normalized.startswith(prefix.lower() + "_"):
            return key

    return None


def extract_rpm(record: dict) -> Any:
    """Extract RPM from either page format."""

    return get_first_available(
        record,
        ["rpm", "RPM"]
    )


# ============================================================
# 3. RECORD EXTRACTION
# ============================================================

def extract_page8_records(data: dict) -> list[dict]:
    """Extract page 8 motor configuration records."""

    records = data.get("records", [])

    if not isinstance(records, list):
        raise ValueError(
            "Page 8 JSON does not contain a valid records list."
        )

    return records


def extract_page9_records(data: dict) -> list[dict]:
    """Extract page 9 motor configuration records."""

    records = data.get("records", [])

    if not isinstance(records, list):
        raise ValueError(
            "Page 9 JSON does not contain a valid records list."
        )

    return records


# ============================================================
# 4. DUPLICATE CONFIGURATION CHECK
# ============================================================

def create_page8_duplicate_key(record: dict) -> tuple:
    """
    Build a configuration identity for page 8.

    Uses horsepower, voltage, phase, RPM, and B1-B4
    part numbers when those fields are available.
    """

    part_numbers = []

    for prefix in ["b1", "b2", "b3", "b4"]:
        key = find_part_number_key(record, prefix)

        value = record.get(key) if key else None

        part_numbers.append(normalize_value(value))

    return (
        normalize_value(
            get_first_available(
                record,
                ["horsepower_raw", "horsepower"]
            )
        ),
        normalize_value(record.get("voltage")),
        normalize_value(record.get("phase")),
        normalize_value(extract_rpm(record)),
        *part_numbers,
    )


def create_page9_duplicate_key(record: dict) -> tuple:
    """
    Build a configuration identity for page 9.

    Uses the full model, voltage/phase, horsepower,
    RPM, and component part numbers.
    """

    return (
        normalize_value(record.get("model")),
        normalize_value(record.get("voltage_phase")),
        normalize_value(record.get("horsepower")),
        normalize_value(extract_rpm(record)),
        normalize_value(
            record.get(
                "hazardous_location_wire_cover_part_number"
            )
        ),
        normalize_value(
            record.get("terminal_wire_part_number")
        ),
        normalize_value(
            record.get("impeller_part_number")
        ),
        normalize_value(record.get("balance")),
    )


def find_duplicates(
    records: list[dict],
    key_function
) -> list[dict]:
    """
    Find duplicate configurations.

    Original records are preserved.
    """

    seen = {}
    duplicates = []

    for index, record in enumerate(records):

        key = key_function(record)

        if key in seen:
            duplicates.append({
                "first_record_index": seen[key],
                "duplicate_record_index": index,
                "model": record.get("model"),
                "source": record.get("source"),
            })

        else:
            seen[key] = index

    return duplicates


# ============================================================
# 5. MISSING VALUE CHECK
# ============================================================

def count_missing_values(
    records: list[dict],
    fields: list[str]
) -> dict:
    """Count missing values for selected fields."""

    missing_counts = Counter()

    for record in records:

        for field in fields:

            if is_missing(record.get(field)):
                missing_counts[field] += 1

    return {
        field: missing_counts.get(field, 0)
        for field in fields
    }


def get_page8_fields(records: list[dict]) -> list[str]:
    """Identify page 8 fields to check for missing values."""

    fields = [
        "horsepower_raw",
        "voltage",
        "phase",
        "rpm",
    ]

    if records:
        for prefix in ["b1", "b2", "b3", "b4"]:
            key = find_part_number_key(records[0], prefix)

            if key:
                fields.append(key)

    return fields


def get_page9_fields() -> list[str]:
    """Return page 9 configuration fields."""

    return [
        "hazardous_location_wire_cover_part_number",
        "terminal_wire_part_number",
        "impeller_part_number",
        "balance",
        "voltage_phase",
        "horsepower",
        "model",
        "model_family",
        "rpm",
    ]


# ============================================================
# 6. RPM VALIDATION
# ============================================================

def validate_rpm(
    records: list[dict]
) -> dict:
    """Check RPM values against the expected values."""

    valid_records = 0
    missing_records = 0
    invalid_values = []

    for index, record in enumerate(records):

        value = extract_rpm(record)

        if is_missing(value):
            missing_records += 1
            continue

        try:
            rpm_value = int(value)

        except (ValueError, TypeError):
            invalid_values.append({
                "record_index": index,
                "value": value,
            })
            continue

        if rpm_value in EXPECTED_RPM_VALUES:
            valid_records += 1

        else:
            invalid_values.append({
                "record_index": index,
                "value": value,
            })

    return {
        "valid_records": valid_records,
        "missing_records": missing_records,
        "invalid_values": invalid_values,
        "all_valid": (
            len(invalid_values) == 0
            and missing_records == 0
            and valid_records == len(records)
        ),
    }


# ============================================================
# 7. SOURCE TRACEABILITY VALIDATION
# ============================================================

def validate_source_traceability(
    records: list[dict],
    page_type: str
) -> dict:
    """
    Verify that every record has source metadata.

    Page 8 uses table_row and cell_bboxes.
    Page 9 uses row_index and source_cells.
    """

    missing_source = []
    missing_row_reference = []
    missing_cell_metadata = []

    for index, record in enumerate(records):

        source = record.get("source")

        if not isinstance(source, dict):
            missing_source.append(index)
            continue

        if page_type == "page8":

            row_reference = source.get("table_row")

            cell_metadata = source.get("cell_bboxes")

        else:

            row_reference = source.get("row_index")

            cell_metadata = source.get("source_cells")

        if row_reference is None:
            missing_row_reference.append(index)

        if not cell_metadata:
            missing_cell_metadata.append(index)

    return {
        "total_records": len(records),
        "missing_source": missing_source,
        "missing_row_reference": missing_row_reference,
        "missing_cell_metadata": missing_cell_metadata,
        "all_traceable": (
            len(missing_source) == 0
            and len(missing_row_reference) == 0
            and len(missing_cell_metadata) == 0
        ),
    }


# ============================================================
# 8. PAGE 8 VALIDATION
# ============================================================

def validate_page8(data: dict) -> dict:

    records = extract_page8_records(data)

    expected_count = EXPECTED_RECORD_COUNTS["page8"]

    actual_count = len(records)

    duplicates = find_duplicates(
        records,
        create_page8_duplicate_key
    )

    fields = get_page8_fields(records)

    missing_values = count_missing_values(
        records,
        fields
    )

    rpm_report = validate_rpm(records)

    source_report = validate_source_traceability(
        records,
        "page8"
    )

    count_valid = actual_count == expected_count

    return {
        "document": data.get("document"),
        "page_number": data.get("page_number"),
        "table_id": data.get("table_id"),

        "record_count": {
            "expected": expected_count,
            "actual": actual_count,
            "valid": count_valid,
        },

        "missing_values": missing_values,

        "duplicate_count": len(duplicates),
        "duplicates": duplicates,

        "rpm_validation": rpm_report,

        "source_traceability": source_report,

        "checks": {
            "record_count": count_valid,
            "rpm": rpm_report["all_valid"],
            "source_traceability": source_report["all_traceable"],
        },
    }


# ============================================================
# 9. PAGE 9 VALIDATION
# ============================================================

def validate_page9(data: dict) -> dict:

    records = extract_page9_records(data)

    expected_count = EXPECTED_RECORD_COUNTS["page9"]

    actual_count = len(records)

    duplicates = find_duplicates(
        records,
        create_page9_duplicate_key
    )

    missing_values = count_missing_values(
        records,
        get_page9_fields()
    )

    rpm_report = validate_rpm(records)

    source_report = validate_source_traceability(
        records,
        "page9"
    )

    # Validate individual table counts.

    table_counts = Counter(
        record.get("source", {}).get("table_id")
        for record in records
    )

    expected_tables = EXPECTED_PAGE_TABLE_COUNTS["page9"]

    table_count_report = {}

    for table_id, expected in expected_tables.items():

        actual = table_counts.get(table_id, 0)

        table_count_report[table_id] = {
            "expected": expected,
            "actual": actual,
            "valid": actual == expected,
        }

    table_counts_valid = all(
        item["valid"]
        for item in table_count_report.values()
    )

    count_valid = actual_count == expected_count

    return {
        "document": data.get("document"),
        "page_number": data.get("page_number"),

        "record_count": {
            "expected": expected_count,
            "actual": actual_count,
            "valid": count_valid,
        },

        "table_counts": table_count_report,

        "missing_values": missing_values,

        "duplicate_count": len(duplicates),
        "duplicates": duplicates,

        "rpm_validation": rpm_report,

        "source_traceability": source_report,

        "checks": {
            "record_count": count_valid,
            "table_counts": table_counts_valid,
            "rpm": rpm_report["all_valid"],
            "source_traceability": source_report["all_traceable"],
        },
    }


# ============================================================
# 10. MAIN VALIDATION
# ============================================================

def main():

    print("=" * 65)
    print("MOTOR CONFIGURATION VALIDATOR")
    print("=" * 65)

    # Load extracted data.

    page8_data = load_json(PAGE8_FILE)
    page9_data = load_json(PAGE9_FILE)

    # Validate both pages.

    page8_report = validate_page8(page8_data)
    page9_report = validate_page9(page9_data)

    # Overall status.

    page8_passed = all(
        page8_report["checks"].values()
    )

    page9_passed = all(
        page9_report["checks"].values()
    )

    total_records = (
        page8_report["record_count"]["actual"]
        + page9_report["record_count"]["actual"]
    )

    overall_passed = page8_passed and page9_passed

    output = {
        "validation_summary": {
            "total_records": total_records,
            "expected_records": 120,
            "page8_passed": page8_passed,
            "page9_passed": page9_passed,
            "overall_passed": overall_passed,
        },

        "page8": page8_report,
        "page9": page9_report,
    }

    # Save report.

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=2
        )

    # Print summary.

    print("\nPAGE 8 VALIDATION")
    print("-" * 65)

    print(
        "Records:",
        page8_report["record_count"]["actual"],
        "/",
        page8_report["record_count"]["expected"]
    )

    print(
        "Duplicates:",
        page8_report["duplicate_count"]
    )

    print(
        "RPM valid:",
        page8_report["rpm_validation"]["all_valid"]
    )

    print(
        "Source traceability:",
        page8_report["source_traceability"]["all_traceable"]
    )

    print(
        "Missing values:",
        page8_report["missing_values"]
    )

    print("\nPAGE 9 VALIDATION")
    print("-" * 65)

    print(
        "Records:",
        page9_report["record_count"]["actual"],
        "/",
        page9_report["record_count"]["expected"]
    )

    print(
        "Table counts:",
        page9_report["table_counts"]
    )

    print(
        "Duplicates:",
        page9_report["duplicate_count"]
    )

    print(
        "RPM valid:",
        page9_report["rpm_validation"]["all_valid"]
    )

    print(
        "Source traceability:",
        page9_report["source_traceability"]["all_traceable"]
    )

    print(
        "Missing values:",
        page9_report["missing_values"]
    )

    print("\n" + "=" * 65)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Total records: {total_records} / 120")

    print(f"Page 8 passed: {page8_passed}")
    print(f"Page 9 passed: {page9_passed}")

    print(f"Overall validation passed: {overall_passed}")

    print(f"\nReport saved to: {OUTPUT_FILE}")

    print("=" * 65)


if __name__ == "__main__":
    main()
