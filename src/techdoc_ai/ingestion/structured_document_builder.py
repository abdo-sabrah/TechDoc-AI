
import json
from pathlib import Path
from typing import Any


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_FILES = {
    "parts_list": [
        Path("data/processed/page8_parts_table_1.json"),
        Path("data/processed/page8_parts_table_2.json"),
        Path("data/processed/page8_parts_table_3.json"),
    ],

    "motor_configuration": [
        Path("data/processed/page8_motor_configurations.json"),
        Path("data/processed/page9_motor_configurations.json"),
    ],
}

OUTPUT_FILE = Path(
    "data/processed/unified_structured_documents.json"
)

DOCUMENT_NAME = (
    "10_pentair_hydromatic_arabic_pump_manual.pdf"
)


# ============================================================
# 2. JSON HELPERS
# ============================================================

def load_json(file_path: Path) -> dict:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {file_path}"
        )

    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data: dict, file_path: Path):

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )


def get_document_name(data: dict) -> str:

    return (
        data.get("document")
        or data.get("document_name")
        or DOCUMENT_NAME
    )


def get_records(data: dict) -> list[dict]:

    records = data.get("records", [])

    if not isinstance(records, list):
        raise ValueError(
            "Invalid input: records must be a list."
        )

    return records


# ============================================================
# 3. SOURCE METADATA
# ============================================================

def build_source_metadata(
    record: dict,
    table_data: dict,
    input_file: Path,
) -> dict:
    """
    Preserve original source information.

    Do not invent missing page, row, or cell references.
    """

    source = record.get("source")

    if not isinstance(source, dict):
        source = {}

    return {
        "document": get_document_name(table_data),

        "page_number": (
            source.get("page_number")
            if source.get("page_number") is not None
            else table_data.get("page_number")
        ),

        "table_id": (
            source.get("table_id")
            if source.get("table_id") is not None
            else table_data.get("table_id")
        ),

        "table_index": (
            source.get("table_index")
            if source.get("table_index") is not None
            else table_data.get("table_index")
        ),

        "row_index": source.get("row_index"),

        "table_row": source.get("table_row"),

        "row_number": source.get("row_number"),

        "cell_bboxes": source.get("cell_bboxes"),

        "source_cells": source.get("source_cells"),

        "input_file": str(input_file),
    }


# ============================================================
# 4. STRUCTURED RECORD BUILDER
# ============================================================

def build_structured_record(
    record: dict,
    record_type: str,
    table_data: dict,
    input_file: Path,
    record_index: int,
) -> dict:
    """
    Convert an extracted record into the unified format.

    The original record is preserved in raw_record.
    """

    source = build_source_metadata(
        record=record,
        table_data=table_data,
        input_file=input_file,
    )

    table_id = source.get("table_id") or input_file.stem

    row_reference = (
        source.get("row_index")
        if source.get("row_index") is not None
        else source.get("table_row")
    )

    if row_reference is None:
        row_reference = record_index

    record_id = (
        f"{table_id}_row_{row_reference}"
    )

    # Keep original extracted fields.
    # Exclude source because it is represented separately.
    attributes = {
        key: value
        for key, value in record.items()
        if key != "source"
    }

    return {
        "record_id": record_id,

        "record_type": record_type,

        "document": source["document"],

        "page_number": source["page_number"],

        "table_id": source["table_id"],

        "attributes": attributes,

        "source": source,

        # Preserve the complete original extracted record.
        "raw_record": record,
    }


# ============================================================
# 5. PROCESS ONE INPUT FILE
# ============================================================

def process_input_file(
    input_file: Path,
    record_type: str,
) -> dict:

    table_data = load_json(input_file)

    records = get_records(table_data)

    structured_records = []

    for index, record in enumerate(records):

        structured_record = build_structured_record(
            record=record,
            record_type=record_type,
            table_data=table_data,
            input_file=input_file,
            record_index=index,
        )

        structured_records.append(structured_record)

    return {
        "input_file": str(input_file),

        "record_type": record_type,

        "input_record_count": len(records),

        "records": structured_records,
    }


# ============================================================
# 6. PROCESS ALL INPUT FILES
# ============================================================

def build_unified_dataset() -> dict:

    all_records = []

    file_reports = []

    for record_type, file_paths in INPUT_FILES.items():

        for input_file in file_paths:

            result = process_input_file(
                input_file=input_file,
                record_type=record_type,
            )

            all_records.extend(result["records"])

            file_reports.append({
                "input_file": result["input_file"],
                "record_type": result["record_type"],
                "record_count": result["input_record_count"],
            })

            print(
                f"Processed: {input_file.name} "
                f"| Type: {record_type} "
                f"| Records: {result['input_record_count']}"
            )

    # Count records by type.

    type_counts = {}

    for record in all_records:

        record_type = record["record_type"]

        type_counts[record_type] = (
            type_counts.get(record_type, 0) + 1
        )

    output = {
        "document": DOCUMENT_NAME,

        "dataset_name": "Pentair Structured Technical Data",

        "schema_version": "1.0",

        "total_records": len(all_records),

        "record_type_counts": type_counts,

        "input_file_count": len(file_reports),

        "input_files": file_reports,

        "records": all_records,
    }

    return output


# ============================================================
# 7. BASIC INTEGRITY CHECKS
# ============================================================

def validate_unified_dataset(data: dict) -> dict:

    records = data["records"]

    record_ids = [
        record["record_id"]
        for record in records
    ]

    duplicate_ids = sorted({
        record_id
        for record_id in record_ids
        if record_ids.count(record_id) > 1
    })

    missing_source = []

    for record in records:

        source = record.get("source", {})

        if (
            source.get("page_number") is None
            or source.get("table_id") is None
        ):
            missing_source.append(
                record["record_id"]
            )

    return {
        "total_records": len(records),

        "unique_record_ids": len(set(record_ids)),

        "duplicate_record_ids": duplicate_ids,

        "missing_source_references": missing_source,

        "record_ids_unique": (
            len(record_ids) == len(set(record_ids))
        ),

        "source_references_present": (
            len(missing_source) == 0
        ),
    }


# ============================================================
# 8. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("UNIFIED STRUCTURED DOCUMENT BUILDER")
    print("=" * 65)

    # Build unified dataset.

    unified_data = build_unified_dataset()

    # Validate basic integrity.

    validation = validate_unified_dataset(
        unified_data
    )

    unified_data["integrity_validation"] = validation

    # Save output.

    save_json(
        unified_data,
        OUTPUT_FILE
    )

    # Print summary.

    print("\n" + "=" * 65)
    print("BUILD SUMMARY")
    print("=" * 65)

    print(
        f"Total records: {unified_data['total_records']}"
    )

    print(
        f"Input files: {unified_data['input_file_count']}"
    )

    print("\nRecord types:")

    for record_type, count in (
        unified_data["record_type_counts"].items()
    ):
        print(f"  {record_type}: {count}")

    print("\nIntegrity validation:")

    print(
        "Unique record IDs:",
        validation["record_ids_unique"]
    )

    print(
        "Source references present:",
        validation["source_references_present"]
    )

    print(
        "Duplicate IDs:",
        len(validation["duplicate_record_ids"])
    )

    print(
        "Missing source references:",
        len(validation["missing_source_references"])
    )

    print("\nOutput:")
    print(OUTPUT_FILE)

    print("=" * 65)


if __name__ == "__main__":
    main()
