
import json
import re
from pathlib import Path


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

COLUMN_MAP = {
    "hazardous_location_wire_cover_part_number": 0,
    "terminal_wire_part_number": 1,
    "impeller_part_number": 2,
    "balance": 3,
    "voltage_phase": 4,
    "horsepower": 5,
    "model": 6,
}

INPUT_FILES = [
    Path("data/processed/page9_table_1_structure.json"),
    Path("data/processed/page9_table_2_structure.json"),
]

OUTPUT_FILE = Path(
    "data/processed/page9_motor_configurations.json"
)


# --------------------------------------------------
# 2. CELL AND ROW EXTRACTION
# --------------------------------------------------

def get_cell_text(row: dict, column_index: int) -> str:
    cells = row.get("cells", [])

    if column_index >= len(cells):
        return ""

    value = cells[column_index].get("text", "")

    if isinstance(value, str):
        return value.strip()

    return str(value)


def get_row_values(row: dict) -> list[str]:
    return [
        cell.get("text", "").strip()
        for cell in row.get("cells", [])
    ]


def is_empty_row(values: list[str]) -> bool:
    return not any(value.strip() for value in values)


# --------------------------------------------------
# 3. ROW CLASSIFICATION
# --------------------------------------------------

def is_header_row(values: list[str]) -> bool:
    """
    Identify the Arabic column-header row.
    """

    if len(values) < 7:
        return False

    normalized = " ".join(values)

    required_headers = [
        "حصان",
        "الوصف",
        "التوازن",
    ]

    return all(
        header in normalized
        for header in required_headers
    )


def is_model_heading(
    model: str,
    values: list[str]
) -> bool:
    """
    Identify model-family heading rows such as:
    S8LA(X), S12L(X), S4T(X), S8L(X).
    """

    if not model:
        return False

    if not re.fullmatch(r"[A-Za-z0-9]+\(X\)", model):
        return False

    return all(
        not value.strip()
        for index, value in enumerate(values)
        if index != COLUMN_MAP["model"]
    )


def extract_rpm_heading(
    model: str,
    values: list[str]
) -> int | None:
    """
    Extract RPM from Arabic heading rows,
    for example: الدقيقة في دورة 1750.
    """

    if not model:
        return None

    if "دورة" not in model and "الدقيقة" not in model:
        return None

    match = re.search(r"\d+", model)

    if not match:
        return None

    return int(match.group())


def is_configuration_row(values: list[str]) -> bool:
    """
    Identify actual motor configuration rows.

    A valid configuration must have:
    - At least seven columns.
    - A model containing Latin letters and digits.
    - At least one value in the other six columns.

    The model check also permits trailing hyphens,
    such as S8L3000M48-.
    """

    if len(values) < 7:
        return False

    model = values[COLUMN_MAP["model"]].strip()

    if not model:
        return False

    if not re.search(r"[A-Za-z]", model):
        return False

    if not re.search(r"\d", model):
        return False

    if is_model_heading(model, values):
        return False

    if extract_rpm_heading(model, values) is not None:
        return False

    other_values = [
        values[index]
        for index in range(6)
    ]

    return any(value.strip() for value in other_values)


# --------------------------------------------------
# 4. CONFIGURATION RECORD CREATION
# --------------------------------------------------

def parse_configuration_row(
    row: dict,
    table_data: dict,
    current_family: str | None,
    current_rpm: int | None,
) -> dict:

    cells = row["cells"]

    values = {
        field_name: get_cell_text(row, column_index)
        for field_name, column_index in COLUMN_MAP.items()
    }

    source_cells = {
        field_name: {
            "column_index": column_index,
            "bbox": cells[column_index].get("bbox"),
            "raw_text": cells[column_index].get("text", ""),
        }
        for field_name, column_index in COLUMN_MAP.items()
    }

    return {
        **values,

        "model_family": current_family,
        "rpm": current_rpm,

        "source": {
            "page_number": table_data.get("page_number"),
            "table_id": table_data.get("table_id"),
            "table_index": table_data.get("table_index"),
            "row_index": row.get("row_index"),
            "source_cells": source_cells,
        },
    }


# --------------------------------------------------
# 5. TABLE PARSING
# --------------------------------------------------

def parse_table(table_path: Path) -> dict:

    with table_path.open("r", encoding="utf-8") as file:
        table_data = json.load(file)

    records = []

    current_family = None
    current_rpm = None

    heading_counts = {
        "header": 0,
        "model_family": 0,
        "rpm": 0,
        "empty": 0,
        "configuration": 0,
        "unrecognized": 0,
    }

    for row in table_data["rows"]:

        values = get_row_values(row)

        # Empty rows
        if is_empty_row(values):
            heading_counts["empty"] += 1
            continue

        # Column header
        if is_header_row(values):
            heading_counts["header"] += 1
            continue

        model = get_cell_text(
            row,
            COLUMN_MAP["model"]
        )

        # Model-family heading
        if is_model_heading(model, values):
            current_family = model
            heading_counts["model_family"] += 1
            continue

        # RPM heading
        rpm = extract_rpm_heading(model, values)

        if rpm is not None:
            current_rpm = rpm
            heading_counts["rpm"] += 1
            continue

        # Motor configuration
        if is_configuration_row(values):

            record = parse_configuration_row(
                row=row,
                table_data=table_data,
                current_family=current_family,
                current_rpm=current_rpm,
            )

            records.append(record)

            heading_counts["configuration"] += 1
            continue

        # Unrecognized row
        heading_counts["unrecognized"] += 1

        print(
            f"WARNING: Unrecognized row "
            f"{row.get('row_index')} in {table_path}"
        )

    return {
        "table_id": table_data.get("table_id"),
        "source_file": str(table_path),
        "record_count": len(records),
        "heading_counts": heading_counts,
        "records": records,
    }


# --------------------------------------------------
# 6. MAIN PROCESSING
# --------------------------------------------------

def main():

    all_records = []
    table_reports = []

    print("=" * 65)
    print("PAGE 9 MOTOR CONFIGURATION PARSER")
    print("=" * 65)

    for table_path in INPUT_FILES:

        if not table_path.exists():
            raise FileNotFoundError(
                f"Input file not found: {table_path}"
            )

        result = parse_table(table_path)

        all_records.extend(result["records"])

        table_reports.append({
            "table_id": result["table_id"],
            "source_file": result["source_file"],
            "record_count": result["record_count"],
            "heading_counts": result["heading_counts"],
        })

        print(f"\nTable: {result['table_id']}")
        print(f"Records: {result['record_count']}")
        print(f"Headings: {result['heading_counts']}")

    # --------------------------------------------------
    # 7. OUTPUT
    # --------------------------------------------------

    output = {
        "document": (
            "10_pentair_hydromatic_arabic_pump_manual.pdf"
        ),

        "page_number": 9,

        "table_count": len(table_reports),

        "total_records": len(all_records),

        "tables": table_reports,

        "records": all_records,
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=2
        )

    # --------------------------------------------------
    # 8. PROCESSING SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("PROCESSING SUMMARY")
    print("=" * 65)

    print(f"Tables processed: {len(table_reports)}")
    print(f"Total configurations: {len(all_records)}")

    print(f"Output: {OUTPUT_FILE}")

    print("=" * 65)


if __name__ == "__main__":
    main()
