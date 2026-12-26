
from collections import Counter
from typing import Any


REQUIRED_SOURCE_FIELDS = {
    "page_number",
    "table_id",
    "table_row",
    "cell_bboxes",
}

PART_FIELDS = (
    "quantity",
    "description",
    "part_number",
    "item_number",
)


def validate_parts_list(
    parsed_table: dict[str, Any],
) -> dict[str, Any]:
    """
    Validate the structural quality of parsed parts-list records.

    This function reports observations only.
    It does not modify records or infer missing values.
    """

    records = parsed_table.get("records", [])

    missing_counts = {
        field: 0
        for field in PART_FIELDS
    }

    records_with_missing_fields = []
    duplicate_part_numbers = []
    source_errors = []

    part_number_counts = Counter()

    for index, record in enumerate(records):

        missing_fields = []

        for field in PART_FIELDS:

            value = record.get(field)

            if value is None or (
                isinstance(value, str) and not value.strip()
            ):
                missing_counts[field] += 1
                missing_fields.append(field)

        if missing_fields:
            records_with_missing_fields.append({
                "record_index": index,
                "table_row": record.get("source", {}).get(
                    "table_row"
                ),
                "missing_fields": missing_fields,
            })

        part_number = record.get("part_number")

        if part_number:
            part_number_counts[part_number] += 1

        source = record.get("source", {})

        missing_source_fields = (
            REQUIRED_SOURCE_FIELDS - set(source)
        )

        if missing_source_fields:
            source_errors.append({
                "record_index": index,
                "missing_source_fields": sorted(
                    missing_source_fields
                ),
            })

        if source.get("page_number") != parsed_table.get(
            "page_number"
        ):
            source_errors.append({
                "record_index": index,
                "issue": "Page number mismatch",
            })

        if source.get("table_id") != parsed_table.get(
            "table_id"
        ):
            source_errors.append({
                "record_index": index,
                "issue": "Table ID mismatch",
            })

        if len(source.get("cell_bboxes", [])) != 4:
            source_errors.append({
                "record_index": index,
                "issue": "Expected four cell bounding boxes",
            })

    for part_number, count in part_number_counts.items():

        if count > 1:
            duplicate_part_numbers.append({
                "part_number": part_number,
                "occurrences": count,
            })

    return {
        "table_id": parsed_table.get("table_id"),
        "page_number": parsed_table.get("page_number"),
        "record_count": len(records),
        "missing_field_counts": missing_counts,
        "records_with_missing_fields": (
            records_with_missing_fields
        ),
        "duplicate_part_numbers": duplicate_part_numbers,
        "source_errors": source_errors,
        "checks": {
            "record_count_matches": (
                len(records) == parsed_table.get("record_count")
            ),
            "all_records_have_source": len(source_errors) == 0,
            "no_duplicate_part_numbers": (
                len(duplicate_part_numbers) == 0
            ),
        },
    }
