
import json
from collections import Counter
from pathlib import Path
from typing import Any


PAGES_PATH = Path("data/metadata/processed_pages.jsonl")
STRUCTURED_PATH = Path(
    "data/processed/unified_structured_documents.json"
)

OUTPUT_DIR = Path("data/processed")
OUTPUT_PATH = OUTPUT_DIR / "unified_content_corpus.jsonl"
REPORT_PATH = OUTPUT_DIR / "unified_content_corpus_report.json"


def load_jsonl(path: Path) -> list[dict]:
    """Load JSONL records."""
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {path}, line {line_number}: {error}"
                )

    return records


def load_structured_records(path: Path) -> list[dict]:
    """Load structured records from the unified JSON file."""
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict) or "records" not in data:
        raise ValueError(
            "Unexpected structured dataset schema: missing 'records'."
        )

    return data["records"]


def build_page_language_lookup(
    page_records: list[dict],
) -> dict[tuple[str, int], str]:
    """Map each document page to its detected language."""
    lookup = {}

    for page in page_records:
        key = (page["filename"], page["page_number"])
        lookup[key] = page.get("language", "unknown")

    return lookup


def format_attribute_value(value: Any) -> str:
    """Convert an attribute value into readable text."""
    if value is None:
        return "null"

    if isinstance(value, dict):
        return "; ".join(
            f"{key}: {format_attribute_value(item)}"
            for key, item in value.items()
        )

    if isinstance(value, list):
        return ", ".join(
            format_attribute_value(item) for item in value
        )

    return str(value)


def build_structured_content(attributes: dict) -> str:
    """
    Create readable searchable text from structured attributes.

    Original values remain preserved in the attributes field.
    """
    parts = []

    for key, value in attributes.items():
        if key == "original_values":
            continue

        if isinstance(value, dict):
            for nested_key, nested_value in value.items():
                parts.append(
                    f"{nested_key}: {format_attribute_value(nested_value)}"
                )
        else:
            parts.append(
                f"{key}: {format_attribute_value(value)}"
            )

    return " | ".join(parts)


def build_page_record(
    page: dict,
) -> dict:
    """Convert a PDF page into a unified content record."""
    filename = page["filename"]
    page_number = page["page_number"]

    return {
        "content_id": f"page::{filename}::p{page_number}",
        "content_type": "page",
        "document": filename,
        "page_number": page_number,
        "table_id": None,
        "language": page.get("language", "unknown"),
        "content": page.get("page_text", ""),
        "attributes": None,
        "source": {
            "filename": filename,
            "source_path": page.get("source_path"),
            "page_number": page_number,
            "extraction_method": page.get("extraction_method"),
        },
        "metadata": {
            "character_count": page.get("character_count", 0),
            "has_text": page.get("has_text", False),
            "arabic_count": page.get("arabic_count", 0),
            "latin_count": page.get("latin_count", 0),
            "arabic_ratio": page.get("arabic_ratio", 0.0),
            "english_ratio": page.get("english_ratio", 0.0),
            "width": page.get("width"),
            "height": page.get("height"),
        },
    }


def build_structured_record(
    record: dict,
    language_lookup: dict,
) -> dict:
    """Convert a structured technical record."""
    filename = record["document"]
    page_number = record["page_number"]

    language = language_lookup.get(
        (filename, page_number),
        "unknown",
    )

    attributes = record.get("attributes", {})

    return {
        "content_id": f"structured::{record['record_id']}",
        "content_type": "structured_record",
        "document": filename,
        "page_number": page_number,
        "table_id": record.get("table_id"),
        "language": language,
        "content": build_structured_content(attributes),
        "attributes": attributes,
        "source": record.get("source", {}),
        "metadata": {
            "record_id": record["record_id"],
            "record_type": record.get("record_type", "unknown"),
        },
        "raw_record": record.get("raw_record"),
    }


def validate_corpus(records: list[dict]) -> dict:
    """Validate basic corpus integrity."""
    content_ids = [
        record["content_id"] for record in records
    ]

    duplicate_ids = [
        content_id
        for content_id, count in Counter(content_ids).items()
        if count > 1
    ]

    missing_content = [
        record["content_id"]
        for record in records
        if not record.get("content", "").strip()
    ]

    missing_source = [
        record["content_id"]
        for record in records
        if not record.get("source")
    ]

    content_types = Counter(
        record["content_type"] for record in records
    )

    languages = Counter(
        record["language"] for record in records
    )

    return {
        "total_records": len(records),
        "content_type_counts": dict(content_types),
        "language_counts": dict(languages),
        "unique_content_ids": len(set(content_ids)) == len(content_ids),
        "duplicate_content_ids": duplicate_ids,
        "missing_content_count": len(missing_content),
        "missing_content_ids": missing_content[:20],
        "missing_source_count": len(missing_source),
        "missing_source_ids": missing_source[:20],
    }


def main():
    print("=" * 70)
    print("UNIFIED CONTENT CORPUS BUILDER")
    print("=" * 70)

    # 1. Load source datasets
    print("\nLoading page content...")
    page_records = load_jsonl(PAGES_PATH)
    print(f"Page records loaded: {len(page_records)}")

    print("\nLoading structured technical records...")
    structured_records = load_structured_records(STRUCTURED_PATH)
    print(f"Structured records loaded: {len(structured_records)}")

    # 2. Build page-language lookup
    language_lookup = build_page_language_lookup(page_records)

    # 3. Convert both sources into unified records
    print("\nBuilding unified records...")

    unified_records = []

    for page in page_records:
        unified_records.append(
            build_page_record(page)
        )

    for record in structured_records:
        unified_records.append(
            build_structured_record(record, language_lookup)
        )

    # 4. Validate
    report = validate_corpus(unified_records)

    # 5. Save JSONL
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for record in unified_records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    # 6. Save validation report
    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # 7. Display summary
    print("\n" + "=" * 70)
    print("CORPUS BUILD SUMMARY")
    print("=" * 70)

    print(f"Total records: {report['total_records']}")

    print("\nContent types:")
    for content_type, count in report["content_type_counts"].items():
        print(f"  {content_type}: {count}")

    print("\nLanguages:")
    for language, count in report["language_counts"].items():
        print(f"  {language}: {count}")

    print("\nIntegrity validation:")
    print(
        "Unique content IDs:",
        report["unique_content_ids"],
    )
    print(
        "Duplicate content IDs:",
        len(report["duplicate_content_ids"]),
    )
    print(
        "Records with empty content:",
        report["missing_content_count"],
    )
    print(
        "Records missing source:",
        report["missing_source_count"],
    )

    print("\nOutput files:")
    print(f"  Corpus: {OUTPUT_PATH}")
    print(f"  Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
