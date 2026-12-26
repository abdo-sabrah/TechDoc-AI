
import json
from collections import Counter
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


INPUT_PATH = Path(
    "data/processed/unified_content_corpus.jsonl"
)

OUTPUT_DIR = Path("data/processed")
OUTPUT_PATH = OUTPUT_DIR / "chunked_content_corpus.jsonl"
REPORT_PATH = OUTPUT_DIR / "chunking_report.json"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def load_corpus(path: Path) -> list[dict]:
    """Load the unified content corpus."""
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                )

    return records


def create_splitter() -> RecursiveCharacterTextSplitter:
    """Create a multilingual-friendly recursive text splitter."""
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            ". ",
            "؟ ",
            "! ",
            "؛ ",
            "، ",
            " ",
            "",
        ],
        add_start_index=True,
        strip_whitespace=True,
    )


def build_page_chunks(
    record: dict,
    splitter: RecursiveCharacterTextSplitter,
) -> list[dict]:
    """Split a page into smaller text chunks."""
    content = record.get("content", "")

    if not content.strip():
        return []

    source_metadata = {
        "content_id": record["content_id"],
        "document": record["document"],
        "page_number": record["page_number"],
        "language": record["language"],
        "table_id": record.get("table_id"),
    }

    documents = splitter.create_documents(
        texts=[content],
        metadatas=[source_metadata],
    )

    chunks = []

    for index, document in enumerate(documents):
        start_index = document.metadata.get("start_index")

        chunks.append({
            "chunk_id": (
                f"{record['content_id']}::chunk_{index:04d}"
            ),
            "content_type": "page_chunk",
            "document": record["document"],
            "page_number": record["page_number"],
            "table_id": None,
            "language": record["language"],
            "content": document.page_content,
            "source": record["source"],
            "attributes": None,
            "metadata": {
                **record.get("metadata", {}),
                "parent_content_id": record["content_id"],
                "chunk_index": index,
                "chunk_start_index": start_index,
                "chunk_size": len(document.page_content),
                "chunking_method": "recursive_character",
            },
        })

    return chunks


def preserve_structured_record(record: dict) -> dict:
    """Keep a structured technical record as one atomic unit."""
    return {
        "chunk_id": f"{record['content_id']}::atomic",
        "content_type": "structured_record",
        "document": record["document"],
        "page_number": record["page_number"],
        "table_id": record.get("table_id"),
        "language": record["language"],
        "content": record["content"],
        "source": record["source"],
        "attributes": record.get("attributes"),
        "metadata": {
            **record.get("metadata", {}),
            "parent_content_id": record["content_id"],
            "chunk_index": 0,
            "chunk_size": len(record["content"]),
            "chunking_method": "atomic",
        },
        "raw_record": record.get("raw_record"),
    }


def validate_chunks(chunks: list[dict]) -> dict:
    """Run basic chunk integrity checks."""
    chunk_ids = [
        chunk["chunk_id"] for chunk in chunks
    ]

    empty_chunks = [
        chunk["chunk_id"]
        for chunk in chunks
        if not chunk.get("content", "").strip()
    ]

    missing_sources = [
        chunk["chunk_id"]
        for chunk in chunks
        if not chunk.get("source")
    ]

    content_types = Counter(
        chunk["content_type"] for chunk in chunks
    )

    languages = Counter(
        chunk["language"] for chunk in chunks
    )

    chunk_lengths = [
        len(chunk["content"]) for chunk in chunks
    ]

    return {
        "total_chunks": len(chunks),
        "content_type_counts": dict(content_types),
        "language_counts": dict(languages),
        "unique_chunk_ids": len(set(chunk_ids)) == len(chunk_ids),
        "duplicate_chunk_ids": len(chunk_ids) - len(set(chunk_ids)),
        "empty_chunks": len(empty_chunks),
        "missing_sources": len(missing_sources),
        "minimum_chunk_length": min(chunk_lengths, default=0),
        "maximum_chunk_length": max(chunk_lengths, default=0),
        "average_chunk_length": (
            round(sum(chunk_lengths) / len(chunk_lengths), 2)
            if chunk_lengths else 0
        ),
    }


def main():
    print("=" * 70)
    print("CONTENT CHUNKING PROCESSOR")
    print("=" * 70)

    # 1. Load unified corpus
    records = load_corpus(INPUT_PATH)
    print(f"\nLoaded records: {len(records)}")

    # 2. Create splitter
    splitter = create_splitter()

    # 3. Process records
    chunks = []

    page_count = 0
    structured_count = 0
    skipped_empty_pages = 0

    for record in records:

        if record["content_type"] == "page":
            if not record.get("content", "").strip():
                skipped_empty_pages += 1
                continue

            page_chunks = build_page_chunks(record, splitter)
            chunks.extend(page_chunks)
            page_count += 1

        elif record["content_type"] == "structured_record":
            chunks.append(
                preserve_structured_record(record)
            )
            structured_count += 1

    # 4. Validate
    report = validate_chunks(chunks)

    report["input_record_count"] = len(records)
    report["processed_pages"] = page_count
    report["preserved_structured_records"] = structured_count
    report["skipped_empty_pages"] = skipped_empty_pages
    report["chunk_size_setting"] = CHUNK_SIZE
    report["chunk_overlap_setting"] = CHUNK_OVERLAP

    # 5. Save chunked corpus
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    # 6. Save report
    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # 7. Display summary
    print("\n" + "=" * 70)
    print("CHUNKING SUMMARY")
    print("=" * 70)

    print(f"Input records: {len(records)}")
    print(f"Processed pages: {page_count}")
    print(f"Structured records preserved: {structured_count}")
    print(f"Empty pages skipped: {skipped_empty_pages}")

    print(f"\nTotal output chunks: {report['total_chunks']}")

    print("\nChunk types:")
    for content_type, count in report["content_type_counts"].items():
        print(f"  {content_type}: {count}")

    print("\nChunk lengths:")
    print(f"  Minimum: {report['minimum_chunk_length']}")
    print(f"  Maximum: {report['maximum_chunk_length']}")
    print(f"  Average: {report['average_chunk_length']}")

    print("\nIntegrity:")
    print(f"  Unique IDs: {report['unique_chunk_ids']}")
    print(f"  Duplicate IDs: {report['duplicate_chunk_ids']}")
    print(f"  Empty chunks: {report['empty_chunks']}")
    print(f"  Missing sources: {report['missing_sources']}")

    print("\nOutput files:")
    print(f"  Corpus: {OUTPUT_PATH}")
    print(f"  Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
