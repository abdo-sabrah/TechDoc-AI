
import json
from pathlib import Path

from techdoc_ai.retrieval.retrieval_text_builder import (
    RetrievalTextBuilder
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunked_content_corpus.jsonl"
)


def main():
    builder = RetrievalTextBuilder()

    motor_record = None
    parts_record = None

    with CORPUS_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)

            if record.get("content_type") != "structured_record":
                continue

            table_id = record.get("table_id")

            if table_id == "page_8_table_4" and motor_record is None:
                motor_record = record

            if table_id == "page_8_table_1" and parts_record is None:
                parts_record = record

            if motor_record and parts_record:
                break

    print("=" * 70)
    print("BILINGUAL RETRIEVAL TEXT TEST")
    print("=" * 70)

    if motor_record:
        print("\nMOTOR CONFIGURATION")
        print("-" * 70)

        original_content = motor_record["content"]
        retrieval_text = builder.build(motor_record)

        print(retrieval_text)

        assert motor_record["content"] == original_content
        assert "141632031" in retrieval_text
        assert "العضو الساكن" in retrieval_text
        assert "stator" in retrieval_text.lower()

    if parts_record:
        print("\nPARTS LIST")
        print("-" * 70)

        original_content = parts_record["content"]
        retrieval_text = builder.build(parts_record)

        print(retrieval_text)

        assert parts_record["content"] == original_content

    print("\nAll retrieval text tests passed.")


if __name__ == "__main__":
    main()
