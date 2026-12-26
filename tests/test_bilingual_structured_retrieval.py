
import copy
import json
import time
from pathlib import Path

from techdoc_ai.retrieval.embedding_model import EmbeddingModel
from techdoc_ai.retrieval.vector_store import FaissVectorStore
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


def load_structured_records(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)

            if record.get("content_type") == "structured_record":
                records.append(record)

    return records


def find_expected_motor(records):
    for record in records:
        attributes = record.get("attributes", {})

        if (
            attributes.get("horsepower_min") == 100
            and attributes.get("horsepower_max") == 100
            and attributes.get("voltage") == 460
            and attributes.get("phase") == 3
            and record.get("table_id") == "page_8_table_4"
        ):
            return record

    return None


def main():
    print("=" * 70)
    print("BILINGUAL STRUCTURED RETRIEVAL EXPERIMENT")
    print("=" * 70)

    # 1. Load structured records
    print("\n[1] Loading structured records...")

    records = load_structured_records(CORPUS_PATH)

    print(f"Structured records loaded: {len(records)}")

    # 2. Find the expected motor configuration
    expected_record = find_expected_motor(records)

    if expected_record is None:
        raise ValueError(
            "Expected 100 HP / 460 V motor configuration not found."
        )

    expected_id = expected_record["chunk_id"]

    print("\nExpected motor configuration:")
    print(f"Document: {expected_record.get('document')}")
    print(f"Page: {expected_record.get('page_number')}")
    print(f"Table: {expected_record.get('table_id')}")
    print(f"Stator part number: "
          f"{expected_record['attributes'].get('B1_stator_part_number')}")

    # 3. Generate bilingual retrieval text
    print("\n[2] Generating bilingual retrieval text...")

    builder = RetrievalTextBuilder()

    retrieval_records = []

    for record in records:
        retrieval_record = copy.deepcopy(record)

        # Preserve the original extracted content.
        retrieval_record["original_content"] = record.get("content", "")

        # Use bilingual text for embedding and retrieval.
        retrieval_record["content"] = builder.build(record)

        retrieval_records.append(retrieval_record)

    print(f"Prepared records: {len(retrieval_records)}")

    # 4. Load embedding model
    print("\n[3] Loading embedding model...")

    embedding_model = EmbeddingModel(device="cpu")

    # 5. Build experimental index
    print("\n[4] Building experimental FAISS index...")

    vector_store = FaissVectorStore(embedding_model)

    start_time = time.time()

    indexed_count = vector_store.build(retrieval_records)

    elapsed_time = time.time() - start_time

    print(f"Indexed records: {indexed_count}")
    print(f"Indexing time: {elapsed_time:.2f} seconds")

    # 6. Test Arabic and English queries
    queries = [
        (
            "Arabic",
            "ما رقم الجزء الخاص بالعضو الساكن لمحرك قدرته 100 حصان "
            "ويعمل بجهد 460 فولت؟"
        ),
        (
            "English",
            "What is the stator part number for a 100 HP motor "
            "operating at 460 volts?"
        )
    ]

    print("\n[5] Evaluating bilingual retrieval...")

    for language, query in queries:
        print("\n" + "=" * 70)
        print(f"{language} QUERY")
        print(f"Query: {query}")
        print("=" * 70)

        results = vector_store.search(query, top_k=5)

        expected_rank = None

        for rank, result in enumerate(results, start=1):
            document = result["document"]
            attributes = document.get("attributes", {})

            if document.get("chunk_id") == expected_id:
                expected_rank = rank

            print(f"\nResult {rank}")
            print(f"Similarity: {result['score']:.4f}")
            print(f"Document: {document.get('document')}")
            print(f"Page: {document.get('page_number')}")
            print(f"Table: {document.get('table_id')}")
            print(f"Horsepower: "
                  f"{attributes.get('horsepower_raw')}")
            print(f"Voltage: {attributes.get('voltage')}")
            print(f"Phase: {attributes.get('phase')}")
            print(f"Stator part number: "
                  f"{attributes.get('B1_stator_part_number')}")
            print(f"Original content: "
                  f"{document.get('original_content', '')[:250]}")

        if expected_rank is None:
            print("\nExpected record was NOT found in the top 5.")
        else:
            print(f"\nExpected record rank: {expected_rank}")

    print("\n" + "=" * 70)
    print("BILINGUAL RETRIEVAL EXPERIMENT COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
