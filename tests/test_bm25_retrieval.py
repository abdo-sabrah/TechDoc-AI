
import json
from pathlib import Path

from techdoc_ai.retrieval.bm25_retriever import BM25Retriever
from techdoc_ai.retrieval.retrieval_text_builder import RetrievalTextBuilder


# --------------------------------------------------
# 1. Load structured records
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunked_content_corpus.jsonl"
)

print("=" * 70)
print("BM25 STRUCTURED RETRIEVAL TEST")
print("=" * 70)

print("\n[1] Loading structured records...")

structured_records = []

with open(CORPUS_PATH, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        if record.get("content_type") == "structured_record":
            structured_records.append(record)

print(f"Structured records loaded: {len(structured_records)}")


# --------------------------------------------------
# 2. Identify expected motor configuration
# --------------------------------------------------

expected_record = None

for record in structured_records:
    attributes = record.get("attributes", {})

    if (
        record.get("table_id") == "page_8_table_4"
        and attributes.get("horsepower_min") == 100
        and attributes.get("horsepower_max") == 100
        and attributes.get("voltage") == 460
        and attributes.get("phase") == 3
    ):
        expected_record = record
        break

if expected_record is None:
    raise ValueError("Expected motor configuration was not found.")

expected_attributes = expected_record.get("attributes", {})
expected_stator = expected_attributes.get("B1_stator_part_number")

print("\nDEBUG: Expected record fields")
print("Content ID:", repr(expected_record.get("content_id")))
print("Table ID:", repr(expected_record.get("table_id")))

for key, value in expected_attributes.items():
    print(f"{key}: {repr(value)} ({type(value).__name__})")

print("\nExpected motor configuration:")
print(f"Page: {expected_record.get('page_number')}")
print(f"Table: {expected_record.get('table_id')}")
print(f"Horsepower: {expected_attributes.get('horsepower_raw')}")
print(f"Voltage: {expected_attributes.get('voltage')}")
print(f"Phase: {expected_attributes.get('phase')}")
print(f"Stator part number: {expected_stator}")


# --------------------------------------------------
# 3. Generate bilingual retrieval representations
# --------------------------------------------------

print("\n[2] Generating bilingual retrieval text...")

text_builder = RetrievalTextBuilder()

retrieval_texts = [
    text_builder.build(record)
    for record in structured_records
]

print(f"Generated representations: {len(retrieval_texts)}")


# --------------------------------------------------
# 4. Build BM25 index
# --------------------------------------------------

print("\n[3] Building BM25 index...")

bm25 = BM25Retriever()

bm25.build(
    documents=structured_records,
    texts=retrieval_texts,
)

print(f"Index ready: {bm25.is_built()}")
print(f"Indexed records: {bm25.get_document_count()}")


# --------------------------------------------------
# 5. Evaluate retrieval
# --------------------------------------------------

queries = {
    "Arabic": (
        "ما رقم الجزء الخاص بالعضو الساكن "
        "لمحرك قدرته 100 حصان ويعمل بجهد 460 فولت؟"
    ),
    "English": (
        "What is the stator part number for a "
        "100 HP motor operating at 460 volts?"
    ),
}

evaluation_results = {}

for language, query in queries.items():

    print("\n" + "=" * 70)
    print(f"{language.upper()} QUERY")
    print(f"Query: {query}")
    print("=" * 70)

    results = bm25.search(query, top_k=5)

    expected_rank = None

    for rank, result in enumerate(results, start=1):

        document = result["document"]
        attributes = document.get("attributes", {})

        stator_number = attributes.get(
            "B1_stator_part_number"
        )

        print(f"\nResult {rank}")
        print(f"BM25 score: {result['score']:.4f}")
        print(f"Document: {document.get('document')}")
        print(f"Page: {document.get('page_number')}")
        print(f"Table: {document.get('table_id')}")
        print(f"Horsepower: {attributes.get('horsepower_raw')}")
        print(f"Voltage: {attributes.get('voltage')}")
        print(f"Phase: {attributes.get('phase')}")
        print(f"Stator part number: {stator_number}")

        # Check every retrieved record.
        if (
            document.get("table_id") == "page_8_table_4"
            and attributes.get("horsepower_min") == 100
            and attributes.get("horsepower_max") == 100
            and attributes.get("voltage") == 460
            and attributes.get("phase") == 3
            and stator_number == expected_stator
        ):
            expected_rank = rank

        # Inspect the first retrieved record.
        if rank == 1:
            print("\nDEBUG: First retrieved record fields")
            print("Content ID:", repr(document.get("content_id")))
            print("Table ID:", repr(document.get("table_id")))

            for key, value in attributes.items():
                print(f"{key}: {repr(value)} ({type(value).__name__})")

    evaluation_results[language] = expected_rank

    print("\nExpected record rank:", expected_rank)


# --------------------------------------------------
# 6. Final summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("BM25 EVALUATION SUMMARY")
print("=" * 70)

for language, rank in evaluation_results.items():
    print(f"{language}: Expected record rank = {rank}")

print("\n" + "=" * 70)
print("BM25 RETRIEVAL TEST COMPLETED")
print("=" * 70)
