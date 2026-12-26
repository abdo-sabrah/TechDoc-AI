
import copy
import json
from pathlib import Path

from techdoc_ai.retrieval.embedding_model import EmbeddingModel
from techdoc_ai.retrieval.vector_store import FaissVectorStore
from techdoc_ai.retrieval.bm25_retriever import BM25Retriever
from techdoc_ai.retrieval.retrieval_text_builder import RetrievalTextBuilder
from techdoc_ai.retrieval.rrf_fusion import ReciprocalRankFusion


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunked_content_corpus.jsonl"
)

TOP_K = 10

EXPECTED_TABLE = "page_8_table_4"
EXPECTED_HORSEPOWER = 100
EXPECTED_VOLTAGE = 460
EXPECTED_STATOR = "141570031"


QUERIES = {
    "Arabic": (
        "ما رقم الجزء الخاص بالعضو الساكن لمحرك "
        "قدرته 100 حصان ويعمل بجهد 460 فولت؟"
    ),
    "English": (
        "What is the stator part number for a "
        "100 HP motor operating at 460 volts?"
    )
}


def load_structured_records():

    records = []

    with open(CORPUS_PATH, "r", encoding="utf-8") as file:

        for line in file:

            record = json.loads(line)

            if record.get("content_type") == "structured_record":
                records.append(record)

    return records


def is_expected_record(document):

    attributes = document.get("attributes", {})

    return (
        document.get("table_id") == EXPECTED_TABLE
        and attributes.get("horsepower_min") == EXPECTED_HORSEPOWER
        and attributes.get("horsepower_max") == EXPECTED_HORSEPOWER
        and attributes.get("voltage") == EXPECTED_VOLTAGE
        and attributes.get("B1_stator_part_number") == EXPECTED_STATOR
    )


def find_expected_rank(results):

    for rank, result in enumerate(results, start=1):

        document = result.get("document", result)

        if is_expected_record(document):
            return rank

    return None


def print_results(title, results):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    for rank, result in enumerate(results[:5], start=1):

        document = result["document"]
        attributes = document.get("attributes", {})

        if "rrf_score" in result:
            score = result["rrf_score"]
            score_name = "RRF score"
        else:
            score = result["score"]
            score_name = "Retrieval score"

        print(f"\nResult {rank}")
        print(f"{score_name}: {score:.6f}")
        print(f"Document: {document.get('document')}")
        print(f"Page: {document.get('page_number')}")
        print(f"Table: {document.get('table_id')}")
        print(f"Record ID: {document.get('metadata', {}).get('record_id')}")
        print(f"Horsepower: {attributes.get('horsepower_raw')}")
        print(f"Voltage: {attributes.get('voltage')}")
        print(
            "Stator part number: "
            f"{attributes.get('B1_stator_part_number')}"
        )

        if "retriever_ranks" in result:
            print(f"Retriever ranks: {result['retriever_ranks']}")


def main():

    print("=" * 70)
    print("HYBRID RETRIEVAL TEST: FAISS + BM25 + RRF")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Load structured records
    # ---------------------------------------------------------

    print("\n[1] Loading structured records...")

    records = load_structured_records()

    print(f"Structured records loaded: {len(records)}")

    # ---------------------------------------------------------
    # 2. Generate bilingual representations
    # ---------------------------------------------------------

    print("\n[2] Generating bilingual retrieval text...")

    text_builder = RetrievalTextBuilder()

    retrieval_texts = [
        text_builder.build(record)
        for record in records
    ]

    print(f"Generated representations: {len(retrieval_texts)}")

    # ---------------------------------------------------------
    # 3. Build temporary FAISS index
    # ---------------------------------------------------------

    print("\n[3] Building temporary FAISS index...")

    embedding_model = EmbeddingModel()

    dense_documents = []

    for record, retrieval_text in zip(records, retrieval_texts):

        document = copy.deepcopy(record)
        document["content"] = retrieval_text

        dense_documents.append(document)

    faiss_store = FaissVectorStore(embedding_model)
    faiss_store.build(dense_documents)

    print("FAISS index built successfully.")
    print(f"Indexed documents: {len(dense_documents)}")

    # ---------------------------------------------------------
    # 4. Build BM25 index
    # ---------------------------------------------------------

    print("\n[4] Building BM25 index...")

    bm25 = BM25Retriever()

    bm25.build(
        documents=records,
        texts=retrieval_texts
    )

    print("BM25 index built successfully.")
    print(f"Indexed documents: {bm25.get_document_count()}")

    # ---------------------------------------------------------
    # 5. Initialize RRF
    # ---------------------------------------------------------

    print("\n[5] Initializing Reciprocal Rank Fusion...")

    rrf = ReciprocalRankFusion(k=60)

    print("RRF initialized.")
    print("RRF constant k: 60")

    # ---------------------------------------------------------
    # 6. Evaluate Arabic and English queries
    # ---------------------------------------------------------

    evaluation_summary = {}

    for language, query in QUERIES.items():

        print("\n\n" + "#" * 70)
        print(f"{language.upper()} QUERY")
        print("#" * 70)
        print(f"Query: {query}")

        # Dense retrieval
        faiss_results = faiss_store.search(
            query=query,
            top_k=TOP_K
        )

        # Sparse retrieval
        bm25_results = bm25.search(
            query=query,
            top_k=TOP_K
        )

        # Rank fusion
        fused_results = rrf.fuse({
            "faiss": faiss_results,
            "bm25": bm25_results
        })

        # Print individual retrieval results
        print_results("FAISS RESULTS", faiss_results)
        print_results("BM25 RESULTS", bm25_results)
        print_results("RRF FUSED RESULTS", fused_results)

        # Evaluate expected record rank
        faiss_rank = find_expected_rank(faiss_results)
        bm25_rank = find_expected_rank(bm25_results)
        rrf_rank = find_expected_rank(fused_results)

        evaluation_summary[language] = {
            "faiss_rank": faiss_rank,
            "bm25_rank": bm25_rank,
            "rrf_rank": rrf_rank
        }

        print("\n" + "-" * 70)
        print(f"{language.upper()} EVALUATION")
        print("-" * 70)
        print(f"Expected record rank in FAISS: {faiss_rank}")
        print(f"Expected record rank in BM25:  {bm25_rank}")
        print(f"Expected record rank in RRF:   {rrf_rank}")

    # ---------------------------------------------------------
    # 7. Final summary
    # ---------------------------------------------------------

    print("\n\n" + "=" * 70)
    print("HYBRID RETRIEVAL EVALUATION SUMMARY")
    print("=" * 70)

    for language, results in evaluation_summary.items():

        print(f"\n{language}:")

        for retriever, rank in results.items():
            print(f"  {retriever}: {rank}")

    print("\n" + "=" * 70)
    print("HYBRID RETRIEVAL TEST COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
