import json
from pathlib import Path

from techdoc_ai.retrieval.embedding_model import EmbeddingModel
from techdoc_ai.retrieval.vector_store import FaissVectorStore
from techdoc_ai.retrieval.bm25_retriever import BM25Retriever
from techdoc_ai.retrieval.rrf_fusion import ReciprocalRankFusion
from techdoc_ai.retrieval.reranker import Reranker
from techdoc_ai.retrieval.document_retrieval_pipeline import (
    DocumentRetrievalPipeline,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = PROJECT_ROOT / "data" / "processed" / "faiss_index"

QUERY = (
    "What safety precautions should be followed "
    "before performing maintenance on the pump?"
)


def display_results(title, results):
    print(f"\n{'=' * 65}")
    print(title)
    print("=" * 65)

    for rank, item in enumerate(results, start=1):
        document = item.get("document", {})
        metadata = document.get("metadata", {})

        print(f"\nRank: {rank}")
        print(f"Document: {document.get('document')}")
        print(f"Page: {document.get('page_number')}")
        print(f"Chunk: {document.get('chunk_id')}")

        if "rerank_score" in item:
            print(f"Rerank score: {item['rerank_score']:.4f}")

        print(f"Content: {document.get('content', '')[:350]}")


def main():
    print("Loading embedding model...")
    embedding_model = EmbeddingModel(device="cpu")

    print("Loading FAISS index...")
    vector_store = FaissVectorStore(embedding_model)
    vector_store.load_local(INDEX_DIR)

    print("Building BM25...")
    bm25 = BM25Retriever()
    bm25.build(vector_store.documents)

    fusion = ReciprocalRankFusion(k=60)

    print("\nRunning baseline retrieval...")
    baseline_pipeline = DocumentRetrievalPipeline(
        vector_store=vector_store,
        bm25_retriever=bm25,
        fusion=fusion,
    )

    baseline = baseline_pipeline.retrieve(
        query=QUERY,
        top_k=10,
        candidate_limit=50,
    )

    print("\nLoading cross-encoder reranker...")
    reranker = Reranker(device="cpu")

    print("Running reranked retrieval...")
    reranked_pipeline = DocumentRetrievalPipeline(
        vector_store=vector_store,
        bm25_retriever=bm25,
        fusion=fusion,
        reranker=reranker,
    )

    reranked = reranked_pipeline.retrieve(
        query=QUERY,
        top_k=10,
        candidate_limit=50,
    )

    display_results(
        "BASELINE HYBRID RETRIEVAL",
        baseline.get("results", []),
    )

    display_results(
        "HYBRID RETRIEVAL + CROSS-ENCODER RERANKING",
        reranked.get("results", []),
    )

    output_dir = PROJECT_ROOT / "data" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "reranking_comparison.json"

    comparison = {
        "query": QUERY,
        "baseline": baseline.get("results", []),
        "reranked": reranked.get("results", []),
    }

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(
            comparison,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    print(f"\nComparison saved to: {output_file}")


if __name__ == "__main__":
    main()