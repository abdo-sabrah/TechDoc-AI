
import json
from pathlib import Path
import time

from techdoc_ai.rag.document_answer_generator import (
    DocumentAnswerGenerator,
)
from techdoc_ai.llm.local_llm import get_llm
from techdoc_ai.retrieval.embedding_model import EmbeddingModel
from techdoc_ai.retrieval.vector_store import FaissVectorStore
from techdoc_ai.retrieval.bm25_retriever import BM25Retriever
from techdoc_ai.retrieval.rrf_fusion import ReciprocalRankFusion
from techdoc_ai.retrieval.structured_constraint_matcher import (
    StructuredConstraintMatcher,
)
from techdoc_ai.retrieval.hybrid_retrieval_pipeline import (
    HybridRetrievalPipeline,
)
from techdoc_ai.retrieval.document_retrieval_pipeline import (
    DocumentRetrievalPipeline,
)
from techdoc_ai.rag.document_evidence_builder import (
    DocumentEvidenceBuilder,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = PROJECT_ROOT / "data" / "processed" / "faiss_index"


def main():
    print("\n" + "=" * 60)
    print("TECHDOC AI - DOCUMENT QA DIAGNOSTIC TEST")
    print("=" * 60)

    # 1. Load the embedding model.
    print("\n[1/5] Loading embedding model...")
    embedding_model = EmbeddingModel(device="cpu")

    # 2. Load the existing FAISS index.
    print("\n[2/5] Loading saved FAISS index...")
    vector_store = FaissVectorStore(embedding_model)
    vector_store.load_local(INDEX_DIR)

    print(f"Loaded documents: {len(vector_store.documents)}")

    # 3. Build BM25 using the existing document corpus.
    print("\n[3/5] Building BM25 index...")
    bm25_retriever = BM25Retriever()
    bm25_retriever.build(vector_store.documents)

    # 4. Initialize retrieval and evidence components.
    print("\n[4/5] Initializing retrieval components...")

    fusion = ReciprocalRankFusion(k=60)

    # Preserve the hybrid retrieval initialization and its validation.
    retrieval_pipeline = HybridRetrievalPipeline(
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
        fusion=fusion,
        constraint_matcher=StructuredConstraintMatcher(),
    )

    document_retrieval = DocumentRetrievalPipeline(
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
        fusion=fusion,
    )

    evidence_builder = DocumentEvidenceBuilder()

    # 5. Retrieve evidence without invoking the LLM.
    query = (
        "What safety precautions should be followed "
        "before performing maintenance on the pump?"
    )

    print("\n[5/5] Retrieving document evidence...")
    print(f"\nQuestion: {query}")

    retrieval_result = document_retrieval.retrieve(
        query=query,
        top_k=10,
        candidate_limit=50,
    )

    evidence_package = evidence_builder.build(retrieval_result)
    evidence = evidence_package.get("evidence", [])
    print("\n" + "=" * 60)
    print("REAL QWEN GENERATION TEST")
    print("=" * 60)

    llm = get_llm()
    answer_generator = DocumentAnswerGenerator(llm=llm)

    start_time = time.perf_counter()

    generation_result = answer_generator.generate(
        question=query,
        evidence_package=evidence_package,
    )

    elapsed_time = time.perf_counter() - start_time

    print("\n" + "=" * 60)
    print("GENERATED ANSWER")
    print("=" * 60)

    print(generation_result["answer"])
    print(f"\nGeneration time: {elapsed_time:.2f} seconds")
    print(f"Prompt evidence count: {len(evidence_package['evidence'])}")

    # Evidence diagnostics.
    print("\n" + "=" * 60)
    print("RETRIEVED EVIDENCE DIAGNOSTICS")
    print("=" * 60)

    print(f"Evidence count: {len(evidence)}")

    total_chars = 0
    evidence_details = []

    for i, item in enumerate(evidence, start=1):
        content = item.get("content", "")
        content_length = len(content)
        total_chars += content_length

        details = {
            "evidence_number": i,
            "document": item.get("document"),
            "page_number": item.get("page_number"),
            "chunk_id": item.get("chunk_id"),
            "characters": content_length,
        }

        evidence_details.append(details)

        print(
            f"\nEvidence {i}: "
            f"{item.get('document')} | "
            f"Page {item.get('page_number')} | "
            f"{content_length} characters"
        )

    print("\n" + "-" * 60)
    print(f"Total evidence characters: {total_chars}")

    average_size = total_chars / len(evidence) if evidence else 0
    print(f"Average chunk size: {average_size:.0f}")

    # Preview the first two evidence chunks.
    print("\n" + "=" * 60)
    print("EVIDENCE PREVIEW")
    print("=" * 60)

    for i, item in enumerate(evidence[:2], start=1):
        print(f"\n--- Evidence {i} ---")
        print(item.get("content", "")[:1000])

    # Retrieval diagnostics.
    print("\n" + "=" * 60)
    print("RETRIEVAL DIAGNOSTICS")
    print("=" * 60)

    print(json.dumps(
        retrieval_result.get("retrieval", {}),
        indent=2,
        ensure_ascii=False,
    ))

    # Save diagnostic output.
    output_dir = PROJECT_ROOT / "data" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "document_qa_diagnostics.json"

    diagnostic_result = {
        "question": query,
        "evidence_count": len(evidence),
        "total_evidence_characters": total_chars,
        "evidence_details": evidence_details,
        "retrieval": retrieval_result.get("retrieval", {}),
        "evidence_preview": [
            {
                "document": item.get("document"),
                "page_number": item.get("page_number"),
                "content": item.get("content", "")[:1000],
            }
            for item in evidence[:2]
        ],
    }

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(
            diagnostic_result,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\nDiagnostics saved to: {output_file}")
    print("\nDiagnostic test completed. The LLM was NOT called.")


if __name__ == "__main__":
    main()
