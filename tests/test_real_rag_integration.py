from techdoc_ai.retrieval.embedding_model import EmbeddingModel
from techdoc_ai.retrieval.vector_store import FaissVectorStore
from techdoc_ai.retrieval.bm25_retriever import BM25Retriever
from techdoc_ai.retrieval.retrieval_text_builder import RetrievalTextBuilder
from techdoc_ai.retrieval.rrf_fusion import ReciprocalRankFusion
from techdoc_ai.retrieval.structured_constraint_matcher import (
    StructuredConstraintMatcher,
)
from techdoc_ai.retrieval.hybrid_retrieval_pipeline import (
    HybridRetrievalPipeline,
)
from techdoc_ai.rag.rag_pipeline import RAGPipeline


def initialize_rag_pipeline():

    print("\n" + "=" * 70)
    print("INITIALIZING REAL RAG PIPELINE")
    print("=" * 70)

    # 1. Load the existing embedding model and FAISS index
    print("\n[1/5] Loading FAISS index...")

    embedding_model = EmbeddingModel()

    vector_store = FaissVectorStore(embedding_model)

    vector_store.load_local("data/processed/faiss_index")

    print(f"FAISS documents: {len(vector_store.documents)}")

    # 2. Build BM25 using bilingual retrieval representations
    print("\n[2/5] Building BM25 index...")

    text_builder = RetrievalTextBuilder()

    bm25_texts = [
        text_builder.build(document)
        for document in vector_store.documents
    ]

    bm25_retriever = BM25Retriever()

    bm25_retriever.build(
        documents=vector_store.documents,
        texts=bm25_texts,
    )

    print(f"BM25 documents: {bm25_retriever.get_document_count()}")

    # 3. Initialize RRF
    print("\n[3/5] Initializing Reciprocal Rank Fusion...")

    fusion = ReciprocalRankFusion(k=60)

    # 4. Initialize structured constraint matching
    print("\n[4/5] Initializing structured constraint matcher...")

    constraint_matcher = StructuredConstraintMatcher()

    # 5. Initialize the real hybrid retrieval pipeline
    print("\n[5/5] Connecting RAG components...")

    hybrid_pipeline = HybridRetrievalPipeline(
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
        fusion=fusion,
        constraint_matcher=constraint_matcher,
    )

    rag_pipeline = RAGPipeline(
        retrieval_pipeline=hybrid_pipeline
    )

    print("\nRAG pipeline initialized successfully.")

    return rag_pipeline


def run_test(rag_pipeline, title, query):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    # Constraints are extracted automatically by RAGPipeline.
    response = rag_pipeline.run(
        query=query,
        top_k=10,
    )

    print("\nEXTRACTED CONSTRAINTS:")
    print(response.get("extracted_constraints"))

    print("\nANSWER:")
    print(response.get("answer"))

    print("\nSTATUS:")
    print(response.get("status"))

    print("\nVALIDATED:")
    print(response.get("validated"))

    print("\nABSTAINED:")
    print(response.get("abstained"))

    print("\nLANGUAGE:")
    print(response.get("language"))

    print("\nSOURCES:")

    for source in response.get("sources", []):
        print(source)

    print("\nRETRIEVAL DIAGNOSTICS:")
    print(response.get("retrieval"))

    print("\nEVIDENCE COUNT:")
    print(response.get("evidence_count"))

    print("\nUNCERTAIN COUNT:")
    print(response.get("uncertain_count"))

    print("\nVALIDATION DETAILS:")
    print(response.get("validation"))

    return response


def main():

    rag_pipeline = initialize_rag_pipeline()

    # Test 1: English question
    english_response = run_test(
        rag_pipeline=rag_pipeline,
        title="TEST 1 — ENGLISH QUESTION",
        query=(
            "What is the stator part number for a "
            "150 HP motor operating at 575 V, 3 phase?"
        ),
    )

    # Test 2: Arabic question
    arabic_response = run_test(
        rag_pipeline=rag_pipeline,
        title="TEST 2 — ARABIC QUESTION",
        query=(
            "ما رقم الجزء الخاص بالعضو الساكن لمحرك "
            "قدرته 150 حصان ويعمل بجهد 575 فولت وثلاثة أطوار؟"
        ),
    )

    print("\n" + "=" * 70)
    print("REAL RAG INTEGRATION SUMMARY")
    print("=" * 70)

    print(
        "English answer:",
        english_response.get("answer")
    )

    print(
        "Arabic answer:",
        arabic_response.get("answer")
    )

    print(
        "English validated:",
        english_response.get("validated")
    )

    print(
        "Arabic validated:",
        arabic_response.get("validated")
    )


if __name__ == "__main__":
    main()