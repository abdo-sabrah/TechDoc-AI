
from techdoc_ai.retrieval.embedding_model import EmbeddingModel
from techdoc_ai.retrieval.vector_store import FaissVectorStore
from techdoc_ai.retrieval.bm25_retriever import BM25Retriever
from techdoc_ai.retrieval.retrieval_text_builder import RetrievalTextBuilder


INDEX_PATH = "data/processed/faiss_index"


def main():
    print("Loading embedding model...")

    embedding_model = EmbeddingModel()

    print("\nLoading saved FAISS index...")

    vector_store = FaissVectorStore(embedding_model)
    vector_store.load_local(INDEX_PATH)

    documents = vector_store.documents

    print("\nPreparing bilingual BM25 representations...")

    text_builder = RetrievalTextBuilder()

    indexing_texts = [
        text_builder.build(document)
        for document in documents
    ]

    if len(indexing_texts) != len(documents):
        raise ValueError("Document and indexing text counts do not match.")

    print("Building BM25 index...")

    bm25 = BM25Retriever()
    bm25.build(
        documents=documents,
        texts=indexing_texts,
    )

    print("\n========== BM25 VERIFICATION ==========")

    print("FAISS documents:", len(vector_store.documents))
    print("BM25 documents:", bm25.get_document_count())
    print("BM25 built:", bm25.is_built())

    faiss_ids = {
        document.get("chunk_id")
        for document in vector_store.documents
    }

    bm25_ids = {
        document.get("chunk_id")
        for document in bm25.documents
    }

    print("Document IDs match:", faiss_ids == bm25_ids)
    print("Unique FAISS IDs:", len(faiss_ids))
    print("Unique BM25 IDs:", len(bm25_ids))

    assert bm25.get_document_count() == len(documents)
    assert bm25.is_built()
    assert faiss_ids == bm25_ids

    print("\nBM25 initialization completed successfully.")


if __name__ == "__main__":
    main()
