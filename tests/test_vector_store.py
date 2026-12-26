
import json
import time
from pathlib import Path

from techdoc_ai.retrieval.embedding_model import EmbeddingModel
from techdoc_ai.retrieval.vector_store import FaissVectorStore


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunked_content_corpus.jsonl"
)

INDEX_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "faiss_index"
)


def load_chunks(path: Path) -> list[dict]:
    chunks = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    return chunks


def main():
    print("=" * 65)
    print("TECHDOC AI - FAISS VECTOR STORE TEST")
    print("=" * 65)

    # 1. Load the corpus
    print("\n[1] Loading chunked corpus...")

    chunks = load_chunks(CORPUS_PATH)

    print(f"Loaded chunks: {len(chunks)}")

    # 2. Initialize embedding model
    print("\n[2] Loading embedding model...")

    embedding_model = EmbeddingModel(device="cpu")

    # 3. Build FAISS index
    print("\n[3] Building FAISS index...")

    vector_store = FaissVectorStore(embedding_model)

    start_time = time.time()

    indexed_count = vector_store.build(chunks)

    build_time = time.time() - start_time

    print(f"\nIndexed documents: {indexed_count}")
    print(f"Indexing time: {build_time:.2f} seconds")

    # 4. Save index
    print("\n[4] Saving FAISS index...")

    vector_store.save_local(INDEX_PATH)

    # 5. Test Arabic and English queries
    queries = [
        "ما رقم الجزء الخاص بالعضو الساكن لمحرك قدرته 100 حصان ويعمل بجهد 460 فولت؟",
        "What is the stator part number for a 100 HP motor operating at 460 volts?",
        "What are the installation instructions for the pump?"
    ]

    print("\n[5] Testing semantic retrieval...")

    for query in queries:
        print("\n" + "=" * 65)
        print(f"Query: {query}")
        print("=" * 65)

        results = vector_store.search(query, top_k=5)

        for rank, result in enumerate(results, start=1):
            document = result["document"]

            print(f"\nResult {rank}")
            print(f"Similarity score: {result['score']:.4f}")
            print(f"Content type: {document.get('content_type')}")
            print(f"Document: {document.get('document')}")
            print(f"Page: {document.get('page_number')}")
            print(f"Table: {document.get('table_id')}")

            content = document.get("content", "")
            print(f"Content: {content[:500]}")

    # 6. Test loading the saved index
    print("\n[6] Testing index loading...")

    loaded_store = FaissVectorStore(embedding_model)
    loaded_store.load_local(INDEX_PATH)

    print(f"Loaded index size: {loaded_store.index.ntotal}")

    print("\n" + "=" * 65)
    print("FAISS VECTOR STORE TEST COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
