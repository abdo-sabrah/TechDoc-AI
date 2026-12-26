
import json
import numpy as np

from pathlib import Path
from techdoc_ai.retrieval.embedding_model import EmbeddingModel


CORPUS_PATH = Path(
    "data/processed/chunked_content_corpus.jsonl"
)


def load_sample_chunks(limit=5):
    chunks = []

    with CORPUS_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)

            if record.get("content", "").strip():
                chunks.append(record)

            if len(chunks) >= limit:
                break

    return chunks


def main():
    print("=" * 65)
    print("EMBEDDING PIPELINE TEST")
    print("=" * 65)

    chunks = load_sample_chunks()

    print(f"\nLoaded chunks: {len(chunks)}")

    embedding_model = EmbeddingModel(device="cpu")

    document_texts = [
        chunk["content"] for chunk in chunks
    ]

    document_embeddings = embedding_model.embed_documents(
        document_texts
    )

    print("\nDocument embeddings:")
    print("Shape:", document_embeddings.shape)
    print("Data type:", document_embeddings.dtype)
    print(
        "All values finite:",
        np.isfinite(document_embeddings).all()
    )

    query = "ما رقم الجزء الخاص بالعضو الساكن؟"

    query_embedding = embedding_model.embed_query(query)

    print("\nQuery embedding:")
    print("Shape:", query_embedding.shape)

    print(
        "Query vector norm:",
        round(float(np.linalg.norm(query_embedding)), 4)
    )

    print("\nDimension:")
    print(embedding_model.get_embedding_dimension())

    print("\n" + "=" * 65)
    print("EMBEDDING PIPELINE TEST COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
