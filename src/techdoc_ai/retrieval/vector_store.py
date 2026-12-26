
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from techdoc_ai.retrieval.embedding_model import EmbeddingModel


class FaissVectorStore:
    """
    FAISS-based vector store for TechDoc AI.

    Uses normalized embeddings and inner-product similarity,
    which is equivalent to cosine similarity for normalized vectors.
    """

    def __init__(self, embedding_model: EmbeddingModel):
        self.embedding_model = embedding_model
        self.index = None
        self.documents = []

        self.embedding_dimension = (
            self.embedding_model.get_embedding_dimension()
        )

    def build(self, chunks: list[dict[str, Any]]) -> int:
        """
        Embed chunks and build a FAISS index.

        Each chunk must contain a non-empty 'content' field.
        Original chunk metadata is preserved.
        """

        valid_documents = []

        for chunk in chunks:
            content = chunk.get("content")

            if isinstance(content, str) and content.strip():
                valid_documents.append(chunk)

        if not valid_documents:
            raise ValueError("No valid documents found for indexing.")

        texts = [
            document["content"]
            for document in valid_documents
        ]

        print(f"Embedding {len(texts)} documents...")

        embeddings = self.embedding_model.embed_documents(
            texts,
            batch_size=32
        )

        if embeddings.ndim != 2:
            raise ValueError(
                f"Expected 2D embeddings, got shape {embeddings.shape}"
            )

        if embeddings.shape[1] != self.embedding_dimension:
            raise ValueError(
                "Embedding dimension mismatch: "
                f"expected {self.embedding_dimension}, "
                f"got {embeddings.shape[1]}"
            )

        if embeddings.shape[0] != len(valid_documents):
            raise ValueError(
                "Number of embeddings does not match number of documents."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid numeric values.")

        embeddings = np.asarray(embeddings, dtype=np.float32)

        # Embeddings are already normalized by EmbeddingModel.
        self.index = faiss.IndexFlatIP(self.embedding_dimension)
        self.index.add(embeddings)

        self.documents = valid_documents

        print("FAISS index built successfully.")
        print(f"Indexed documents: {self.index.ntotal}")
        print(f"Embedding dimension: {self.embedding_dimension}")

        return self.index.ntotal

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[dict[str, Any]]:
        """
        Search the index and return the most similar documents.
        """

        if self.index is None:
            raise RuntimeError("FAISS index has not been built or loaded.")

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_embedding = self.embedding_model.embed_query(query)

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        ).reshape(1, -1)

        if query_embedding.shape[1] != self.embedding_dimension:
            raise ValueError("Query embedding dimension mismatch.")

        k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(query_embedding, k)

        results = []

        for score, index_position in zip(scores[0], indices[0]):
            if index_position < 0:
                continue

            results.append({
                "score": float(score),
                "document": self.documents[int(index_position)]
            })

        return results

    def save_local(self, directory: str | Path) -> None:
        """
        Save the FAISS index and document metadata locally.
        """

        if self.index is None:
            raise RuntimeError("Cannot save an empty FAISS index.")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        index_path = directory / "faiss.index"
        metadata_path = directory / "documents.jsonl"

        faiss.write_index(self.index, str(index_path))

        with metadata_path.open("w", encoding="utf-8") as file:
            for document in self.documents:
                file.write(
                    json.dumps(document, ensure_ascii=False) + "\n"
                )

        print(f"FAISS index saved: {index_path}")
        print(f"Document metadata saved: {metadata_path}")

    def load_local(self, directory: str | Path) -> None:
        """
        Load a previously saved FAISS index and its metadata.
        """

        directory = Path(directory)

        index_path = directory / "faiss.index"
        metadata_path = directory / "documents.jsonl"

        if not index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found: {index_path}"
            )

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Document metadata not found: {metadata_path}"
            )

        loaded_index = faiss.read_index(str(index_path))

        with metadata_path.open("r", encoding="utf-8") as file:
            loaded_documents = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        if loaded_index.d != self.embedding_dimension:
            raise ValueError("Saved index dimension does not match model.")

        if loaded_index.ntotal != len(loaded_documents):
            raise ValueError(
                "Index and metadata counts do not match."
            )

        self.index = loaded_index
        self.documents = loaded_documents

        print("FAISS index loaded successfully.")
        print(f"Indexed documents: {self.index.ntotal}")
