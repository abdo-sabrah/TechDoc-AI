
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:

    MODEL_NAME = "intfloat/multilingual-e5-base"
    EMBEDDING_DIMENSION = 768

    def __init__(self, device: str = "cpu"):

        self.device = device

        print(f"Loading embedding model: {self.MODEL_NAME}")

        self.model = SentenceTransformer(
            self.MODEL_NAME,
            device=self.device
        )

        print("Embedding model loaded successfully.")

    def embed_documents(
        self,
        texts: List[str],
        batch_size: int = 32
    ) -> np.ndarray:

        if not texts:
            return np.empty(
                (0, self.EMBEDDING_DIMENSION),
                dtype=np.float32
            )

        prepared_texts = [
            f"passage: {text}" for text in texts
        ]

        embeddings = self.model.encode(
            prepared_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return np.asarray(embeddings, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:

        if not text or not text.strip():
            raise ValueError("Query cannot be empty.")

        prepared_text = f"query: {text}"

        embedding = self.model.encode(
            prepared_text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        return np.asarray(embedding, dtype=np.float32)

    def get_embedding_dimension(self) -> int:

        return self.EMBEDDING_DIMENSION
