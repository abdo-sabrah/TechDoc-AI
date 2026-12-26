
import re
from typing import Any

from rank_bm25 import BM25Okapi


class BM25Retriever:
    """
    Keyword-based retrieval using BM25Okapi.

    Supports Arabic, English, numbers, and technical identifiers.
    Original document records and metadata are preserved.
    """

    def __init__(self):
        self.documents: list[dict[str, Any]] = []
        self.tokenized_documents: list[list[str]] = []
        self.index: BM25Okapi | None = None

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """
        Tokenize text while preserving Arabic words, English words,
        numbers, and technical identifiers.
        """

        if not isinstance(text, str):
            return []

        text = text.lower()

        # Keep Unicode letters and numbers.
        # This supports Arabic, English, and technical codes.
        tokens = re.findall(r"[^\W_]+", text, flags=re.UNICODE)

        return tokens

    def build(
        self,
        documents: list[dict[str, Any]],
        texts: list[str] | None = None,
    ) -> None:
        """
        Build the BM25 index.

        Args:
            documents:
                Original document records.

            texts:
                Optional text representations used for indexing.
                If omitted, document["content"] is used.
        """

        if not documents:
            raise ValueError("Cannot build BM25 index from an empty document list.")

        if texts is not None and len(texts) != len(documents):
            raise ValueError(
                "The number of indexing texts must match the number of documents."
            )

        self.documents = documents

        if texts is None:
            indexing_texts = [
                document.get("content", "")
                for document in documents
            ]
        else:
            indexing_texts = texts

        self.tokenized_documents = [
            self.tokenize(text)
            for text in indexing_texts
        ]

        # BM25 requires at least one token in the corpus.
        if not any(self.tokenized_documents):
            raise ValueError("No searchable tokens found in the documents.")

        self.index = BM25Okapi(self.tokenized_documents)

        print("BM25 index built successfully.")
        print(f"Indexed documents: {len(self.documents)}")
        print(f"Vocabulary size: {len(self.index.idf)}")

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the top-k documents matching a query.

        Returns:
            A list containing BM25 scores and original documents.
        """

        if self.index is None:
            raise RuntimeError("BM25 index has not been built yet.")

        if not query or not query.strip():
            return []

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)

        # Sort by descending score, preserving original order for ties.
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        for index in ranked_indices[:top_k]:
            results.append(
                {
                    "score": float(scores[index]),
                    "document": self.documents[index],
                }
            )

        return results

    def get_document_count(self) -> int:
        """Return the number of indexed documents."""

        return len(self.documents)

    def is_built(self) -> bool:
        """Check whether the BM25 index has been built."""

        return self.index is not None
