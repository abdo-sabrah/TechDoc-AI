from typing import Any

from techdoc_ai.retrieval.bm25_retriever import BM25Retriever
from techdoc_ai.retrieval.rrf_fusion import ReciprocalRankFusion
from techdoc_ai.retrieval.vector_store import FaissVectorStore


class DocumentRetrievalPipeline:
    """Hybrid retrieval with optional query rewriting and reranking."""

    RERANK_CANDIDATE_LIMIT = 30

    def __init__(
        self,
        vector_store: FaissVectorStore,
        bm25_retriever: BM25Retriever,
        fusion: ReciprocalRankFusion,
        reranker=None,
        query_rewriter=None,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.fusion = fusion
        self.reranker = reranker
        self.query_rewriter = query_rewriter

    @staticmethod
    def _is_page_chunk(result: dict[str, Any]) -> bool:
        """Exclude structured records and keep page chunks only."""

        document = result.get("document", result)

        if not isinstance(document, dict):
            return False

        content_type = document.get("content_type")

        if content_type is None:
            metadata = document.get("metadata") or {}
            content_type = metadata.get("content_type")

        return content_type == "page_chunk"

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_limit: int | None = None,
    ) -> dict[str, Any]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        if candidate_limit is None:
            candidate_limit = max(top_k * 10, 50)

        if (
            not isinstance(candidate_limit, int)
            or isinstance(candidate_limit, bool)
            or candidate_limit <= 0
        ):
            raise ValueError("candidate_limit must be a positive integer.")

        query = query.strip()

        # Step 1: Optionally generate alternative queries.
        rewrite_result = {
            "queries": [query],
            "rewritten_queries": [],
            "rewrite_success": False,
        }

        if self.query_rewriter is not None:
            try:
                rewrite_result = self.query_rewriter.rewrite(query)
            except Exception:
                pass

        search_queries = rewrite_result.get("queries", [query])

        if not isinstance(search_queries, list):
            search_queries = [query]

        search_queries = [query] + [
            item
            for item in search_queries
            if isinstance(item, str)
            and item.strip()
            and item.strip() != query
        ]

        search_queries = list(dict.fromkeys(
            item.strip() for item in search_queries
        ))

        # Step 2: Retrieve candidates.
        retrieval_lists = {}
        faiss_count = 0
        bm25_count = 0

        for index, search_query in enumerate(search_queries):
            vector_results = self.vector_store.search(
                query=search_query,
                top_k=candidate_limit,
            )

            bm25_results = self.bm25_retriever.search(
                query=search_query,
                top_k=candidate_limit,
            )

            vector_chunks = [
                result
                for result in vector_results
                if self._is_page_chunk(result)
            ]

            bm25_chunks = [
                result
                for result in bm25_results
                if self._is_page_chunk(result)
            ]

            faiss_key = "faiss" if index == 0 else f"faiss_{index}"
            bm25_key = "bm25" if index == 0 else f"bm25_{index}"

            retrieval_lists[faiss_key] = vector_chunks
            retrieval_lists[bm25_key] = bm25_chunks

            faiss_count += len(vector_chunks)
            bm25_count += len(bm25_chunks)

        # Step 3: Fuse results.
        fused_results = self.fusion.fuse(retrieval_lists)

        # Step 4: Limit candidates before cross-encoder reranking.
        rerank_candidate_count = 0

        if self.reranker is not None and fused_results:
            rerank_candidates = fused_results[
                :self.RERANK_CANDIDATE_LIMIT
            ]

            rerank_candidate_count = len(rerank_candidates)

            final_results = self.reranker.rerank(
                query=query,
                results=rerank_candidates,
                top_k=top_k,
            )
        else:
            final_results = fused_results[:top_k]

        return {
            "query": query,
            "results": final_results,
            "result_count": len(final_results),
            "retrieval": {
                "candidate_limit": candidate_limit,
                "faiss_page_chunks": faiss_count,
                "bm25_page_chunks": bm25_count,
                "fused_page_chunks": len(fused_results),
                "rerank_candidate_count": rerank_candidate_count,
                "query_rewriting": self.query_rewriter is not None,
                "rewrite_success": rewrite_result.get(
                    "rewrite_success",
                    False,
                ),
                "rewritten_queries": rewrite_result.get(
                    "rewritten_queries",
                    [],
                ),
                "search_query_count": len(search_queries),
                "reranked": self.reranker is not None,
                "reranked_count": len(final_results),
            },
        }