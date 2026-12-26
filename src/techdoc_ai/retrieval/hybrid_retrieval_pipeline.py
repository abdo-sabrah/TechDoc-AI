
from typing import Any

from techdoc_ai.retrieval.vector_store import FaissVectorStore
from techdoc_ai.retrieval.bm25_retriever import BM25Retriever
from techdoc_ai.retrieval.rrf_fusion import ReciprocalRankFusion
from techdoc_ai.retrieval.structured_constraint_matcher import (
    StructuredConstraintMatcher,
)


class HybridRetrievalPipeline:
    """
    Integrates dense retrieval, keyword retrieval, rank fusion,
    and exhaustive structured constraint matching.

    Retrieval ranks relevant documents.
    Constraint matching independently checks every motor
    configuration available in the indexed corpus.
    """

    def __init__(
        self,
        vector_store: FaissVectorStore,
        bm25_retriever: BM25Retriever,
        fusion: ReciprocalRankFusion,
        constraint_matcher: StructuredConstraintMatcher,
    ):
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.fusion = fusion
        self.constraint_matcher = constraint_matcher

        if self.vector_store.index is None:
            raise RuntimeError("FAISS index is not ready.")

        if not self.bm25_retriever.is_built():
            raise RuntimeError("BM25 index is not ready.")

        # Extract the complete motor configuration corpus.
        self.motor_records = self._extract_motor_records(
            self.vector_store.documents
        )

        # Verify that FAISS and BM25 contain the same motor records.
        self._validate_retrieval_corpus()

    @staticmethod
    def _get_record_id(record: dict[str, Any]) -> str | None:
        metadata = record.get("metadata", {})

        if isinstance(metadata, dict):
            record_id = metadata.get("record_id")

            if record_id:
                return str(record_id)

        chunk_id = record.get("chunk_id")

        return str(chunk_id) if chunk_id else None

    @classmethod
    def _extract_motor_records(
        cls,
        documents: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Extract all structured motor configuration records.

        Parts-list records and ordinary page chunks are excluded.
        """

        motor_records = []
        seen_ids = set()

        for document in documents:
            if not isinstance(document, dict):
                continue

            metadata = document.get("metadata", {})

            if not isinstance(metadata, dict):
                continue

            if metadata.get("record_type") != "motor_configuration":
                continue

            record_id = cls._get_record_id(document)

            if record_id is None:
                raise ValueError(
                    "A motor configuration record has no record ID."
                )

            if record_id in seen_ids:
                raise ValueError(
                    f"Duplicate motor configuration ID: {record_id}"
                )

            if not isinstance(document.get("attributes"), dict):
                raise ValueError(
                    f"Motor record {record_id} has invalid attributes."
                )

            seen_ids.add(record_id)
            motor_records.append(document)

        if not motor_records:
            raise ValueError(
                "No motor configuration records found in FAISS documents."
            )

        return motor_records

    def _validate_retrieval_corpus(self) -> None:
        """
        Ensure FAISS and BM25 contain identical motor configuration IDs.
        """

        bm25_motor_records = self._extract_motor_records(
            self.bm25_retriever.documents
        )

        faiss_ids = {
            self._get_record_id(record)
            for record in self.motor_records
        }

        bm25_ids = {
            self._get_record_id(record)
            for record in bm25_motor_records
        }

        if faiss_ids != bm25_ids:
            missing_from_bm25 = sorted(faiss_ids - bm25_ids)
            missing_from_faiss = sorted(bm25_ids - faiss_ids)

            raise ValueError(
                "FAISS and BM25 motor configuration corpora differ. "
                f"Missing from BM25: {missing_from_bm25}. "
                f"Missing from FAISS: {missing_from_faiss}."
            )

        print("Motor configuration corpus validated.")
        print(f"Complete motor records: {len(self.motor_records)}")

    def retrieve(
        self,
        query: str,
        constraints: dict[str, Any],
        top_k: int = 10,
        candidate_limit: int | None = None,
    ) -> dict[str, Any]:
        """
        Execute hybrid retrieval and exhaustive constraint matching.

        Args:
            query:
                Original user question.

            constraints:
                Explicit structured constraints extracted from the question.

            top_k:
                Number of results requested from each retriever.

            candidate_limit:
                Maximum number of fused retrieval candidates retained
                for the retrieval evidence list.

                This does NOT limit structured constraint matching.
                Every motor configuration is checked.

        Returns:
            Matching results, uncertainty, rejected records,
            retrieval evidence, and corpus statistics.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not isinstance(constraints, dict) or not constraints:
            raise ValueError("At least one constraint is required.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if candidate_limit is None:
            candidate_limit = top_k

        if candidate_limit <= 0:
            raise ValueError(
                "candidate_limit must be greater than zero."
            )

        # --------------------------------------------------
        # 1. Dense retrieval
        # --------------------------------------------------

        faiss_results = self.vector_store.search(
            query=query,
            top_k=top_k,
        )

        # --------------------------------------------------
        # 2. Keyword retrieval
        # --------------------------------------------------

        bm25_results = self.bm25_retriever.search(
            query=query,
            top_k=top_k,
        )

        # --------------------------------------------------
        # 3. Reciprocal Rank Fusion
        # --------------------------------------------------

        all_fused_results = self.fusion.fuse({
            "faiss": faiss_results,
            "bm25": bm25_results,
        })

        total_fused_count = len(all_fused_results)

        # Preserve evidence from the complete fused result.
        evidence_by_id = {}

        for item in all_fused_results:
            record = item["document"]
            record_id = self._get_record_id(record)

            if record_id is not None:
                evidence_by_id[record_id] = {
                    "rrf_score": item["rrf_score"],
                    "retriever_ranks": item["retriever_ranks"],
                    "retriever_scores": item["retriever_scores"],
                }

        # Candidate limit affects retrieval evidence candidates only.
        fused_candidates = all_fused_results[:candidate_limit]

        # --------------------------------------------------
        # 4. Exhaustive structured constraint matching
        # --------------------------------------------------

        matcher_results = self.constraint_matcher.match(
            candidates=self.motor_records,
            constraints=constraints,
        )

        # --------------------------------------------------
        # 5. Enrich matching results with retrieval evidence
        # --------------------------------------------------

        fused_candidate_ids = {
            self._get_record_id(item["document"])
            for item in fused_candidates
        }

        def enrich_results(items: list[dict]) -> list[dict]:
            enriched = []

            for item in items:
                record = item["record"]
                record_id = self._get_record_id(record)

                evidence = evidence_by_id.get(record_id, {})

                enriched.append({
                    "record": record,
                    "record_id": record_id,
                    "constraint_status": item["constraint_status"],
                    "retrieval_evidence": evidence,
                    "retrieval_found": bool(evidence),
                    "retrieval_in_candidate_set": (
                        record_id in fused_candidate_ids
                    ),
                })

            return enriched

        matches = enrich_results(matcher_results["matches"])
        uncertain = enrich_results(matcher_results["uncertain"])
        rejected = enrich_results(matcher_results["rejected"])

        # --------------------------------------------------
        # 6. Determine final outcome
        # --------------------------------------------------

        if len(matches) > 1:
            status = "multiple_matches"

        elif len(matches) == 1 and uncertain:
            status = "uncertain"

        elif len(matches) == 1:
            status = "unique_match"

        elif uncertain:
            status = "uncertain"

        else:
            status = "no_match"

        # --------------------------------------------------
        # 7. Return complete result
        # --------------------------------------------------

        return {
            "query": query,
            "constraints": constraints,
            "status": status,
            "matches": matches,
            "uncertain": uncertain,
            "rejected": rejected,
            "matching": {
                "total_candidates": matcher_results["total_candidates"],
                "matched_count": len(matches),
                "uncertain_count": len(uncertain),
                "rejected_count": len(rejected),
                "exhaustive": (
                    matcher_results["total_candidates"]
                    == len(self.motor_records)
                ),
            },
            "retrieval": {
                "faiss_count": len(faiss_results),
                "bm25_count": len(bm25_results),
                "fused_count": total_fused_count,
                "candidate_count": len(fused_candidates),
                "matched_records_found": sum(
                    1 for item in matches
                    if item["retrieval_found"]
                ),
                "matched_records_not_retrieved": sum(
                    1 for item in matches
                    if not item["retrieval_found"]
                ),
            },
        }
