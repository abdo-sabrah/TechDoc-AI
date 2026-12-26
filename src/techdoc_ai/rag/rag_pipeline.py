
import time
from typing import Any

from techdoc_ai.rag.evidence_builder import EvidenceBuilder
from techdoc_ai.rag.answer_generator import AnswerGenerator
from techdoc_ai.rag.answer_validator import AnswerValidator
from techdoc_ai.rag.response_formatter import ResponseFormatter
from techdoc_ai.rag.document_evidence_builder import (
    DocumentEvidenceBuilder,
)
from techdoc_ai.rag.document_answer_generator import (
    DocumentAnswerGenerator,
)
from techdoc_ai.rag.text_evidence_validator import (
    TextEvidenceValidator,
)
from techdoc_ai.rag.retrieval_quality_evaluator import (
    RetrievalQualityEvaluator,
)
from techdoc_ai.retrieval.hybrid_retrieval_pipeline import (
    HybridRetrievalPipeline,
)
from techdoc_ai.retrieval.constraint_extractor import ConstraintExtractor
from techdoc_ai.retrieval.question_router import QuestionRouter
from techdoc_ai.retrieval.document_retrieval_pipeline import (
    DocumentRetrievalPipeline,
)
from techdoc_ai.retrieval.reranker import Reranker


class RAGPipeline:
    """End-to-end bilingual RAG pipeline with two retrieval paths."""

    def __init__(
        self,
        retrieval_pipeline: HybridRetrievalPipeline,
        evidence_builder: EvidenceBuilder | None = None,
        answer_generator: AnswerGenerator | None = None,
        answer_validator: AnswerValidator | None = None,
        response_formatter: ResponseFormatter | None = None,
        constraint_extractor: ConstraintExtractor | None = None,
        question_router: QuestionRouter | None = None,
        document_retrieval_pipeline: DocumentRetrievalPipeline | None = None,
        document_evidence_builder: DocumentEvidenceBuilder | None = None,
        document_answer_generator: DocumentAnswerGenerator | None = None,
        text_evidence_validator: TextEvidenceValidator | None = None,
        retrieval_quality_evaluator: RetrievalQualityEvaluator | None = None,
    ):
        if retrieval_pipeline is None:
            raise ValueError("retrieval_pipeline cannot be None.")

        self.retrieval_pipeline = retrieval_pipeline

        self.evidence_builder = evidence_builder or EvidenceBuilder()
        self.answer_generator = answer_generator or AnswerGenerator()
        self.answer_validator = answer_validator or AnswerValidator()

        self.response_formatter = response_formatter or ResponseFormatter()
        self.constraint_extractor = (
            constraint_extractor or ConstraintExtractor()
        )
        self.question_router = question_router or QuestionRouter()

        self.document_retrieval_pipeline = document_retrieval_pipeline
        self.document_evidence_builder = (
            document_evidence_builder or DocumentEvidenceBuilder()
        )
        self.document_answer_generator = (
            document_answer_generator or DocumentAnswerGenerator()
        )
        self.text_evidence_validator = (
            text_evidence_validator or TextEvidenceValidator()
        )

        self.retrieval_quality_evaluator = (
            retrieval_quality_evaluator or RetrievalQualityEvaluator()
        )

    def run(
        self,
        query: str,
        constraints: dict[str, Any] | None = None,
        top_k: int = 10,
        candidate_limit: int | None = None,
    ) -> dict[str, Any]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        if candidate_limit is not None and (
            not isinstance(candidate_limit, int)
            or isinstance(candidate_limit, bool)
            or candidate_limit <= 0
        ):
            raise ValueError(
                "candidate_limit must be a positive integer."
            )

        query = query.strip()

        if constraints is None:
            constraints = self.constraint_extractor.extract(query)

        if not isinstance(constraints, dict):
            raise TypeError("constraints must be a dictionary.")

        route = self.question_router.route(
            query=query,
            constraints=constraints,
        )

        if route == "document_qa":
            return self._run_document_qa(
                query=query,
                top_k=top_k,
                candidate_limit=candidate_limit,
                constraints=constraints,
            )

        if route != "structured_lookup":
            raise ValueError(f"Unsupported question route: {route}")

        if not constraints:
            language = AnswerGenerator._detect_response_language(query)

            message = (
                "يرجى تحديد معلومة فنية واحدة على الأقل، "
                "مثل القدرة أو الجهد أو رقم الموديل أو الجزء المطلوب."
                if language == "Arabic"
                else
                "Please provide at least one technical detail, "
                "such as horsepower, voltage, model number, "
                "or the component you are looking for."
            )

            return {
                "answer": message,
                "sources": [],
                "status": "clarification_required",
                "validated": False,
                "abstained": True,
                "language": language,
                "retrieval": None,
                "evidence_count": 0,
                "uncertain_count": 0,
                "validation": None,
                "extracted_constraints": {},
                "route": "structured_lookup",
            }

        retrieval_result = self.retrieval_pipeline.retrieve(
            query=query,
            constraints=constraints,
            top_k=top_k,
            candidate_limit=candidate_limit,
        )

        evidence_package = self.evidence_builder.build(
            retrieval_result
        )

        generation_result = self.answer_generator.generate(
            question=query,
            evidence_package=evidence_package,
        )

        validation_result = self.answer_validator.validate(
            answer=generation_result.get("answer", ""),
            evidence_package=evidence_package,
            generation_result=generation_result,
        )

        response = self.response_formatter.format(
            generation_result=generation_result,
            validation_result=validation_result,
            evidence_package=evidence_package,
        )

        response["retrieval"] = {
            "status": retrieval_result.get("status"),
            "stats": retrieval_result.get("retrieval", {}),
            "matching_stats": retrieval_result.get("matching", {}),
        }

        response["evidence_count"] = evidence_package.get(
            "evidence_count", 0
        )

        response["uncertain_count"] = evidence_package.get(
            "uncertain_count", 0
        )

        response["validation"] = validation_result
        response["extracted_constraints"] = constraints
        response["route"] = "structured_lookup"

        return response

    def _run_document_qa(
        self,
        query: str,
        top_k: int,
        candidate_limit: int | None,
        constraints: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute document QA with reranking and one CRAG retry."""

        timings = {}
        pipeline_start = time.perf_counter()

        # Initialize document retrieval components if necessary.
        if self.document_retrieval_pipeline is None:
            stage_start = time.perf_counter()

            reranker = Reranker(device="cpu")

            self.document_retrieval_pipeline = DocumentRetrievalPipeline(
                vector_store=self.retrieval_pipeline.vector_store,
                bm25_retriever=self.retrieval_pipeline.bm25_retriever,
                fusion=self.retrieval_pipeline.fusion,
                reranker=reranker,
            )

            timings["reranker_initialization"] = (
                time.perf_counter() - stage_start
            )

        # Retrieve and rerank relevant document chunks.
        stage_start = time.perf_counter()

        retrieval_result = self.document_retrieval_pipeline.retrieve(
            query=query,
            top_k=top_k,
            candidate_limit=candidate_limit,
        )

        timings["retrieval_and_reranking"] = (
            time.perf_counter() - stage_start
        )

        # Evaluate retrieval quality and retry if necessary.
        stage_start = time.perf_counter()

        quality_result = self.retrieval_quality_evaluator.evaluate(
            retrieval_result
        )

        retry_performed = False
        retry_quality_result = None

        if quality_result["action"] == "retry":
            retry_performed = True

            initial_limit = (
                candidate_limit
                if candidate_limit is not None
                else max(top_k * 10, 50)
            )

            retry_candidate_limit = max(initial_limit * 2, 100)

            retry_result = self.document_retrieval_pipeline.retrieve(
                query=query,
                top_k=top_k,
                candidate_limit=retry_candidate_limit,
            )

            retry_quality_result = (
                self.retrieval_quality_evaluator.evaluate(retry_result)
            )

            retrieval_result = retry_result
            quality_result = retry_quality_result

        timings["quality_evaluation_and_retry"] = (
            time.perf_counter() - stage_start
        )

        # Do not generate an answer if retrieval remains insufficient.
        if quality_result["action"] == "retry":
            evidence_retrieval_result = dict(retrieval_result)
            evidence_retrieval_result["results"] = []
        else:
            evidence_retrieval_result = retrieval_result

        # Build evidence for answer generation.
        stage_start = time.perf_counter()

        evidence_package = self.document_evidence_builder.build(
            evidence_retrieval_result
        )

        timings["evidence_building"] = (
            time.perf_counter() - stage_start
        )

        # Generate the document-grounded answer.
        stage_start = time.perf_counter()

        generation_result = self.document_answer_generator.generate(
            question=query,
            evidence_package=evidence_package,
        )

        timings["answer_generation"] = (
            time.perf_counter() - stage_start
        )

        # Temporary diagnostic: inspect the original generated answer.
        print("\n========== ORIGINAL GENERATED ANSWER ==========")
        print(generation_result.get("answer", "NO ANSWER"))
        print("================================================\n")

        # Validate the generated answer against retrieved evidence.
        stage_start = time.perf_counter()

        validation_result = self.text_evidence_validator.validate(
            answer_result=generation_result,
            evidence_package=evidence_package,
        )

        timings["validation"] = (
            time.perf_counter() - stage_start
        )

        # Preserve source metadata for response formatting.
        formatted_evidence = []

        for item in evidence_package.get("evidence", []):
            formatted_item = dict(item)

            formatted_item["source"] = {
                "document": item.get("document"),
                "page": item.get("page_number"),
            }

            formatted_evidence.append(formatted_item)

        formatted_package = {
            "status": (
                "success" if formatted_evidence else "no_match"
            ),
            "evidence": formatted_evidence,
            "evidence_count": len(formatted_evidence),
        }

        # Format the final response.
        stage_start = time.perf_counter()

        response = self.response_formatter.format(
            generation_result=generation_result,
            validation_result=validation_result,
            evidence_package=formatted_package,
        )

        timings["response_formatting"] = (
            time.perf_counter() - stage_start
        )

        # Total time spent inside document QA.
        timings["total_pipeline"] = (
            time.perf_counter() - pipeline_start
        )

        # Print execution-time diagnostics.
        print("\n========== RAG PIPELINE TIMINGS ==========")

        for stage, duration in timings.items():
            print(f"{stage}: {duration:.2f} seconds")

        print("==========================================\n")

        # Attach retrieval and validation information.
        response["retrieval"] = {
            "status": (
                "success" if evidence_package.get("answerable") else "no_match"
            ),
            "stats": retrieval_result.get("retrieval", {}),
            "quality": quality_result,
            "retry_performed": retry_performed,
            "retry_quality": retry_quality_result,
        }

        response["evidence_count"] = evidence_package.get(
            "evidence_count", 0
        )

        response["uncertain_count"] = 0
        response["validation"] = validation_result
        response["extracted_constraints"] = constraints
        response["route"] = "document_qa"
        response["timings"] = timings

        return response
