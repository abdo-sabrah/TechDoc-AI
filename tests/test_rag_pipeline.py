
import unittest

from techdoc_ai.rag.rag_pipeline import RAGPipeline


class FakeRetrievalPipeline:
    def __init__(self, status):
        self.status = status
        self.called_with = None

    def retrieve(self, query, constraints, top_k, candidate_limit):
        self.called_with = {
            "query": query,
            "constraints": constraints,
            "top_k": top_k,
            "candidate_limit": candidate_limit,
        }

        matches = [{"record_id": "record_001"}]
        uncertain = []

        if self.status == "multiple_matches":
            matches.append({"record_id": "record_002"})

        elif self.status == "uncertain":
            matches = []
            uncertain = [{"record_id": "record_003"}]

        elif self.status == "no_match":
            matches = []

        return {
            "query": query,
            "status": self.status,
            "matches": matches,
            "uncertain": uncertain,
            "rejected": [],
            "retrieval_stats": {
                "faiss_count": 5,
                "bm25_count": 5,
                "fused_count": 5,
                "candidate_count": 5,
            },
            "matching_stats": {
                "total_candidates": 120,
                "matched_count": len(matches),
                "uncertain_count": len(uncertain),
                "rejected_count": 120 - len(matches) - len(uncertain),
                "exhaustive": True,
            },
        }


class FakeEvidenceBuilder:
    def build(self, retrieval_result):
        return {
            "query": retrieval_result["query"],
            "status": retrieval_result["status"],
            "answerable": retrieval_result["status"]
            in ("unique_match", "multiple_matches"),
            "evidence_count": len(retrieval_result["matches"]),
            "evidence": retrieval_result["matches"],
            "uncertain_count": len(retrieval_result["uncertain"]),
            "uncertain_evidence": retrieval_result["uncertain"],
        }


class FakeAnswerGenerator:
    def generate(self, question, evidence_package):
        if evidence_package["status"] == "unique_match":
            answer = "The stator part number is 141570031."
            abstained = False

        elif evidence_package["status"] == "multiple_matches":
            answer = "Multiple configurations match the supplied constraints."
            abstained = False

        else:
            answer = (
                "Insufficient evidence to determine the requested configuration."
            )
            abstained = True

        return {
            "answer": answer,
            "abstained": abstained,
            "language": "English",
        }


class FakeAnswerValidator:
    def validate(self, answer, evidence_package, generation_result):
        return {
            "valid": True,
            "issues": [],
            "warnings": [],
            "checked_evidence_count": evidence_package["evidence_count"],
        }


class FakeResponseFormatter:
    def format(
        self,
        generation_result,
        validation_result,
        evidence_package,
    ):
        status = evidence_package["status"]

        if status in ("uncertain", "no_match"):
            abstained = True
        else:
            abstained = False

        return {
            "answer": generation_result["answer"],
            "sources": [],
            "status": status,
            "validated": validation_result["valid"],
            "abstained": abstained,
            "language": generation_result["language"],
        }


class FakeDocumentRetrievalPipeline:
    def __init__(self):
        self.called_with = None

    def retrieve(self, query, top_k, candidate_limit):
        self.called_with = {
            "query": query,
            "top_k": top_k,
            "candidate_limit": candidate_limit,
        }

        return {
            "query": query,
            "results": [
                {
                    "document": {
                        "content_type": "page_chunk",
                        "chunk_id": "chunk_001",
                        "content": "The pump requires regular inspection.",
                        "document": "pump_manual.pdf",
                        "page_number": 5,
                    }
                }
            ],
            "result_count": 1,
            "retrieval": {
                "candidate_limit": candidate_limit or 50,
                "faiss_page_chunks": 1,
                "bm25_page_chunks": 1,
                "fused_page_chunks": 1,
            },
        }


class FakeDocumentEvidenceBuilder:
    def build(self, retrieval_result):
        return {
            "query": retrieval_result["query"],
            "answerable": True,
            "evidence_count": 1,
            "evidence": [
                {
                    "chunk_id": "chunk_001",
                    "content": "The pump requires regular inspection.",
                    "document": "pump_manual.pdf",
                    "page_number": 5,
                }
            ],
            "retrieval": retrieval_result["retrieval"],
        }


class FakeDocumentAnswerGenerator:
    def generate(self, question, evidence_package):
        return {
            "answer": (
                "The pump requires regular inspection. "
                "Source: pump_manual.pdf, page 5."
            ),
            "language": "English",
            "used_evidence": True,
            "abstained": False,
        }


class FakeTextEvidenceValidator:
    def validate(self, answer_result, evidence_package):
        return {
            "valid": True,
            "issues": [],
            "warnings": [],
            "evidence_count": evidence_package["evidence_count"],
        }


class FakeConstraintExtractor:
    def extract(self, query):
        return {}


class TestRAGPipeline(unittest.TestCase):

    # ---------------------------------------------------------
    # Existing structured lookup tests
    # ---------------------------------------------------------

    def create_pipeline(self, status):
        retrieval = FakeRetrievalPipeline(status)

        pipeline = RAGPipeline(
            retrieval_pipeline=retrieval,
            evidence_builder=FakeEvidenceBuilder(),
            answer_generator=FakeAnswerGenerator(),
            answer_validator=FakeAnswerValidator(),
            response_formatter=FakeResponseFormatter(),
        )

        return pipeline, retrieval

    def test_unique_match(self):
        pipeline, retrieval = self.create_pipeline("unique_match")

        result = pipeline.run(
            query="What is the stator part number for a 100 HP motor?",
            constraints={"horsepower": 100},
        )

        self.assertEqual(result["status"], "unique_match")
        self.assertFalse(result["abstained"])
        self.assertTrue(result["validated"])
        self.assertEqual(result["evidence_count"], 1)
        self.assertEqual(result["uncertain_count"], 0)

        self.assertEqual(
            retrieval.called_with["constraints"],
            {"horsepower": 100},
        )

        print("\nUnique match test: PASSED")

    def test_multiple_matches(self):
        pipeline, retrieval = self.create_pipeline("multiple_matches")

        result = pipeline.run(
            query="Find motors matching 75 HP and 460 V.",
            constraints={"horsepower": 75, "voltage": 460},
        )

        self.assertEqual(result["status"], "multiple_matches")
        self.assertFalse(result["abstained"])
        self.assertEqual(result["evidence_count"], 2)

        print("\nMultiple matches test: PASSED")

    def test_uncertain_evidence(self):
        pipeline, retrieval = self.create_pipeline("uncertain")

        result = pipeline.run(
            query="Find the motor configuration.",
            constraints={"horsepower": 100},
        )

        self.assertEqual(result["status"], "uncertain")
        self.assertTrue(result["abstained"])
        self.assertEqual(result["evidence_count"], 0)
        self.assertEqual(result["uncertain_count"], 1)

        print("\nUncertain evidence test: PASSED")

    def test_no_match(self):
        pipeline, retrieval = self.create_pipeline("no_match")

        result = pipeline.run(
            query="Find a motor with 999 HP.",
            constraints={"horsepower": 999},
        )

        self.assertEqual(result["status"], "no_match")
        self.assertTrue(result["abstained"])
        self.assertEqual(result["evidence_count"], 0)
        self.assertEqual(result["uncertain_count"], 0)

        print("\nNo match test: PASSED")

    def test_invalid_query(self):
        pipeline, retrieval = self.create_pipeline("unique_match")

        with self.assertRaises(ValueError):
            pipeline.run(query="   ")

        print("\nInvalid query test: PASSED")

    # ---------------------------------------------------------
    # Document QA integration tests
    # ---------------------------------------------------------

    def create_document_pipeline(self):
        structured_retrieval = FakeRetrievalPipeline("unique_match")
        document_retrieval = FakeDocumentRetrievalPipeline()

        pipeline = RAGPipeline(
            retrieval_pipeline=structured_retrieval,
            evidence_builder=FakeEvidenceBuilder(),
            answer_generator=FakeAnswerGenerator(),
            answer_validator=FakeAnswerValidator(),
            response_formatter=FakeResponseFormatter(),
            constraint_extractor=FakeConstraintExtractor(),
            document_retrieval_pipeline=document_retrieval,
            document_evidence_builder=FakeDocumentEvidenceBuilder(),
            document_answer_generator=FakeDocumentAnswerGenerator(),
            text_evidence_validator=FakeTextEvidenceValidator(),
        )

        return pipeline, structured_retrieval, document_retrieval

    def test_document_qa_route(self):
        pipeline, structured, document = self.create_document_pipeline()

        result = pipeline.run(
            query="How do I maintain this pump?"
        )

        self.assertEqual(result["route"], "document_qa")
        self.assertEqual(result["status"], "success")
        self.assertFalse(result["abstained"])
        self.assertTrue(result["validated"])
        self.assertEqual(result["evidence_count"], 1)

        self.assertIsNone(structured.called_with)

        self.assertEqual(
            document.called_with["query"],
            "How do I maintain this pump?",
        )

        print("\nDocument QA route test: PASSED")

    def test_document_qa_passes_retrieval_parameters(self):
        pipeline, _, document = self.create_document_pipeline()

        pipeline.run(
            query="Explain the pump installation procedure.",
            top_k=7,
            candidate_limit=30,
        )

        self.assertEqual(
            document.called_with,
            {
                "query": "Explain the pump installation procedure.",
                "top_k": 7,
                "candidate_limit": 30,
            },
        )

        print("\nDocument QA retrieval parameters test: PASSED")

    def test_structured_lookup_route_is_preserved(self):
        pipeline, structured, document = self.create_document_pipeline()

        result = pipeline.run(
            query="What is the stator part number?",
            constraints={"horsepower": 100},
        )

        self.assertEqual(result["route"], "structured_lookup")
        self.assertEqual(result["status"], "unique_match")

        self.assertIsNotNone(structured.called_with)
        self.assertIsNone(document.called_with)

        print("\nStructured lookup routing test: PASSED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
