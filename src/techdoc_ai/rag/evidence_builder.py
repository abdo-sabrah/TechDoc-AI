
import re
from typing import Any


class EvidenceBuilder:
    """
    Build structured, traceable evidence from hybrid retrieval results.

    Only confirmed matching records are included as answer evidence.
    Uncertain records are preserved separately for clarification.
    """

    @staticmethod
    def _resolve_source_value(*values):
        """Return the first value that is not None or empty."""
        for value in values:
            if value is not None and value != "":
                return value
        return None

    @staticmethod
    def _extract_row_from_record_id(record_id):
        """Extract a row number from IDs such as page_9_table_1_row_3."""
        if not record_id:
            return None

        match = re.search(r"_row_(\d+)$", str(record_id))
        return int(match.group(1)) if match else None

    def build(self, retrieval_result: dict[str, Any]) -> dict[str, Any]:
        """Convert hybrid retrieval results into an evidence package."""

        if not isinstance(retrieval_result, dict):
            raise TypeError("retrieval_result must be a dictionary.")

        required_fields = {
            "query",
            "status",
            "matches",
            "uncertain",
            "rejected",
        }

        missing_fields = required_fields - retrieval_result.keys()

        if missing_fields:
            raise ValueError(
                f"Missing retrieval result fields: {sorted(missing_fields)}"
            )

        status = retrieval_result["status"]

        if status not in {
            "unique_match",
            "multiple_matches",
            "uncertain",
            "no_match",
        }:
            raise ValueError(f"Unsupported retrieval status: {status}")

        matches = retrieval_result["matches"]
        uncertain = retrieval_result["uncertain"]

        if not isinstance(matches, list):
            raise ValueError("matches must be a list.")

        if not isinstance(uncertain, list):
            raise ValueError("uncertain must be a list.")

        evidence_records = []

        for item in matches:
            if not isinstance(item, dict):
                raise ValueError("A confirmed match must be a dictionary.")

            record = item.get("record")

            if not isinstance(record, dict):
                raise ValueError(
                    "A confirmed match does not contain a valid record."
                )

            attributes = record.get("attributes", {})
            source = record.get("source", {})
            metadata = record.get("metadata", {})

            if not isinstance(attributes, dict):
                raise ValueError("Record attributes must be a dictionary.")

            if not isinstance(source, dict):
                raise ValueError("Record source must be a dictionary.")

            if not isinstance(metadata, dict):
                metadata = {}

            record_id = item.get("record_id") or record.get("record_id")

            document = self._resolve_source_value(
                source.get("document"),
                source.get("filename"),
                record.get("document"),
                metadata.get("document"),
            )

            page = self._resolve_source_value(
                source.get("page"),
                source.get("page_number"),
                record.get("page_number"),
                metadata.get("page_number"),
            )

            table = self._resolve_source_value(
                source.get("table"),
                source.get("table_id"),
                record.get("table_id"),
                metadata.get("table_id"),
            )

            row = self._resolve_source_value(
                source.get("row"),
                source.get("table_row"),
                record.get("table_row"),
                metadata.get("table_row"),
            )

            # Fallback: structured record IDs contain the original row.
            if row is None:
                row = self._extract_row_from_record_id(record_id)

            evidence = {
                "record_id": record_id,
                "attributes": attributes.copy(),
                "source": {
                    "document": document,
                    "page": page,
                    "table": table,
                    "row": row,
                    "page_number": page,
                    "table_id": table,
                    "table_row": row,
                },
                "retrieval_evidence": item.get(
                    "retrieval_evidence", {}
                ),
            }

            evidence_records.append(evidence)

        uncertain_records = []

        for item in uncertain:
            if not isinstance(item, dict):
                raise ValueError("An uncertain match must be a dictionary.")

            record = item.get("record", {})

            if not isinstance(record, dict):
                record = {}

            attributes = record.get("attributes", {})
            source = record.get("source", {})

            if not isinstance(attributes, dict):
                attributes = {}

            if not isinstance(source, dict):
                source = {}

            uncertain_records.append({
                "record_id": item.get("record_id"),
                "attributes": attributes.copy(),
                "source": source.copy(),
                "reason": item.get("reasons", []),
            })

        if status == "unique_match" and len(evidence_records) != 1:
            raise ValueError(
                "unique_match must contain exactly one confirmed record."
            )

        if status == "multiple_matches" and len(evidence_records) < 2:
            raise ValueError(
                "multiple_matches must contain at least two confirmed records."
            )

        return {
            "query": retrieval_result["query"],
            "status": status,
            "answerable": status in {
                "unique_match",
                "multiple_matches",
            },
            "evidence_count": len(evidence_records),
            "evidence": evidence_records,
            "uncertain_count": len(uncertain_records),
            "uncertain_evidence": uncertain_records,
        }
