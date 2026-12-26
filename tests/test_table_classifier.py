
import json
from pathlib import Path

from techdoc_ai.ingestion.table_classifier import (
    classify_table,
)


DATA_DIR = Path("data/processed")

EXPECTED_TYPES = {
    1: "parts_list",
    2: "parts_list",
    3: "parts_list",
    4: "motor_configuration",
}


def main():

    print("=" * 70)
    print("AUTOMATIC TABLE CLASSIFICATION")
    print("=" * 70)

    results = []

    for table_index in range(1, 5):

        path = DATA_DIR / (
            f"page8_table_{table_index}_structure.json"
        )

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            table = json.load(file)

        result = classify_table(table)

        expected_type = EXPECTED_TYPES[table_index]
        passed = result["table_type"] == expected_type

        results.append({
            "table_index": table_index,
            "expected_type": expected_type,
            "predicted_type": result["table_type"],
            "confidence": result["confidence"],
            "passed": passed,
            "matched_evidence": result["matched_evidence"],
        })

        print(f"\nTABLE {table_index}")
        print("-" * 50)
        print("Expected:", expected_type)
        print("Predicted:", result["table_type"])
        print("Confidence:", result["confidence"])
        print("Matched evidence:", result["matched_evidence"])
        print("Result:", "PASS" if passed else "FAIL")

    output_path = DATA_DIR / (
        "page8_table_classification_report.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4,
        )

    passed_count = sum(
        result["passed"]
        for result in results
    )

    print("\n" + "=" * 70)
    print(f"CLASSIFICATION ACCURACY: {passed_count}/4")
    print("Report saved:", output_path)
    print("=" * 70)

    if passed_count != len(EXPECTED_TYPES):
        raise SystemExit(
            "Some table classifications failed."
        )


if __name__ == "__main__":
    main()
