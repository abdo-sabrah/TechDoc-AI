
from pathlib import Path

from techdoc_ai.ingestion.pdf_processor import process_pdf
from techdoc_ai.ingestion.document_classifier import classify_document


PDF_PATH = Path(
    "data/raw/arabic/10_pentair_hydromatic_arabic_pump_manual.pdf"
)


def main():
    document = process_pdf(PDF_PATH)

    classification = classify_document(document)

    print("\nDOCUMENT LANGUAGE CLASSIFICATION")
    print("=" * 50)

    for key, value in classification.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
