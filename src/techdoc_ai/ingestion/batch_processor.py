
from pathlib import Path

from techdoc_ai.ingestion.pdf_processor import process_pdf
from techdoc_ai.ingestion.document_classifier import classify_document


RAW_DATA_DIR = Path("data/raw")


def process_dataset() -> tuple[list[dict], list[dict]]:
    """
    Process all PDFs and collect document-level and page-level data.

    Preserve complete page text, language information, and source metadata.
    """

    document_records = []
    page_records = []

    pdf_files = sorted(RAW_DATA_DIR.rglob("*.pdf"))

    print(f"Discovered {len(pdf_files)} PDF files.")

    for index, pdf_path in enumerate(pdf_files, start=1):
        print(
            f"\n[{index}/{len(pdf_files)}] "
            f"Processing: {pdf_path.name}"
        )

        try:
            document = process_pdf(pdf_path)
            classification = classify_document(document)

            document_records.append({
                "filename": document.filename,
                "source_path": document.source_path,
                "original_folder": pdf_path.parent.name,
                "total_pages": document.total_pages,
                "extracted_pages": document.extracted_pages,
                "extracted_characters": document.extracted_characters,
                **classification,
            })

            for page in document.pages:
                page_records.append({
                    "filename": document.filename,
                    "source_path": document.source_path,
                    "page_number": page.page_number,
                    "page_text": page.text,
                    "language": page.language,
                    "character_count": page.metadata["character_count"],
                    "has_text": page.metadata["has_text"],
                    "arabic_count": page.metadata["arabic_count"],
                    "latin_count": page.metadata["latin_count"],
                    "arabic_ratio": page.metadata["arabic_ratio"],
                    "english_ratio": page.metadata["english_ratio"],
                    "width": page.metadata["width"],
                    "height": page.metadata["height"],
                    "extraction_method": page.extraction_method,
                })

            print(
                f"  Pages: {document.total_pages} | "
                f"Characters: {document.extracted_characters:,} | "
                f"Type: {classification['document_type']} | "
                f"Language: {classification['dominant_language']}"
            )

        except Exception as error:
            print(f"  ERROR: {error}")

    return document_records, page_records
