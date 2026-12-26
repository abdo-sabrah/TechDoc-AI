
from pathlib import Path

from techdoc_ai.ingestion.pdf_processor import process_pdf


PDF_PATH = Path(
    "data/raw/arabic/10_pentair_hydromatic_arabic_pump_manual.pdf"
)


def main():
    document = process_pdf(PDF_PATH)

    print("\nDOCUMENT INFORMATION")
    print("-" * 65)
    print(f"Filename: {document.filename}")
    print(f"Total pages: {document.total_pages}")
    print(f"Processed pages: {document.extracted_pages}")
    print(f"Extracted characters: {document.extracted_characters}")

    print("\nPAGE LANGUAGE STATISTICS")
    print("-" * 65)

    for page in document.pages:
        metadata = page.metadata

        print(
            f"Page {page.page_number:2} | "
            f"Language: {page.language:7} | "
            f"Arabic: {metadata['arabic_ratio']:.1%} | "
            f"Latin: {metadata['english_ratio']:.1%} | "
            f"Characters: {metadata['character_count']}"
        )


if __name__ == "__main__":
    main()
