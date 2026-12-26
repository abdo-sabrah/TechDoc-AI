
from pathlib import Path

import pymupdf

from techdoc_ai.ingestion.document_models import (
    ProcessedDocument,
    ProcessedPage,
)
from techdoc_ai.ingestion.language_detector import analyze_language


def process_pdf(file_path: str | Path) -> ProcessedDocument:
    """
    Extract text and page-level information from a PDF.
    Preserve every page and analyze its language composition.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("The provided file is not a PDF.")

    with pymupdf.open(file_path) as pdf:
        document = ProcessedDocument.from_path(
            file_path,
            total_pages=len(pdf),
        )

        for page_number, pdf_page in enumerate(pdf, start=1):
            page_text = pdf_page.get_text("text").strip()
            language_info = analyze_language(page_text)

            page = ProcessedPage(
                page_number=page_number,
                text=page_text,
                language=language_info["language"],
                extraction_method="pymupdf",
                metadata={
                    "has_text": bool(page_text),
                    "character_count": len(page_text),
                    "width": pdf_page.rect.width,
                    "height": pdf_page.rect.height,
                    "arabic_count": language_info["arabic_count"],
                    "latin_count": language_info["latin_count"],
                    "arabic_ratio": language_info["arabic_ratio"],
                    "english_ratio": language_info["english_ratio"],
                },
            )

            document.pages.append(page)

    return document
