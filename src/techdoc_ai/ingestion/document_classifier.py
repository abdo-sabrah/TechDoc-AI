
from collections import Counter

from techdoc_ai.ingestion.document_models import ProcessedDocument


def classify_document(document: ProcessedDocument) -> dict:
    """
    Classify a document using page-level language statistics.

    Document type:
        arabic: Arabic pages dominate, with no English pages.
        english: English pages dominate, with no Arabic pages.
        bilingual: Both Arabic and English pages are present.
        mixed: Only mixed-language pages are present.
        unknown: No language could be identified.
    """

    page_languages = [
        page.language for page in document.pages
    ]

    language_counts = Counter(page_languages)

    arabic_pages = language_counts.get("arabic", 0)
    english_pages = language_counts.get("english", 0)
    mixed_pages = language_counts.get("mixed", 0)
    unknown_pages = language_counts.get("unknown", 0)

    if arabic_pages > 0 and english_pages > 0:
        document_type = "bilingual"

    elif arabic_pages > 0:
        document_type = "arabic"

    elif english_pages > 0:
        document_type = "english"

    elif mixed_pages > 0:
        document_type = "mixed"

    else:
        document_type = "unknown"

    dominant_counts = {
        "arabic": arabic_pages,
        "english": english_pages,
        "mixed": mixed_pages,
    }

    dominant_language = max(
        dominant_counts,
        key=dominant_counts.get,
    )

    if dominant_counts[dominant_language] == 0:
        dominant_language = "unknown"

    return {
        "document_type": document_type,
        "dominant_language": dominant_language,
        "total_pages": len(document.pages),
        "arabic_pages": arabic_pages,
        "english_pages": english_pages,
        "mixed_pages": mixed_pages,
        "unknown_pages": unknown_pages,
        "language_distribution": dict(language_counts),
    }
