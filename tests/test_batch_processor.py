
import json
from pathlib import Path

import pandas as pd

from techdoc_ai.ingestion.batch_processor import process_dataset


OUTPUT_DIR = Path("data/metadata")


def main():
    document_records, page_records = process_dataset()

    if not document_records:
        print("\nNo documents were processed.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    documents_df = pd.DataFrame(document_records)
    pages_df = pd.DataFrame(page_records)

    documents_path = OUTPUT_DIR / "processed_documents.csv"
    pages_path = OUTPUT_DIR / "processed_pages.csv"
    content_path = OUTPUT_DIR / "processed_pages.jsonl"

    # Save document-level metadata
    documents_df.to_csv(
        documents_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Save page-level metadata without duplicating full page text
    metadata_columns = [
        column for column in pages_df.columns
        if column != "page_text"
    ]

    pages_df[metadata_columns].to_csv(
        pages_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Save complete page content and source metadata
    with open(content_path, "w", encoding="utf-8") as file:
        for record in page_records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print("\nBATCH PROCESSING SUMMARY")
    print("=" * 60)

    print(f"Processed documents: {len(documents_df)}")
    print(f"Processed pages: {len(pages_df)}")

    print(f"\nDocument metadata: {documents_path}")
    print(f"Page metadata: {pages_path}")
    print(f"Page content: {content_path}")

    print("\nPage languages:")
    print(pages_df["language"].value_counts())

    print("\nPages with no extractable text:")
    print((~pages_df["has_text"]).sum())

    print("\nPage content validation:")
    print(
        f"Pages with text: "
        f"{pages_df['page_text'].notna().sum()}"
    )
    print(
        f"Total extracted characters: "
        f"{pages_df['character_count'].sum():,}"
    )

    print("\nDocuments with the most mixed-language pages:")
    print(
        documents_df[
            ["filename", "mixed_pages", "english_pages", "arabic_pages"]
        ]
        .sort_values("mixed_pages", ascending=False)
        .head(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
