
from pathlib import Path

from techdoc_ai.ingestion.layout_extractor import extract_page_blocks


PDF_PATH = Path(
    "data/raw/arabic/10_pentair_hydromatic_arabic_pump_manual.pdf"
)


def main():
    pages_to_test = [8, 9, 10, 11]

    for page_number in pages_to_test:
        blocks = extract_page_blocks(
            PDF_PATH,
            page_number,
        )

        print("\n" + "=" * 70)
        print(f"PAGE {page_number}")
        print("=" * 70)

        print(f"Extracted text blocks: {len(blocks)}")

        for block in blocks:
            print(
                f"\nBlock {block['block_number']} | "
                f"BBox: {block['bbox']} | "
                f"Width: {block['width']:.1f} | "
                f"Height: {block['height']:.1f}"
            )

            print(block["text"][:500])


if __name__ == "__main__":
    main()
