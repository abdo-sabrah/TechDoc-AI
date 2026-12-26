
from pathlib import Path

import pymupdf


def extract_page_blocks(
    file_path: str | Path,
    page_number: int,
) -> list[dict]:
    """
    Extract text blocks with their spatial coordinates.

    Page numbers are 1-based.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("The provided file is not a PDF.")

    if page_number < 1:
        raise ValueError("Page number must be at least 1.")

    blocks = []

    with pymupdf.open(file_path) as pdf:
        if page_number > len(pdf):
            raise ValueError(
                f"Page {page_number} does not exist. "
                f"Document has {len(pdf)} pages."
            )

        page = pdf[page_number - 1]

        for block_number, block in enumerate(
            page.get_text("dict")["blocks"],
            start=1,
        ):
            if block.get("type") != 0:
                continue

            lines = []

            for line in block.get("lines", []):
                spans = [
                    span["text"]
                    for span in line.get("spans", [])
                ]

                line_text = "".join(spans).strip()

                if line_text:
                    lines.append(line_text)

            block_text = "\n".join(lines).strip()

            if not block_text:
                continue

            blocks.append({
                "block_number": block_number,
                "page_number": page_number,
                "text": block_text,
                "bbox": tuple(block["bbox"]),
                "width": block["bbox"][2] - block["bbox"][0],
                "height": block["bbox"][3] - block["bbox"][1],
            })

    return blocks
