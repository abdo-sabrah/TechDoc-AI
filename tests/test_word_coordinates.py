
from pathlib import Path

import pymupdf


PDF_PATH = Path(
    "data/raw/arabic/10_pentair_hydromatic_arabic_pump_manual.pdf"
)

PAGES_TO_TEST = [8, 9, 11]


def main():
    with pymupdf.open(PDF_PATH) as pdf:

        for page_number in PAGES_TO_TEST:
            page = pdf[page_number - 1]

            words = page.get_text("words")

            print("\n" + "=" * 90)
            print(f"PAGE {page_number}")
            print("=" * 90)

            print(f"Total words: {len(words)}")

            for word in words[:100]:
                x0, y0, x1, y1, text = word[:5]

                print(
                    f"x={x0:7.1f} | "
                    f"y={y0:7.1f} | "
                    f"text={text}"
                )


if __name__ == "__main__":
    main()
