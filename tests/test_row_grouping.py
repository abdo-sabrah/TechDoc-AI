
from pathlib import Path

import pymupdf


PDF_PATH = Path(
    "data/raw/arabic/10_pentair_hydromatic_arabic_pump_manual.pdf"
)

# (page number, minimum y, maximum y)
REGIONS = [
    (8, 315, 450),
    (9, 55, 440),
    (11, 95, 270),
    (11, 295, 570),
]

Y_TOLERANCE = 2.5


def group_words_into_rows(words):
    """
    Group words whose vertical positions are sufficiently close.
    """

    words = sorted(words, key=lambda word: word[1])

    rows = []

    for word in words:
        x0, y0, x1, y1, text = word[:5]

        if not rows:
            rows.append([word])
            continue

        previous_y = sum(
            item[1] for item in rows[-1]
        ) / len(rows[-1])

        if abs(y0 - previous_y) <= Y_TOLERANCE:
            rows[-1].append(word)
        else:
            rows.append([word])

    return rows


def main():
    with pymupdf.open(PDF_PATH) as pdf:

        for page_number, min_y, max_y in REGIONS:

            page = pdf[page_number - 1]

            words = page.get_text("words")

            selected_words = [
                word
                for word in words
                if min_y <= word[1] <= max_y
            ]

            rows = group_words_into_rows(selected_words)

            print("\n" + "=" * 100)
            print(
                f"PAGE {page_number} | "
                f"Y RANGE {min_y}-{max_y}"
            )
            print(f"Words: {len(selected_words)}")
            print(f"Grouped rows: {len(rows)}")
            print("=" * 100)

            for row_number, row in enumerate(rows, start=1):

                row = sorted(
                    row,
                    key=lambda word: word[0],
                    reverse=True,
                )

                row_y = sum(
                    word[1] for word in row
                ) / len(row)

                values = [
                    f"{word[0]:.1f}:{word[4]}"
                    for word in row
                ]

                print(
                    f"ROW {row_number:02d} "
                    f"| y={row_y:.1f} | "
                    + " | ".join(values)
                )


if __name__ == "__main__":
    main()
