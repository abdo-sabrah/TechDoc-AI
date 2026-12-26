
def assign_words_to_cells(page, grid: dict) -> list[dict]:
    """
    Assign PDF words to reconstructed geometric cells.

    Uses word-center coordinates.

    Original word text and coordinates are preserved.
    """

    cells = [
        {
            **cell,
            "words": [],
        }
        for cell in grid["cells"]
    ]

    horizontal = grid["horizontal_boundaries"]
    vertical = grid["vertical_boundaries"]

    row_count = grid["row_count"]
    column_count = grid["column_count"]

    for word in page.get_text("words"):

        x0, y0, x1, y1 = word[:4]
        text = word[4]

        center_x = (x0 + x1) / 2
        center_y = (y0 + y1) / 2

        row_index = next(
            (
                i
                for i in range(row_count)
                if horizontal[i] <= center_y < horizontal[i + 1]
            ),
            None,
        )

        column_index = next(
            (
                i
                for i in range(column_count)
                if vertical[i] <= center_x < vertical[i + 1]
            ),
            None,
        )

        if row_index is None or column_index is None:
            continue

        cell_index = (
            row_index * column_count + column_index
        )

        cells[cell_index]["words"].append({
            "text": text,
            "bbox": (x0, y0, x1, y1),
            "block_number": word[5],
            "line_number": word[6],
            "word_number": word[7],
        })

    for cell in cells:

        cell["words"].sort(
            key=lambda item: (
                item["bbox"][1],
                item["bbox"][0],
            )
        )

        cell["text"] = " ".join(
            word["text"] for word in cell["words"]
        )

        cell["word_count"] = len(cell["words"])

    return cells
