
from pathlib import Path

import pymupdf


def extract_axis_aligned_lines(
    page,
    coordinate_tolerance: float = 1.0,
    minimum_length: float = 3.0,
    merge_gap: float = 2.0,
) -> dict:
    """
    Extract and consolidate horizontal and vertical vector lines.
    """

    horizontal = []
    vertical = []

    for drawing in page.get_drawings():
        for item in drawing["items"]:

            if item[0] != "l":
                continue

            p1, p2 = item[1], item[2]

            dx = abs(p2.x - p1.x)
            dy = abs(p2.y - p1.y)

            if dy <= coordinate_tolerance and dx >= minimum_length:
                horizontal.append({
                    "coordinate": (p1.y + p2.y) / 2,
                    "start": min(p1.x, p2.x),
                    "end": max(p1.x, p2.x),
                })

            elif dx <= coordinate_tolerance and dy >= minimum_length:
                vertical.append({
                    "coordinate": (p1.x + p2.x) / 2,
                    "start": min(p1.y, p2.y),
                    "end": max(p1.y, p2.y),
                })

    horizontal = _merge_collinear_segments(
        horizontal,
        coordinate_tolerance,
        merge_gap,
    )

    vertical = _merge_collinear_segments(
        vertical,
        coordinate_tolerance,
        merge_gap,
    )

    return {
        "horizontal": horizontal,
        "vertical": vertical,
    }


def _merge_collinear_segments(
    segments: list[dict],
    coordinate_tolerance: float,
    merge_gap: float,
) -> list[dict]:
    """
    Merge nearby segments that share approximately the same coordinate.
    """

    if not segments:
        return []

    segments = sorted(
        segments,
        key=lambda item: item["coordinate"],
    )

    coordinate_groups = []

    for segment in segments:

        if not coordinate_groups:
            coordinate_groups.append([segment])
            continue

        current_group = coordinate_groups[-1]

        group_coordinate = sum(
            item["coordinate"] for item in current_group
        ) / len(current_group)

        if abs(segment["coordinate"] - group_coordinate) <= coordinate_tolerance:
            current_group.append(segment)
        else:
            coordinate_groups.append([segment])

    merged = []

    for group in coordinate_groups:

        coordinate = sum(
            item["coordinate"] for item in group
        ) / len(group)

        intervals = sorted(
            (item["start"], item["end"])
            for item in group
        )

        current_start, current_end = intervals[0]

        for start, end in intervals[1:]:

            if start <= current_end + merge_gap:
                current_end = max(current_end, end)

            else:
                merged.append({
                    "coordinate": round(coordinate, 2),
                    "start": round(current_start, 2),
                    "end": round(current_end, 2),
                    "length": round(current_end - current_start, 2),
                })

                current_start, current_end = start, end

        merged.append({
            "coordinate": round(coordinate, 2),
            "start": round(current_start, 2),
            "end": round(current_end, 2),
            "length": round(current_end - current_start, 2),
        })

    return merged


def _lines_intersect(
    horizontal: dict,
    vertical: dict,
    tolerance: float,
) -> bool:
    """
    Check whether a horizontal and vertical line intersect.
    """

    x = vertical["coordinate"]
    y = horizontal["coordinate"]

    horizontal_contains_x = (
        horizontal["start"] - tolerance
        <= x
        <= horizontal["end"] + tolerance
    )

    vertical_contains_y = (
        vertical["start"] - tolerance
        <= y
        <= vertical["end"] + tolerance
    )

    return horizontal_contains_x and vertical_contains_y


def _find_connected_components(
    horizontal: list[dict],
    vertical: list[dict],
    intersection_tolerance: float,
) -> list[dict]:
    """
    Build a bipartite graph of horizontal and vertical lines.

    Lines are connected when they intersect.
    Return connected components containing both orientations.
    """

    horizontal_count = len(horizontal)
    vertical_count = len(vertical)
    total_count = horizontal_count + vertical_count

    adjacency = [[] for _ in range(total_count)]

    for h_index, h_line in enumerate(horizontal):

        for v_index, v_line in enumerate(vertical):

            if _lines_intersect(
                h_line,
                v_line,
                intersection_tolerance,
            ):
                v_node = horizontal_count + v_index

                adjacency[h_index].append(v_node)
                adjacency[v_node].append(h_index)

    visited = set()
    components = []

    for node in range(total_count):

        if node in visited or not adjacency[node]:
            continue

        stack = [node]
        visited.add(node)

        component_horizontal = []
        component_vertical = []

        while stack:

            current = stack.pop()

            if current < horizontal_count:
                component_horizontal.append(horizontal[current])
            else:
                v_index = current - horizontal_count
                component_vertical.append(vertical[v_index])

            for neighbor in adjacency[current]:

                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)

        if component_horizontal and component_vertical:
            components.append({
                "horizontal": component_horizontal,
                "vertical": component_vertical,
            })

    return components


def _refine_bottom_boundary(
    page,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    margin: float = 1.0,
) -> float:
    """
    Extend a candidate region's bottom boundary when text crosses it.

    This handles cases where vertical vector lines end before the
    final row's text.

    The refinement uses word coordinates and restricts the search
    to the candidate's horizontal and vertical extent.
    """

    words = page.get_text("words")

    crossing_words = [
        word
        for word in words
        if (
            x_min <= (word[0] + word[2]) / 2 <= x_max
            and y_min <= word[1] <= y_max
            and word[3] > y_max
        )
    ]

    if not crossing_words:
        return y_max

    refined_bottom = max(
        word[3] for word in crossing_words
    )

    return round(
        max(y_max, refined_bottom + margin),
        2,
    )


def detect_candidate_table_regions(
    page,
    intersection_tolerance: float = 2.0,
    min_horizontal_lines: int = 3,
    min_vertical_lines: int = 3,
) -> list[dict]:
    """
    Detect candidate table regions from connected vector lines.

    Candidate regions are geometric approximations, not final
    table classifications.

    Bottom boundaries are refined using nearby PDF text when
    the final row extends beyond the detected vector geometry.
    """

    lines = extract_axis_aligned_lines(page)

    components = _find_connected_components(
        horizontal=lines["horizontal"],
        vertical=lines["vertical"],
        intersection_tolerance=intersection_tolerance,
    )

    candidates = []

    for component in components:

        horizontal = component["horizontal"]
        vertical = component["vertical"]

        if len(horizontal) < min_horizontal_lines:
            continue

        if len(vertical) < min_vertical_lines:
            continue

        x_coordinates = [
            line["coordinate"] for line in vertical
        ]

        y_coordinates = [
            line["coordinate"] for line in horizontal
        ]

        x_min = min(
            line["start"] for line in horizontal
        )
        x_max = max(
            line["end"] for line in horizontal
        )

        y_min = min(
            line["start"] for line in vertical
        )
        y_max = max(
            line["end"] for line in vertical
        )

        # Refine the bottom boundary using PDF text coordinates.
        y_max = _refine_bottom_boundary(
            page=page,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
        )

        candidates.append({
            "bbox": (
                round(x_min, 2),
                round(y_min, 2),
                round(x_max, 2),
                round(y_max, 2),
            ),
            "horizontal_line_count": len(horizontal),
            "vertical_line_count": len(vertical),
            "width": round(x_max - x_min, 2),
            "height": round(y_max - y_min, 2),
            "horizontal_coordinates": sorted(set(y_coordinates)),
            "vertical_coordinates": sorted(set(x_coordinates)),
        })

    candidates.sort(
        key=lambda item: (
            item["bbox"][1],
            item["bbox"][0],
        )
    )

    return candidates


def inspect_table_regions(
    file_path: str | Path,
    page_numbers: list[int],
) -> None:
    """
    Print candidate table regions for selected PDF pages.

    Page numbers are 1-based.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {file_path}"
        )

    with pymupdf.open(file_path) as pdf:

        for page_number in page_numbers:

            if page_number < 1 or page_number > len(pdf):
                raise ValueError(
                    f"Invalid page number: {page_number}"
                )

            page = pdf[page_number - 1]

            candidates = detect_candidate_table_regions(page)

            print("\n" + "=" * 70)
            print(f"PAGE {page_number}")
            print("=" * 70)

            print("Candidate regions:", len(candidates))

            for index, candidate in enumerate(
                candidates,
                start=1,
            ):
                print(f"\nRegion {index}")
                print("Bounding box:", candidate["bbox"])
                print(
                    "Horizontal boundaries:",
                    candidate["horizontal_line_count"],
                )
                print(
                    "Vertical boundaries:",
                    candidate["vertical_line_count"],
                )
                print(
                    "Dimensions:",
                    candidate["width"],
                    "x",
                    candidate["height"],
                )
