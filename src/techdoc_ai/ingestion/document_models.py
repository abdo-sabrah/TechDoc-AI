
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ExtractedTable:
    """A table extracted from a document page."""

    page_number: int
    rows: list[list[str]] = field(default_factory=list)
    bbox: tuple[float, float, float, float] | None = None
    extraction_method: str = "unknown"
    confidence: float | None = None


@dataclass
class ExtractedImage:
    """An image or diagram extracted from a document page."""

    page_number: int
    image_path: str | None = None
    bbox: tuple[float, float, float, float] | None = None
    image_type: str = "unknown"


@dataclass
class ProcessedPage:
    """All extracted information associated with one PDF page."""

    page_number: int
    text: str = ""
    language: str = "unknown"
    tables: list[ExtractedTable] = field(default_factory=list)
    images: list[ExtractedImage] = field(default_factory=list)
    extraction_method: str = "text"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProcessedDocument:
    """The complete processed representation of a document."""

    source_path: str
    filename: str
    total_pages: int
    pages: list[ProcessedPage] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def extracted_pages(self) -> int:
        return len(self.pages)

    @property
    def extracted_characters(self) -> int:
        return sum(len(page.text) for page in self.pages)

    @classmethod
    def from_path(cls, path: str | Path, total_pages: int):
        path = Path(path)

        return cls(
            source_path=str(path.resolve()),
            filename=path.name,
            total_pages=total_pages,
        )
