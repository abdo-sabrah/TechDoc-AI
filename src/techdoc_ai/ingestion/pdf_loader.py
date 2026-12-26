
from pathlib import Path

import fitz
from langchain_core.documents import Document


def load_pdf(file_path: str | Path) -> list[Document]:
    """
    Extract text from a PDF and return one LangChain Document per page.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("The provided file is not a PDF.")

    documents = []

    with fitz.open(file_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            page_text = page.get_text("text").strip()

            if not page_text:
                continue

            document = Document(
                page_content=page_text,
                metadata={
                    "source": file_path.name,
                    "file_path": str(file_path.resolve()),
                    "page": page_number,
                },
            )

            documents.append(document)

    return documents
