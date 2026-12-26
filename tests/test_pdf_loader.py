
import fitz
import pytest

from techdoc_ai.ingestion.pdf_loader import load_pdf


def test_load_pdf_extracts_pages_and_metadata(tmp_path):
    pdf_path = tmp_path / "sample.pdf"

    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Industrial pump manual")
        pdf.save(pdf_path)

    documents = load_pdf(pdf_path)

    assert len(documents) == 1
    assert documents[0].page_content == "Industrial pump manual"
    assert documents[0].metadata["source"] == "sample.pdf"
    assert documents[0].metadata["page"] == 1
    assert documents[0].metadata["file_path"] == str(pdf_path.resolve())


def test_load_pdf_skips_empty_pages(tmp_path):
    pdf_path = tmp_path / "empty_page.pdf"

    with fitz.open() as pdf:
        pdf.new_page()
        page = pdf.new_page()
        page.insert_text((72, 72), "Page with text")
        pdf.save(pdf_path)

    documents = load_pdf(pdf_path)

    assert len(documents) == 1
    assert documents[0].page_content == "Page with text"
    assert documents[0].metadata["page"] == 2


def test_load_pdf_raises_error_for_missing_file(tmp_path):
    pdf_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        load_pdf(pdf_path)


def test_load_pdf_rejects_non_pdf_file(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Not a PDF")

    with pytest.raises(ValueError, match="not a PDF"):
        load_pdf(file_path)
