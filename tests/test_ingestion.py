import pytest

from app.ingestion import chunk_pages, extract_pdf_pages


def test_chunk_pages_preserves_source_and_page():
    pages = [
        {
            "text": "one two three four five six seven",
            "source": "notes.pdf",
            "page": 3,
        }
    ]
    chunks = chunk_pages(pages, chunk_size=4, overlap=1)

    assert chunks[0].source == "notes.pdf"
    assert chunks[0].page == 3
    assert chunks[0].text == "one two three four"
    assert chunks[1].text == "four five six seven"


def test_chunk_validation():
    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=5, overlap=5)


def test_empty_pages_are_skipped():
    pages = [
        {"text": "   ", "source": "blank.pdf", "page": 1},
        {"text": "useful text", "source": "notes.pdf", "page": 2},
    ]

    chunks = chunk_pages(pages, chunk_size=10, overlap=0)

    assert len(chunks) == 1
    assert chunks[0].text == "useful text"
    assert chunks[0].source == "notes.pdf"


def test_pdf_extraction_normalizes_whitespace(monkeypatch):
    class FakePage:
        def extract_text(self):
            return "First line\n\n   second line\tthird line"

    class FakeReader:
        is_encrypted = False
        pages = [FakePage()]

    monkeypatch.setattr("app.ingestion.PdfReader", lambda _stream: FakeReader())

    pages = extract_pdf_pages(b"fake-pdf-bytes", "sample.pdf")

    assert pages == [
        {
            "text": "First line second line third line",
            "source": "sample.pdf",
            "page": 1,
        }
    ]


def test_empty_pdf_bytes_are_rejected():
    with pytest.raises(ValueError, match="empty"):
        extract_pdf_pages(b"", "empty.pdf")
