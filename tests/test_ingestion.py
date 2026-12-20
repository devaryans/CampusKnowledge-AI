import pytest
from app.ingestion import chunk_pages

def test_chunk_pages_preserves_source_and_page():
    pages = [{"text": "one two three four five six seven", "source": "notes.pdf", "page": 3}]
    chunks = chunk_pages(pages, chunk_size=4, overlap=1)
    assert chunks[0].source == "notes.pdf"
    assert chunks[0].page == 3
    assert chunks[0].text == "one two three four"
    assert chunks[1].text == "four five six seven"

def test_chunk_validation():
    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=5, overlap=5)
