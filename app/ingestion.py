from dataclasses import dataclass
from io import BytesIO
from typing import Iterable
import re
from pypdf import PdfReader

@dataclass
class TextChunk:
    text: str
    source: str
    page: int
    chunk_id: str

def extract_pdf_pages(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract non-empty page text while retaining page-level provenance."""
    reader = PdfReader(BytesIO(file_bytes))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = re.sub(r"\\s+", " ", page.extract_text() or "").strip()
        if text:
            pages.append({"text": text, "source": filename, "page": page_number})
    return pages

def chunk_pages(pages: Iterable[dict], chunk_size: int = 900, overlap: int = 160) -> list[TextChunk]:
    """Split each page into overlapping word windows; retain page metadata."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    chunks = []
    for page in pages:
        words = page["text"].split()
        step = chunk_size - overlap
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + chunk_size]).strip()
            if piece:
                idx = len(chunks)
                chunks.append(TextChunk(piece, page["source"], int(page["page"]),
                                        f"{page['source']}::p{page['page']}::c{idx}"))
            if start + chunk_size >= len(words):
                break
    return chunks
