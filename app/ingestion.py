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
    """Extract non-empty PDF page text while retaining page-level provenance."""
    if not file_bytes:
        raise ValueError(f"{filename} is empty.")

    try:
        reader = PdfReader(BytesIO(file_bytes))
        if reader.is_encrypted:
            try:
                decryption_result = reader.decrypt("")
                if decryption_result == 0:
                    raise ValueError("empty-password decryption was rejected")
            except Exception as exc:
                raise ValueError(
                    f"{filename} is password-protected and could not be opened."
                ) from exc
    except Exception as exc:
        raise ValueError(f"{filename} is not a readable PDF: {exc}") from exc

    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        # Use a single backslash: the regex must match whitespace characters.
        page_text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
        if page_text:
            pages.append(
                {"text": page_text, "source": filename, "page": page_number}
            )
    return pages


def chunk_pages(
    pages: Iterable[dict],
    chunk_size: int = 900,
    overlap: int = 160,
) -> list[TextChunk]:
    """Split pages into overlapping word windows and preserve page metadata."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")

    chunks = []
    for page in pages:
        text = str(page.get("text", "")).strip()
        if not text:
            continue

        source = str(page.get("source", "unknown"))
        page_number = int(page.get("page", 1))
        words = text.split()
        step = chunk_size - overlap

        for start in range(0, len(words), step):
            piece = " ".join(words[start : start + chunk_size]).strip()
            if piece:
                chunk_number = len(chunks)
                chunks.append(
                    TextChunk(
                        text=piece,
                        source=source,
                        page=page_number,
                        chunk_id=(
                            f"{source}::p{page_number}::c{chunk_number}"
                        ),
                    )
                )
            if start + chunk_size >= len(words):
                break

    return chunks
