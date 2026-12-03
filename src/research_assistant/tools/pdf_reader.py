"""PDF text extraction and overlapping chunking using PyMuPDF."""

from pathlib import Path

import pymupdf
from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """A single text chunk extracted from a PDF page."""

    chunk_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    page: int = Field(ge=1)
    text: str = Field(min_length=1)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split text into overlapping character windows."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap
    while start < len(cleaned):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks


def load_and_chunk_pdf(
    file_path: str | Path,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[DocumentChunk]:
    """Extract text from a PDF file and return overlapping DocumentChunk items."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    doc_chunks: list[DocumentChunk] = []
    with pymupdf.open(path) as doc:
        for page_idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text")
            pieces = chunk_text(raw_text, chunk_size=chunk_size, overlap=overlap)
            for piece_idx, piece in enumerate(pieces, start=1):
                doc_chunks.append(
                    DocumentChunk(
                        chunk_id=f"{path.name}:p{page_idx}:c{piece_idx}",
                        source=path.name,
                        page=page_idx,
                        text=piece,
                    )
                )
    return doc_chunks
