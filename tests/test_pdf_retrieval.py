from pathlib import Path

import numpy as np
import pymupdf
import pytest

from research_assistant.tools.pdf_reader import chunk_text, load_and_chunk_pdf
from research_assistant.tools.retrieval import HybridRetriever


def _create_sample_pdf(path: Path) -> None:
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "Prompt injection is a critical vulnerability in tool-using LLM agents.",
    )
    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        "FAISS provides fast vector similarity search while BM25 handles exact keywords.",
    )
    doc.save(path)
    doc.close()


def _fake_embed_fn(texts: list[str]) -> np.ndarray:
    """Lightweight deterministic 3D bag-of-keywords embedder for offline tests."""
    vectors = []
    for t in texts:
        lower = t.lower()
        vectors.append(
            [
                float("prompt" in lower or "injection" in lower),
                float("faiss" in lower or "bm25" in lower or "vector" in lower),
                1.0,
            ]
        )
    return np.asarray(vectors, dtype=np.float32)


def test_chunk_text_validates_and_overlaps() -> None:
    pieces = chunk_text("word " * 50, chunk_size=60, overlap=10)
    assert len(pieces) > 1
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, overlap=10)


def test_load_and_chunk_pdf_extracts_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    _create_sample_pdf(pdf_path)

    chunks = load_and_chunk_pdf(pdf_path)

    assert len(chunks) == 2
    assert chunks[0].page == 1
    assert "Prompt injection" in chunks[0].text
    assert chunks[1].page == 2
    assert "FAISS" in chunks[1].text


def test_hybrid_retriever_ranks_relevant_pdf_chunk(tmp_path: Path) -> None:
    pdf_path = tmp_path / "research.pdf"
    _create_sample_pdf(pdf_path)
    chunks = load_and_chunk_pdf(pdf_path)

    retriever = HybridRetriever(chunks=chunks, embed_fn=_fake_embed_fn)
    search_fn = retriever.as_search_fn(top_k=2)

    results = search_fn("FAISS vector search")

    assert len(results) == 2
    assert results[0].url == "pdf://research.pdf#page=2"
    assert "FAISS" in results[0].snippet
