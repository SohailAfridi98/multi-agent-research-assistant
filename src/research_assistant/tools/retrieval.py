"""Hybrid FAISS + BM25 retriever for PDF research mode."""

from collections.abc import Callable
from functools import lru_cache
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from research_assistant.agents.researcher import SearchFn
from research_assistant.schemas.evidence import SourceEvidence
from research_assistant.tools.pdf_reader import DocumentChunk

EmbedFn = Callable[[list[str]], np.ndarray]


@lru_cache(maxsize=2)
def _load_embedding_model(model_name: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def _default_embed_fn(model_name: str = "BAAI/bge-small-en-v1.5") -> EmbedFn:
    model = _load_embedding_model(model_name)

    def _encode(texts: list[str]) -> np.ndarray:
        vectors = model.encode(texts, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)

    return _encode


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


class HybridRetriever:
    """Combines FAISS semantic search and BM25 keyword search via RRF."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        embed_fn: EmbedFn | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot build HybridRetriever from an empty chunk list.")

        self.chunks = chunks
        self._embed_fn = embed_fn if embed_fn is not None else _default_embed_fn()

        texts = [c.text for c in chunks]
        embeddings = _normalize_rows(self._embed_fn(texts))
        dim = int(embeddings.shape[1])

        self._index: Any = faiss.IndexFlatIP(dim)
        self._index.add(embeddings)

        tokenized = [t.lower().split() for t in texts]
        self._bm25 = BM25Okapi(tokenized)

    def search(self, query: str, top_k: int = 5) -> list[SourceEvidence]:
        """Retrieve top_k chunks ranked by Reciprocal Rank Fusion (FAISS + BM25)."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query must not be empty.")

        limit = min(top_k, len(self.chunks))
        query_vec = _normalize_rows(self._embed_fn([cleaned]))
        _, faiss_indices = self._index.search(query_vec, limit)
        faiss_ranked = [int(i) for i in faiss_indices[0] if 0 <= i < len(self.chunks)]

        bm25_scores = self._bm25.get_scores(cleaned.lower().split())
        bm25_ranked = [
            int(i) for i in np.argsort(bm25_scores)[::-1][:limit] if bm25_scores[i] > 0
        ]

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(faiss_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank)
        for rank, idx in enumerate(bm25_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank)

        ordered = sorted(rrf_scores.items(), key=lambda pair: pair[1], reverse=True)[:limit]
        if not ordered:
            ordered = [(idx, 0.0) for idx in faiss_ranked[:limit]]

        max_rrf = ordered[0][1] if ordered and ordered[0][1] > 0 else 1.0
        results: list[SourceEvidence] = []
        for idx, score in ordered:
            chunk = self.chunks[idx]
            results.append(
                SourceEvidence(
                    url=f"pdf://{chunk.source}#page={chunk.page}",
                    title=f"{chunk.source} (page {chunk.page})",
                    snippet=chunk.text,
                    credibility_score=round(min(1.0, max(0.5, score / max_rrf)), 2),
                )
            )
        return results

    def as_search_fn(self, top_k: int = 5) -> SearchFn:
        """Return a SearchFn callable compatible with the LangGraph workflow."""

        def _search(query: str) -> list[SourceEvidence]:
            return self.search(query=query, top_k=top_k)

        return _search
