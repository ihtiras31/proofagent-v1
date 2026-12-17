"""Multilingual dense embedders and Reciprocal Rank Fusion (RRF) Hybrid Retriever."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel

from proofagent.config import detect_device
from proofagent.rag.bm25 import BM25Index, tokenize_text
from proofagent.rag.loader import DocumentChunk
from proofagent.rag.reranker import Reranker


class Embedder(Protocol):
    """Protocol for text embedding backends returning L2-normalized float32 arrays."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into a 2D array of shape (len(texts), dim)."""
        ...


class HashEmbedder:
    """Deterministic feature-hashing embedder for lightweight CI and offline tests."""

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = tokenize_text(text)
            if not tokens:
                continue
            for token in tokens:
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self.dim
                sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
                matrix[row_idx, bucket] += sign
            norm = float(np.linalg.norm(matrix[row_idx]))
            if norm > 0.0:
                matrix[row_idx] /= norm
        return matrix


class SentenceTransformerEmbedder:
    """Lazy-loading multilingual SentenceTransformer embedder."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device or detect_device()
        self._model: Any = None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Install local ML dependencies with: uv sync --extra local-llm"
            ) from exc

        self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._ensure_loaded()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class RetrievalResult(BaseModel):
    """A retrieved chunk enriched with RRF score, path ranks, and optional rerank score."""

    chunk: DocumentChunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None


class HybridRetriever:
    """Combines BM25 lexical search, dense similarity via RRF, and optional Cross-Encoder."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        rrf_k: int = 60,
        reranker: Reranker | None = None,
        candidate_pool: int = 10,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError(f"rrf_k must be positive, got {rrf_k}")
        if candidate_pool <= 0:
            raise ValueError(f"candidate_pool must be positive, got {candidate_pool}")
        self.embedder: Embedder = embedder or HashEmbedder()
        self.rrf_k = rrf_k
        self.reranker = reranker
        self.candidate_pool = candidate_pool
        self.chunks: list[DocumentChunk] = []
        self._bm25 = BM25Index()
        self._embeddings: np.ndarray | None = None

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Index new DocumentChunk items into both BM25 and dense vector stores."""
        if not chunks:
            return 0

        new_vectors = np.asarray(
            self.embedder.embed([c.text for c in chunks]),
            dtype=np.float32,
        )
        self.chunks.extend(chunks)
        if self._embeddings is None or self._embeddings.size == 0:
            self._embeddings = new_vectors
        else:
            self._embeddings = np.vstack([self._embeddings, new_vectors])

        self._bm25.fit([c.text for c in self.chunks])
        return len(chunks)

    def list_documents(self) -> list[dict[str, Any]]:
        """List unique indexed document sources and their chunk counts."""
        counts = Counter(chunk.source for chunk in self.chunks)
        return [
            {"source": source, "chunk_count": counts[source]}
            for source in sorted(counts)
        ]

    def get_document_chunks(self, source: str) -> list[DocumentChunk]:
        """Return all indexed chunks belonging to `source` in order."""
        return [chunk for chunk in self.chunks if chunk.source == source]

    def remove_document(self, source: str) -> int:
        """Remove all chunks belonging to `source` and keep BM25/embeddings synchronized."""
        keep_indices = [idx for idx, c in enumerate(self.chunks) if c.source != source]
        removed = len(self.chunks) - len(keep_indices)
        if removed == 0:
            return 0

        self.chunks = [self.chunks[idx] for idx in keep_indices]
        if not self.chunks:
            self._embeddings = None
            self._bm25 = BM25Index()
            return removed

        if self._embeddings is not None and self._embeddings.size > 0:
            self._embeddings = self._embeddings[keep_indices]
        self._bm25.fit([c.text for c in self.chunks])
        return removed

    def clear(self) -> None:
        """Clear all indexed chunks, embeddings, and BM25 state."""
        self.chunks = []
        self._embeddings = None
        self._bm25 = BM25Index()

    def search(self, query: str, top_k: int = 4) -> list[RetrievalResult]:
        """Search indexed chunks using RRF and optional second-stage reranking."""
        if not self.chunks or not query.strip() or top_k <= 0:
            return []

        bm25_scores = self._bm25.score(query)
        bm25_sorted = sorted(
            ((idx, sc) for idx, sc in enumerate(bm25_scores) if sc > 0.0),
            key=lambda item: (-item[1], item[0]),
        )
        bm25_ranks: dict[int, int] = {
            idx: rank for rank, (idx, _) in enumerate(bm25_sorted, start=1)
        }

        dense_ranks: dict[int, int] = {}
        if self._embeddings is not None and self._embeddings.size > 0:
            query_vec = np.asarray(self.embedder.embed([query]), dtype=np.float32)
            if query_vec.shape[0] == 1 and query_vec.shape[1] == self._embeddings.shape[1]:
                sims = self._embeddings @ query_vec[0]
                dense_sorted = sorted(
                    ((idx, float(sim)) for idx, sim in enumerate(sims) if sim > 0.0),
                    key=lambda item: (-item[1], item[0]),
                )
                dense_ranks = {
                    idx: rank for rank, (idx, _) in enumerate(dense_sorted, start=1)
                }

        candidate_indices = set(bm25_ranks) | set(dense_ranks)
        if not candidate_indices:
            return []

        scored: list[tuple[int, float, int | None, int | None]] = []
        for idx in candidate_indices:
            b_rank = bm25_ranks.get(idx)
            d_rank = dense_ranks.get(idx)
            rrf_score = 0.0
            if b_rank is not None:
                rrf_score += 1.0 / (self.rrf_k + b_rank)
            if d_rank is not None:
                rrf_score += 1.0 / (self.rrf_k + d_rank)
            scored.append((idx, rrf_score, b_rank, d_rank))

        scored.sort(key=lambda item: (-item[1], item[0]))

        pool_size = max(top_k, self.candidate_pool) if self.reranker is not None else top_k
        candidates = [
            RetrievalResult(
                chunk=self.chunks[idx],
                score=rrf_score,
                bm25_rank=b_rank,
                dense_rank=d_rank,
            )
            for idx, rrf_score, b_rank, d_rank in scored[:pool_size]
        ]

        if self.reranker is not None and candidates:
            return self.reranker.rerank(query, candidates, top_k=top_k)
        return candidates[:top_k]

    def save(self, index_dir: Path) -> None:
        """Persist chunks (JSON) and dense embeddings (.npz) to disk."""
        index_dir.mkdir(parents=True, exist_ok=True)
        chunks_payload = [chunk.model_dump() for chunk in self.chunks]
        (index_dir / "chunks.json").write_text(
            json.dumps(chunks_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        embeddings = (
            self._embeddings
            if self._embeddings is not None
            else np.zeros((0, 0), dtype=np.float32)
        )
        np.savez_compressed(index_dir / "embeddings.npz", embeddings=embeddings)

    @classmethod
    def load(
        cls,
        index_dir: Path,
        embedder: Embedder | None = None,
        rrf_k: int = 60,
        reranker: Reranker | None = None,
    ) -> "HybridRetriever":
        """Restore a persisted HybridRetriever from disk."""
        chunks_path = index_dir / "chunks.json"
        embeddings_path = index_dir / "embeddings.npz"
        if not chunks_path.exists() or not embeddings_path.exists():
            raise FileNotFoundError(f"Index files not found in {index_dir}")

        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        retriever = cls(embedder=embedder, rrf_k=rrf_k, reranker=reranker)
        retriever.chunks = [DocumentChunk.model_validate(item) for item in raw_chunks]

        with np.load(embeddings_path) as data:
            loaded_embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        retriever._embeddings = loaded_embeddings if loaded_embeddings.size > 0 else None
        retriever._bm25.fit([c.text for c in retriever.chunks])
        return retriever
