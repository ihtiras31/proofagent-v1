"""Second-stage retrieval rerankers (Cross-Encoder and deterministic lexical fallback)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from proofagent.config import detect_device
from proofagent.rag.bm25 import tokenize_text

if TYPE_CHECKING:
    from proofagent.rag.retriever import RetrievalResult


class Reranker(Protocol):
    """Protocol for second-stage query-document rerankers."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int = 4,
    ) -> list[RetrievalResult]:
        """Score candidate results jointly with the query and return top_k."""
        ...


class LexicalOverlapReranker:
    """Fast pure-Python token + bigram overlap reranker for CI and offline testing."""

    @staticmethod
    def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
        return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int = 4,
    ) -> list[RetrievalResult]:
        if not candidates or top_k <= 0:
            return []

        q_tokens = tokenize_text(query)
        q_set = set(q_tokens)
        q_bigrams = self._bigrams(q_tokens)

        scored: list[RetrievalResult] = []
        for item in candidates:
            d_tokens = tokenize_text(item.chunk.text)
            d_set = set(d_tokens)
            d_bigrams = self._bigrams(d_tokens)

            unigram_overlap = len(q_set & d_set) / max(len(q_set), 1)
            bigram_overlap = (
                len(q_bigrams & d_bigrams) / max(len(q_bigrams), 1) if q_bigrams else 0.0
            )
            combined = round(
                (0.65 * unigram_overlap) + (0.35 * bigram_overlap) + (0.1 * item.score),
                6,
            )
            scored.append(item.model_copy(update={"rerank_score": combined}))

        scored.sort(key=lambda r: (-(r.rerank_score or 0.0), -r.score, r.chunk.chunk_id))
        return scored[:top_k]


class CrossEncoderReranker:
    """Lazy-loading multilingual Cross-Encoder reranker via sentence-transformers."""

    def __init__(
        self,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device or detect_device()
        self._model: Any = None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for CrossEncoderReranker. "
                "Install with: uv sync --extra local-llm"
            ) from exc
        self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int = 4,
    ) -> list[RetrievalResult]:
        if not candidates or top_k <= 0:
            return []

        model = self._ensure_loaded()
        pairs = [(query, item.chunk.text) for item in candidates]
        raw_scores = model.predict(pairs, show_progress_bar=False)
        rescored = [
            item.model_copy(update={"rerank_score": round(float(score), 6)})
            for item, score in zip(candidates, raw_scores, strict=True)
        ]
        rescored.sort(key=lambda r: (-(r.rerank_score or 0.0), -r.score, r.chunk.chunk_id))
        return rescored[:top_k]
