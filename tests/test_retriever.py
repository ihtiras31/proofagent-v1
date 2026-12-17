"""Tests for RRF HybridRetriever, embedders, and index persistence."""

from pathlib import Path

import numpy as np
import pytest

from proofagent.config import PROJECT_ROOT
from proofagent.rag import (
    DocumentChunk,
    HashEmbedder,
    HybridRetriever,
    load_directory,
)


class _ControlledEmbedder:
    """Custom embedder returning deterministic vectors for exact RRF math checks."""

    def embed(self, texts: list[str]) -> np.ndarray:
        mapping = {
            "alpha doc": [1.0, 0.0],
            "beta doc": [0.8, 0.6],
            "gamma doc": [0.0, 1.0],
            "alpha query": [0.75, 0.65],
        }
        rows = [mapping.get(t, [0.0, 0.0]) for t in texts]
        arr = np.asarray(rows, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return arr / norms


def test_exact_rrf_score_fusion() -> None:
    retriever = HybridRetriever(embedder=_ControlledEmbedder(), rrf_k=60)
    chunks = [
        DocumentChunk(chunk_id="c0", source="a.md", page_or_line="L1-L2", text="alpha doc"),
        DocumentChunk(chunk_id="c1", source="b.md", page_or_line="L1-L2", text="beta doc"),
        DocumentChunk(chunk_id="c2", source="c.md", page_or_line="L1-L2", text="gamma doc"),
    ]
    assert retriever.add_chunks(chunks) == 3

    results = retriever.search("alpha query", top_k=3)
    by_id = {r.chunk.chunk_id: r for r in results}

    # c0: BM25 rank 1 ("alpha"), Dense rank 2 (dot=0.75 < beta's 0.8*0.75+0.6*0.65=0.99)
    assert by_id["c0"].bm25_rank == 1
    assert by_id["c0"].dense_rank == 2
    assert by_id["c0"].score == pytest.approx((1.0 / 61.0) + (1.0 / 62.0), rel=1e-6)

    # c1: no BM25 match, Dense rank 1
    assert by_id["c1"].bm25_rank is None
    assert by_id["c1"].dense_rank == 1
    assert by_id["c1"].score == pytest.approx(1.0 / 61.0, rel=1e-6)

    # c0 combined RRF beats c1 dense-only RRF
    assert results[0].chunk.chunk_id == "c0"
    assert results[1].chunk.chunk_id == "c1"


def test_sample_docs_retrieval_accuracy() -> None:
    chunks = load_directory(PROJECT_ROOT / "data" / "sample_docs")
    retriever = HybridRetriever(embedder=HashEmbedder())
    retriever.add_chunks(chunks)

    rag_hits = retriever.search("Reciprocal Rank Fusion smoothing constant k=60", top_k=3)
    assert any(hit.chunk.source == "01_hybrid_rag_architecture.md" for hit in rag_hits)

    mem_hits = retriever.search("Apple Silicon unified memory gc.collect empty_cache", top_k=3)
    assert any(hit.chunk.source == "02_local_llm_inference.md" for hit in mem_hits)


def test_empty_index_and_blank_query_safety() -> None:
    retriever = HybridRetriever(embedder=HashEmbedder())
    assert retriever.search("anything", top_k=4) == []

    retriever.add_chunks(
        [DocumentChunk(chunk_id="c0", source="doc.txt", page_or_line="L1-L1", text="hello world")]
    )
    assert retriever.search("   ", top_k=4) == []
    assert retriever.search("hello", top_k=0) == []


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    retriever = HybridRetriever(embedder=HashEmbedder())
    chunks = [
        DocumentChunk(
            chunk_id="tr.md::chunk_0",
            source="tr.md",
            page_or_line="L1-L2",
            text="İstanbul verisi ve ışık hızında yerel yapay zeka çıkarımı.",
        ),
        DocumentChunk(
            chunk_id="en.md::chunk_0",
            source="en.md",
            page_or_line="L1-L2",
            text="AST-safe calculator blocks unsafe Python expressions.",
        ),
    ]
    retriever.add_chunks(chunks)

    index_dir = tmp_path / "index"
    retriever.save(index_dir)

    restored = HybridRetriever.load(index_dir, embedder=HashEmbedder())
    assert len(restored.chunks) == 2

    tr_hits = restored.search("istanbul IŞIK çıkarımı", top_k=1)
    assert len(tr_hits) == 1
    assert tr_hits[0].chunk.source == "tr.md"
