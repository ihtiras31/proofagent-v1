"""Tests for AST-safe python_calc, SSRF-guarded fetch_url, and ToolRegistry."""

import pytest

from proofagent.agent.tools import ToolRegistry, fetch_url, python_calc
from proofagent.rag import DocumentChunk, HashEmbedder, HybridRetriever


def test_python_calc_safe_arithmetic() -> None:
    assert python_calc("2 * 3 + sqrt(16)") == "10"
    assert python_calc("round(1/61 + 1/62, 5)") == "0.03252"
    assert python_calc("-5 + abs(-3)") == "-2"


def test_python_calc_blocks_unsafe_expressions() -> None:
    with pytest.raises(ValueError):
        python_calc("__import__('os').system('ls')")

    with pytest.raises(ValueError, match="Exponent"):
        python_calc("10 ** 100000")

    with pytest.raises(ValueError):
        python_calc("(lambda x: x)(5)")

    with pytest.raises(ValueError):
        python_calc("True + 1")


@pytest.mark.parametrize(
    "blocked_url",
    [
        "file:///etc/passwd",
        "http://localhost:8000/secret",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
        "http://192.168.1.1/",
        "ftp://example.com/file",
    ],
)
def test_fetch_url_blocks_ssrf_and_unsafe_schemes(blocked_url: str) -> None:
    with pytest.raises(ValueError, match="Blocked"):
        fetch_url(blocked_url)


def test_tool_registry_search_docs_and_calc() -> None:
    retriever = HybridRetriever(embedder=HashEmbedder())
    retriever.add_chunks(
        [
            DocumentChunk(
                chunk_id="doc.md::chunk_0",
                source="doc.md",
                page_or_line="L1-L2",
                text="RRF smoothing constant k equals 60.",
            )
        ]
    )
    registry = ToolRegistry(retriever=retriever, top_k=2)

    obs_docs, hits = registry.execute("search_docs", {"query": "smoothing constant 60"})
    assert len(hits) == 1
    assert "[doc.md | L1-L2]" in obs_docs

    obs_calc, calc_hits = registry.execute("python_calc", {"expression": "1/61 + 1/62"})
    assert "0.03252" in obs_calc
    assert calc_hits == []

    obs_unknown, _ = registry.execute("shell_exec", {})
    assert "Unknown tool" in obs_unknown
