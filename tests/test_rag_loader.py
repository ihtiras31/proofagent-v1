"""Tests for document loading and chunking."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from proofagent.config import PROJECT_ROOT
from proofagent.rag.loader import DocumentChunk, load_and_chunk_file, load_directory


def test_load_sample_docs_directory() -> None:
    sample_dir = PROJECT_ROOT / "data" / "sample_docs"
    chunks = load_directory(sample_dir, chunk_size=600, overlap=100)

    assert len(chunks) >= 4
    sources = {c.source for c in chunks}
    assert sources == {
        "01_hybrid_rag_architecture.md",
        "02_local_llm_inference.md",
        "03_hallucination_verification.md",
        "04_agent_safety_and_evals.md",
    }
    for chunk in chunks:
        assert isinstance(chunk, DocumentChunk)
        assert chunk.page_or_line.startswith("L")
        assert chunk.chunk_id.startswith(f"{chunk.source}::chunk_")
        assert chunk.text.strip() != ""


def test_overlap_and_line_metadata_on_txt(tmp_path: Path) -> None:
    lines = [f"Line {i:02d}: alpha beta gamma delta" for i in range(1, 15)]
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("\n".join(lines), encoding="utf-8")

    chunks = load_and_chunk_file(txt_file, chunk_size=120, overlap=30)

    assert len(chunks) >= 2
    assert chunks[0].page_or_line.startswith("L1-")
    assert chunks[0].chunk_id == "notes.txt::chunk_0"
    assert chunks[1].chunk_id == "notes.txt::chunk_1"
    # Verify overlap preserves shared boundary content between consecutive chunks
    tail_of_first = chunks[0].text[-20:]
    assert tail_of_first in chunks[1].text


def test_empty_file_and_validation_errors(tmp_path: Path) -> None:
    empty_md = tmp_path / "empty.md"
    empty_md.write_text("   \n\t  ", encoding="utf-8")
    assert load_and_chunk_file(empty_md) == []

    bad_ext = tmp_path / "image.png"
    bad_ext.write_bytes(b"fake")
    with pytest.raises(ValueError, match="Unsupported file extension"):
        load_and_chunk_file(bad_ext)

    with pytest.raises(ValueError, match="overlap"):
        load_and_chunk_file(empty_md, chunk_size=100, overlap=100)


def test_pdf_loading_with_page_metadata(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 mock")

    page1 = MagicMock()
    page1.extract_text.return_value = "First page findings on hybrid RAG."
    page2 = MagicMock()
    page2.extract_text.return_value = ""
    page3 = MagicMock()
    page3.extract_text.return_value = "Third page evaluation benchmark."

    mock_reader = MagicMock()
    mock_reader.pages = [page1, page2, page3]

    with patch("proofagent.rag.loader.PdfReader", return_value=mock_reader):
        chunks = load_and_chunk_file(pdf_path, chunk_size=600, overlap=100)

    assert len(chunks) == 2
    assert chunks[0].page_or_line == "p.1"
    assert chunks[0].text == "First page findings on hybrid RAG."
    assert chunks[1].page_or_line == "p.3"
    assert chunks[1].text == "Third page evaluation benchmark."
