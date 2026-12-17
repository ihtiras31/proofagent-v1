"""Document loading and line/page-aware text chunking utilities."""

from pathlib import Path

from pydantic import BaseModel
from pypdf import PdfReader

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt", ".py", ".pdf"})


class DocumentChunk(BaseModel):
    """A single chunk of a source document with provenance metadata."""

    chunk_id: str
    source: str
    page_or_line: str
    text: str


def _validate_chunk_params(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if overlap < 0:
        raise ValueError(f"overlap must be non-negative, got {overlap}")
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be strictly smaller than chunk_size ({chunk_size})"
        )


def _split_text_windows(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int, str]]:
    """Split text into sliding (start_idx, end_idx, chunk_text) windows."""
    step = chunk_size - overlap
    windows: list[tuple[int, int, str]] = []
    n = len(text)
    start = 0

    while start < n:
        end = min(start + chunk_size, n)
        snippet = text[start:end].strip()
        if snippet:
            windows.append((start, end, snippet))
        if end >= n:
            break
        start += step

    return windows


def load_and_chunk_file(
    path: Path,
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[DocumentChunk]:
    """Load a supported document (.md, .txt, .py, .pdf) and split it into overlapping chunks."""
    _validate_chunk_params(chunk_size, overlap)

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{suffix}' for {path.name}")

    chunks: list[DocumentChunk] = []
    chunk_counter = 0

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if not page_text:
                continue
            for _, _, snippet in _split_text_windows(page_text, chunk_size, overlap):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{path.name}::chunk_{chunk_counter}",
                        source=path.name,
                        page_or_line=f"p.{page_num}",
                        text=snippet,
                    )
                )
                chunk_counter += 1
        return chunks

    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return []

    for start, end, snippet in _split_text_windows(text, chunk_size, overlap):
        start_line = text[:start].count("\n") + 1
        end_line = text[: max(start, end - 1)].count("\n") + 1
        chunks.append(
            DocumentChunk(
                chunk_id=f"{path.name}::chunk_{chunk_counter}",
                source=path.name,
                page_or_line=f"L{start_line}-L{end_line}",
                text=snippet,
            )
        )
        chunk_counter += 1

    return chunks


def load_directory(
    directory: Path,
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[DocumentChunk]:
    """Recursively load and chunk all supported files inside a directory in sorted order."""
    _validate_chunk_params(chunk_size, overlap)
    if not directory.exists():
        return []

    all_chunks: list[DocumentChunk] = []
    files = sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    for file_path in files:
        all_chunks.extend(load_and_chunk_file(file_path, chunk_size=chunk_size, overlap=overlap))

    return all_chunks
