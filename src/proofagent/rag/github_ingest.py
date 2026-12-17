"""Public GitHub repository file fetcher and chunker without full git clone."""

import re
from pathlib import Path
from urllib.parse import urlparse

import httpx

from proofagent.rag.loader import DocumentChunk, _split_text_windows, _validate_chunk_params

_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_ALLOWED_GITHUB_EXTS: frozenset[str] = frozenset({".md", ".py", ".txt"})
_EXCLUDED_DIR_PARTS: frozenset[str] = frozenset(
    {".venv", "venv", "node_modules", "dist", "build", ".git", "__pycache__"}
)


def parse_github_repo(repo_input: str) -> tuple[str, str]:
    """Parse 'owner/repo' or 'https://github.com/owner/repo' into (owner, repo)."""
    raw = repo_input.strip()
    if not raw:
        raise ValueError("GitHub repository input cannot be empty")

    if raw.startswith(("http://", "https://")):
        parsed = urlparse(raw)
        if parsed.netloc.lower() not in {"github.com", "www.github.com"}:
            raise ValueError(f"Only github.com URLs are supported, got '{parsed.netloc}'")
        parts = [p for p in parsed.path.strip("/").split("/") if p]
    else:
        parts = [p for p in raw.strip("/").split("/") if p]

    if len(parts) < 2:
        raise ValueError(f"Invalid GitHub repository format: '{repo_input}'")

    owner, repo = parts[0], parts[1]
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not _SEGMENT_RE.match(owner) or not _SEGMENT_RE.match(repo):
        raise ValueError(f"Invalid GitHub owner or repo name: '{owner}/{repo}'")
    return owner, repo


def _file_priority(path: str) -> tuple[int, str]:
    lower = path.lower()
    if lower == "readme.md" or lower.endswith("/readme.md"):
        return (0, path)
    if lower.startswith("docs/") or lower.endswith(".md"):
        return (1, path)
    if lower.startswith("src/"):
        return (2, path)
    return (3, path)


def fetch_github_repo_chunks(
    repo_input: str,
    max_files: int = 25,
    chunk_size: int = 600,
    overlap: int = 100,
    transport: httpx.BaseTransport | None = None,
) -> tuple[list[DocumentChunk], list[str]]:
    """Fetch .md/.py/.txt files from a public GitHub repo and split into DocumentChunks."""
    _validate_chunk_params(chunk_size, overlap)
    if max_files <= 0 or max_files > 50:
        raise ValueError("max_files must be between 1 and 50")

    owner, repo = parse_github_repo(repo_input)
    headers = {"User-Agent": "ProofAgent/1.0"}

    with httpx.Client(timeout=10.0, transport=transport, headers=headers) as client:
        meta_resp = client.get(f"https://api.github.com/repos/{owner}/{repo}")
        meta_resp.raise_for_status()
        default_branch = str(meta_resp.json().get("default_branch", "main"))

        tree_resp = client.get(
            f"https://api.github.com/repos/{owner}/{repo}/git/trees/{default_branch}?recursive=1"
        )
        tree_resp.raise_for_status()
        tree_items = tree_resp.json().get("tree", [])

        candidates: list[str] = []
        for entry in tree_items:
            if entry.get("type") != "blob":
                continue
            file_path = str(entry.get("path", ""))
            size = int(entry.get("size", 0))
            if size <= 0 or size > 100_000:
                continue
            parts = set(Path(file_path).parts)
            if parts & _EXCLUDED_DIR_PARTS:
                continue
            if Path(file_path).suffix.lower() not in _ALLOWED_GITHUB_EXTS:
                continue
            candidates.append(file_path)

        candidates.sort(key=_file_priority)
        selected = candidates[:max_files]

        chunks: list[DocumentChunk] = []
        ingested_sources: list[str] = []

        for file_path in selected:
            raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{default_branch}/{file_path}"
            file_resp = client.get(raw_url)
            if file_resp.status_code != 200:
                continue
            text = file_resp.text
            if not text.strip():
                continue

            source_label = f"{owner}/{repo}:{file_path}"
            ingested_sources.append(source_label)
            for idx, (start, end, snippet) in enumerate(
                _split_text_windows(text, chunk_size, overlap)
            ):
                start_line = text[:start].count("\n") + 1
                end_line = text[: max(start, end - 1)].count("\n") + 1
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{source_label}::chunk_{idx}",
                        source=source_label,
                        page_or_line=f"L{start_line}-L{end_line}",
                        text=snippet,
                    )
                )

    return chunks, ingested_sources
