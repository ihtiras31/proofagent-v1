"""Tests for GitHub repo indexer, document viewer, and slash-safe deletion."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from proofagent.api import create_app
from proofagent.models import MockLLMBackend
from proofagent.rag import (
    HashEmbedder,
    HybridRetriever,
    fetch_github_repo_chunks,
    parse_github_repo,
)


def test_parse_github_repo_validation() -> None:
    assert parse_github_repo("octocat/hello-world") == ("octocat", "hello-world")
    assert parse_github_repo("https://github.com/octocat/hello-world.git") == (
        "octocat",
        "hello-world",
    )
    with pytest.raises(ValueError):
        parse_github_repo("https://gitlab.com/octocat/hello-world")
    with pytest.raises(ValueError):
        parse_github_repo("onlyonepart")


def test_fetch_github_repo_chunks_with_mock_transport() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://api.github.com/repos/acme/demo":
            return httpx.Response(200, json={"default_branch": "main"})
        if url == "https://api.github.com/repos/acme/demo/git/trees/main?recursive=1":
            return httpx.Response(
                200,
                json={
                    "tree": [
                        {"path": "src/main.py", "type": "blob", "size": 200},
                        {"path": "README.md", "type": "blob", "size": 150},
                        {"path": "node_modules/pkg/index.py", "type": "blob", "size": 100},
                        {"path": "logo.png", "type": "blob", "size": 500},
                    ]
                },
            )
        if url == "https://raw.githubusercontent.com/acme/demo/main/README.md":
            return httpx.Response(200, text="# Demo Repo\nProofAgent indexes README first.")
        if url == "https://raw.githubusercontent.com/acme/demo/main/src/main.py":
            return httpx.Response(200, text="def hello():\n    return 'world'\n")
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    chunks, sources = fetch_github_repo_chunks("acme/demo", max_files=10, transport=transport)

    assert sources == ["acme/demo:README.md", "acme/demo:src/main.py"]
    assert len(chunks) == 2
    assert chunks[0].page_or_line == "L1-L2"


def test_api_document_viewer_and_slash_safe_delete(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_fetch(repo: str, **kwargs: object) -> tuple[list, list[str]]:
        from proofagent.rag import DocumentChunk

        return (
            [
                DocumentChunk(
                    chunk_id="acme/demo:README.md::chunk_0",
                    source="acme/demo:README.md",
                    page_or_line="L1-L3",
                    text="Demo repository ingested via GitHub API.",
                )
            ],
            ["acme/demo:README.md"],
        )

    monkeypatch.setattr("proofagent.api.app.fetch_github_repo_chunks", _fake_fetch)

    retriever = HybridRetriever(embedder=HashEmbedder())
    app = create_app(llm=MockLLMBackend(), retriever=retriever)
    client = TestClient(app)

    ingest_res = client.post("/ingest/github", json={"repo": "acme/demo", "max_files": 5})
    assert ingest_res.status_code == 200
    assert ingest_res.json()["sources"] == ["acme/demo:README.md"]

    view_res = client.get("/documents/view", params={"source": "acme/demo:README.md"})
    assert view_res.status_code == 200
    assert view_res.json()["chunks"][0]["page_or_line"] == "L1-L3"

    del_res = client.delete("/documents", params={"source": "acme/demo:README.md"})
    assert del_res.status_code == 200
    assert del_res.json()["removed_chunks"] == 1

    # Also verify /documents/view returns 404 after removal
    missing_res = client.get("/documents/view", params={"source": "acme/demo:README.md"})
    assert missing_res.status_code == 404
    assert json.loads(missing_res.text)["detail"]
