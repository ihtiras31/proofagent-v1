"""FastAPI endpoint and Web UI integration tests using MockLLMBackend."""

import json

from fastapi.testclient import TestClient

from proofagent.api import create_app
from proofagent.models import MockLLMBackend
from proofagent.rag import HashEmbedder, HybridRetriever


def _mock_factory(model_name: str) -> MockLLMBackend:
    def _respond(messages: list[dict[str, str]]) -> str:
        system = messages[0]["content"]
        user = messages[-1]["content"]
        if "verification auditor" in system.lower():
            return json.dumps(
                {
                    "claims": [
                        {
                            "claim": "Reciprocal Rank Fusion uses smoothing constant k = 60.",
                            "status": "SUPPORTED",
                            "evidence_quote": "smoothing constant",
                            "source": "01_hybrid_rag_architecture.md",
                        }
                    ]
                }
            )
        if "Tool observation:" not in user:
            return json.dumps(
                {
                    "thought": "Search docs first.",
                    "action": "search_docs",
                    "args": {"query": messages[1]["content"]},
                }
            )
        if "revenue" in messages[1]["content"].lower():
            return json.dumps(
                {
                    "thought": "Not found.",
                    "action": "final_answer",
                    "answer": "Insufficient evidence in the knowledge base.",
                    "abstained": True,
                }
            )
        return json.dumps(
            {
                "thought": "Answer from retrieved evidence.",
                "action": "final_answer",
                "answer": "Reciprocal Rank Fusion uses smoothing constant k = 60.",
                "abstained": False,
            }
        )

    return MockLLMBackend(model_name=model_name, response_fn=_respond)


def test_api_health_ui_ingest_ask_and_benchmark() -> None:
    retriever = HybridRetriever(embedder=HashEmbedder())
    app = create_app(
        llm=_mock_factory("mock-1.5b"),
        retriever=retriever,
        backend_factory=_mock_factory,
    )
    client = TestClient(app)

    # 1. Health check
    health_res = client.get("/health")
    assert health_res.status_code == 200
    health_data = health_res.json()
    assert health_data["status"] == "ok"
    assert health_data["indexed_chunks"] >= 4

    # 2. Web UI root
    ui_res = client.get("/")
    assert ui_res.status_code == 200
    assert "ProofAgent" in ui_res.text

    # 3. JSON Ingest + Multipart Ingest
    ingest_json = client.post(
        "/ingest",
        json={"source": "turkish_note.md", "text": "İstanbul yerel yapay zeka testi."},
    )
    assert ingest_json.status_code == 200
    assert ingest_json.json()["added_chunks"] == 1

    ingest_file = client.post(
        "/ingest",
        files=[("files", ("extra.txt", b"Extra uploaded knowledge chunk.", "text/plain"))],
    )
    assert ingest_file.status_code == 200
    assert ingest_file.json()["added_chunks"] == 1

    # 4. Ask with Claim-Level Audit
    ask_res = client.post(
        "/ask",
        json={"question": "What smoothing constant k is used in RRF?"},
    )
    assert ask_res.status_code == 200
    ask_data = ask_res.json()
    assert ask_data["abstained"] is False
    assert ask_data["audit"]["faithfulness_score"] == 100.0
    assert len(ask_data["steps"]) == 2

    # 5. Benchmark endpoint
    bench_res = client.post(
        "/benchmark",
        json={"models": ["mock-0.5b", "mock-1.5b"]},
    )
    assert bench_res.status_code == 200
    bench_data = bench_res.json()
    assert len(bench_data["results"]) == 2
    assert "| `mock-0.5b` |" in bench_data["markdown"]
