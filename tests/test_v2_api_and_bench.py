"""Tests for v2 streaming API, document management, benchmark correctness, and LoRA status."""

import json

from fastapi.testclient import TestClient

from proofagent.api import create_app
from proofagent.config import PROJECT_ROOT
from proofagent.eval import BenchmarkRunner
from proofagent.models import MockLLMBackend
from proofagent.rag import HashEmbedder, HybridRetriever, LexicalOverlapReranker


def _v2_mock_factory(model_name: str, abstain_all: bool = False) -> MockLLMBackend:
    def _respond(messages: list[dict[str, str]]) -> str:
        system = messages[0]["content"]
        user = messages[-1]["content"]
        if "verification auditor" in system.lower():
            return json.dumps(
                {
                    "claims": [
                        {
                            "claim": "RRF uses smoothing constant k = 60.",
                            "status": "SUPPORTED",
                            "evidence_quote": "smoothing constant",
                            "source": "01_hybrid_rag_architecture.md",
                        }
                    ]
                }
            )
        if abstain_all:
            return json.dumps(
                {
                    "thought": "Always abstain.",
                    "action": "final_answer",
                    "answer": "Insufficient evidence.",
                    "abstained": True,
                }
            )
        if "Tool observation:" not in user:
            return json.dumps(
                {
                    "thought": "Search docs.",
                    "action": "search_docs",
                    "args": {"query": messages[-1]["content"]},
                }
            )
        return json.dumps(
            {
                "thought": "Answer from observation.",
                "action": "final_answer",
                "answer": "RRF uses smoothing constant k = 60 and yields 0.03252.",
                "abstained": False,
            }
        )

    return MockLLMBackend(model_name=model_name, response_fn=_respond)


def test_api_v2_documents_crud_stream_benchmark_latest_and_lora() -> None:
    retriever = HybridRetriever(embedder=HashEmbedder(), reranker=LexicalOverlapReranker())
    app = create_app(
        llm=_v2_mock_factory("mock-1.5b"),
        retriever=retriever,
        backend_factory=_v2_mock_factory,
    )
    client = TestClient(app)

    # 1. Documents list, delete, reset
    docs_res = client.get("/documents")
    assert docs_res.status_code == 200
    assert len(docs_res.json()["documents"]) == 4

    del_res = client.delete("/documents/01_hybrid_rag_architecture.md")
    assert del_res.status_code == 200
    assert del_res.json()["removed_chunks"] >= 1
    assert len(del_res.json()["documents"]) == 3

    reset_res = client.post("/documents/reset")
    assert reset_res.status_code == 200
    assert len(reset_res.json()["documents"]) == 4

    # 2. SSE streaming endpoint
    stream_res = client.post(
        "/ask/stream",
        json={
            "question": "What smoothing constant is used in RRF?",
            "chat_history": [{"role": "user", "content": "Hello"}],
            "enable_self_correction": True,
        },
    )
    assert stream_res.status_code == 200
    assert "text/event-stream" in stream_res.headers["content-type"]

    events = [
        json.loads(line[6:])
        for line in stream_res.text.splitlines()
        if line.startswith("data: ")
    ]
    event_types = [e["type"] for e in events]
    assert "status" in event_types
    assert "step" in event_types
    assert event_types[-1] == "final"
    assert events[-1]["response"]["audit"]["faithfulness_score"] == 100.0

    # 3. Latest benchmark & LoRA status endpoints
    latest_res = client.get("/benchmark/latest")
    assert latest_res.status_code == 200
    assert "available" in latest_res.json()

    lora_res = client.get("/lora/status")
    assert lora_res.status_code == 200
    assert "available" in lora_res.json()


def test_benchmark_penalizes_over_abstention_in_answer_correctness() -> None:
    retriever = HybridRetriever(embedder=HashEmbedder(), reranker=LexicalOverlapReranker())
    runner = BenchmarkRunner(
        retriever=retriever,
        backend_factory=lambda name: _v2_mock_factory(name, abstain_all=True),
    )
    summaries = runner.run(
        models=["over-abstainer"],
        dataset_path=PROJECT_ROOT / "data" / "eval" / "golden_dataset.json",
        docs_dir=PROJECT_ROOT / "data" / "sample_docs",
    )

    assert len(summaries) == 1
    assert summaries[0].trap_abstention_pct == 100.0
    assert summaries[0].faithfulness_pct == 100.0
    assert summaries[0].answer_correctness_pct == 0.0
