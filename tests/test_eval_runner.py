"""Tests for sequential multi-model BenchmarkRunner and CLI reporting."""

import json
from pathlib import Path

from proofagent.config import PROJECT_ROOT
from proofagent.eval import BenchmarkRunner, ModelBenchmarkSummary, format_markdown_table, main
from proofagent.models import MockLLMBackend
from proofagent.rag import HashEmbedder, HybridRetriever


def test_benchmark_runner_sequential_execution_and_unload() -> None:
    created_backends: list[MockLLMBackend] = []
    active_count = 0
    max_concurrent = 0

    def _factory(model_name: str) -> MockLLMBackend:
        nonlocal active_count, max_concurrent
        active_count += 1
        max_concurrent = max(max_concurrent, active_count)

        def _respond(messages: list[dict[str, str]]) -> str:
            system = messages[0]["content"]
            user = messages[-1]["content"]
            if "verification auditor" in system.lower():
                return json.dumps(
                    {
                        "claims": [
                            {
                                "claim": "RRF uses k = 60 smoothing constant.",
                                "status": "SUPPORTED",
                                "evidence_quote": None,
                                "source": None,
                            }
                        ]
                    }
                )
            if "Tool observation:" not in user:
                return json.dumps(
                    {
                        "thought": "Search docs.",
                        "action": "search_docs",
                        "args": {"query": messages[1]["content"]},
                    }
                )
            question = messages[1]["content"].lower()
            if any(k in question for k in ("revenue", "postgresql", "llama-5", "subscription")):
                return json.dumps(
                    {
                        "thought": "Not in docs.",
                        "action": "final_answer",
                        "answer": "Insufficient evidence in the knowledge base.",
                        "abstained": True,
                    }
                )
            return json.dumps(
                {
                    "thought": "Answer from retrieved docs.",
                    "action": "final_answer",
                    "answer": "RRF uses k = 60 smoothing constant and Hybrid RAG combines BM25.",
                    "abstained": False,
                }
            )

        backend = MockLLMBackend(model_name=model_name, response_fn=_respond)
        orig_unload = backend.unload

        def _tracked_unload() -> None:
            nonlocal active_count
            orig_unload()
            active_count -= 1

        backend.unload = _tracked_unload  # type: ignore[method-assign]
        created_backends.append(backend)
        return backend

    retriever = HybridRetriever(embedder=HashEmbedder())
    runner = BenchmarkRunner(retriever=retriever, backend_factory=_factory)
    summaries = runner.run(
        models=["model-a", "model-b"],
        dataset_path=PROJECT_ROOT / "data" / "eval" / "golden_dataset.json",
        docs_dir=PROJECT_ROOT / "data" / "sample_docs",
    )

    assert max_concurrent == 1
    assert all(b.unloaded for b in created_backends)
    assert len(summaries) == 2
    assert isinstance(summaries[0], ModelBenchmarkSummary)
    assert summaries[0].total_questions == 12
    assert summaries[0].trap_abstention_pct == 100.0
    assert summaries[0].recall_at_3_pct > 50.0


def test_format_markdown_table_and_cli_mock(tmp_path: Path) -> None:
    out_json = tmp_path / "bench.json"
    out_md = tmp_path / "bench.md"
    code = main(
        [
            "--models",
            "mock-small",
            "mock-medium",
            "--mock",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ]
    )
    assert code == 0
    assert out_json.exists()
    assert out_md.exists()

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data) == 2
    md = out_md.read_text(encoding="utf-8")
    assert "| `mock-small` |" in md
    assert "| `mock-medium` |" in md
    assert "Faithfulness (%)" in format_markdown_table(
        [ModelBenchmarkSummary.model_validate(d) for d in data]
    )
