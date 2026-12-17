"""Sequential multi-model benchmark runner and proofagent-bench CLI."""

import argparse
import importlib.util
import json
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from proofagent.agent.loop import ResearchAgent
from proofagent.auditor.verifier import HallucinationAuditor
from proofagent.config import PROJECT_ROOT, Settings
from proofagent.models.base import LLMBackend
from proofagent.models.hf_local import HFLocalBackend
from proofagent.models.mock import MockLLMBackend
from proofagent.rag.loader import load_directory
from proofagent.rag.reranker import CrossEncoderReranker, LexicalOverlapReranker, Reranker
from proofagent.rag.retriever import (
    Embedder,
    HashEmbedder,
    HybridRetriever,
    SentenceTransformerEmbedder,
)


class GoldenQuestion(BaseModel):
    """A single evaluation item from golden_dataset.json."""

    id: str
    question: str
    expected_doc: str | None = None
    expected_keywords: list[str] = Field(default_factory=list)
    is_trap: bool = False
    requires_calc: bool = False


class ModelBenchmarkSummary(BaseModel):
    """Aggregated evaluation and performance metrics for one evaluated model."""

    model_name: str
    answer_correctness_pct: float = 0.0
    faithfulness_pct: float
    recall_at_3_pct: float
    trap_abstention_pct: float
    avg_latency_sec: float
    avg_tokens_per_sec: float
    peak_memory_mb: float
    total_questions: int


def default_embedder(settings: Settings) -> Embedder:
    """Select SentenceTransformerEmbedder when installed, else HashEmbedder."""
    if importlib.util.find_spec("sentence_transformers") is not None:
        return SentenceTransformerEmbedder(model_name=settings.embedding_model)
    return HashEmbedder()


def default_reranker(settings: Settings) -> Reranker | None:
    """Select CrossEncoderReranker when enabled & installed, else LexicalOverlapReranker."""
    if not settings.use_reranker:
        return None
    if importlib.util.find_spec("sentence_transformers") is not None:
        return CrossEncoderReranker(model_name=settings.reranker_model)
    return LexicalOverlapReranker()


def _build_mock_benchmark_backend(model_name: str) -> MockLLMBackend:
    """Create a deterministic mock backend for offline CLI dry-runs."""

    def _respond(messages: list[dict[str, str]]) -> str:
        system = messages[0]["content"] if messages else ""
        user_msg = messages[-1]["content"] if messages else ""
        if "verification auditor" in system.lower():
            return json.dumps(
                {
                    "claims": [
                        {
                            "claim": "Verified answer grounded in retrieved sample docs.",
                            "status": "SUPPORTED",
                            "evidence_quote": None,
                            "source": None,
                        }
                    ]
                }
            )
        if "Tool observation:" not in user_msg:
            return json.dumps(
                {
                    "thought": "Search local knowledge base first.",
                    "action": "search_docs",
                    "args": {"query": user_msg[:120]},
                }
            )
        is_trap = any(
            kw in messages[1]["content"].lower()
            for kw in ("revenue", "postgresql", "llama-5", "subscription tier")
        )
        if is_trap:
            return json.dumps(
                {
                    "thought": "Evidence missing in documents.",
                    "action": "final_answer",
                    "answer": "Insufficient evidence in the knowledge base.",
                    "abstained": True,
                }
            )
        obs_excerpt = user_msg.replace("Tool observation:\n", "").strip()[:280]
        return json.dumps(
            {
                "thought": "Found supporting evidence.",
                "action": "final_answer",
                "answer": f"Grounded answer: {obs_excerpt}",
                "abstained": False,
            }
        )

    return MockLLMBackend(model_name=model_name, response_fn=_respond)


class BenchmarkRunner:
    """Runs models one at a time on a golden dataset with explicit memory cleanup."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        backend_factory: Callable[[str], LLMBackend] | None = None,
        max_agent_steps: int = 4,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.retriever = retriever
        self.backend_factory = backend_factory or (lambda name: HFLocalBackend(model_name=name))
        self.max_agent_steps = max_agent_steps

    def _prepare_retriever(self, docs_dir: Path | None) -> HybridRetriever:
        retriever = self.retriever
        if retriever is None:
            retriever = HybridRetriever(
                embedder=default_embedder(self.settings),
                reranker=default_reranker(self.settings),
                candidate_pool=self.settings.rerank_candidate_pool,
            )
        if not retriever.chunks and docs_dir is not None and docs_dir.exists():
            chunks = load_directory(
                docs_dir,
                chunk_size=self.settings.chunk_size,
                overlap=self.settings.chunk_overlap,
            )
            retriever.add_chunks(chunks)
        return retriever

    def run(
        self,
        models: list[str],
        dataset_path: Path,
        docs_dir: Path | None = None,
    ) -> list[ModelBenchmarkSummary]:
        """Evaluate each model sequentially and unload weights before loading the next."""
        raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
        questions = [GoldenQuestion.model_validate(item) for item in raw_items]
        retriever = self._prepare_retriever(docs_dir)

        summaries: list[ModelBenchmarkSummary] = []

        for model_name in models:
            backend = self.backend_factory(model_name)
            try:
                agent = ResearchAgent(
                    llm=backend,
                    retriever=retriever,
                    max_steps=self.max_agent_steps,
                    top_k=self.settings.top_k_retrieval,
                )
                auditor = HallucinationAuditor(llm=backend)

                correctness_scores: list[float] = []
                faithfulness_scores: list[float] = []
                recall_hits: list[bool] = []
                trap_hits: list[bool] = []
                latencies: list[float] = []
                tps_values: list[float] = []
                peak_memories: list[float] = []

                for item in questions:
                    response = agent.run(item.question)
                    corrected_answer, corrected_abstained, audit = auditor.audit_and_correct(
                        response.answer,
                        response.retrieved_chunks,
                        abstained=response.abstained,
                        enable_correction=self.settings.enable_self_correction,
                    )
                    faithfulness_scores.append(audit.faithfulness_score)

                    if not item.is_trap:
                        if corrected_abstained:
                            correctness_scores.append(0.0)
                        elif item.expected_keywords:
                            ans_lower = corrected_answer.lower()
                            matched = sum(
                                1 for kw in item.expected_keywords if kw.lower() in ans_lower
                            )
                            correctness_scores.append(
                                (matched / len(item.expected_keywords)) * 100.0
                            )
                        else:
                            correctness_scores.append(100.0)

                        if item.expected_doc:
                            top3_hits = (
                                response.retrieved_chunks[:3]
                                if response.retrieved_chunks
                                else retriever.search(item.question, top_k=3)
                            )
                            hit_sources = {r.chunk.source for r in top3_hits}
                            recall_hits.append(item.expected_doc in hit_sources)

                    if item.is_trap:
                        abstained_cleanly = corrected_abstained or (
                            "insufficient evidence" in corrected_answer.lower()
                        )
                        trap_hits.append(abstained_cleanly)

                    latencies.append(response.telemetry.get("latency_sec", 0.0))
                    tps_values.append(response.telemetry.get("tokens_per_sec", 0.0))
                    peak_memories.append(response.telemetry.get("peak_memory_mb", 0.0))

                n_q = max(len(questions), 1)
                summaries.append(
                    ModelBenchmarkSummary(
                        model_name=model_name,
                        answer_correctness_pct=round(
                            sum(correctness_scores) / len(correctness_scores), 2
                        )
                        if correctness_scores
                        else 100.0,
                        faithfulness_pct=round(sum(faithfulness_scores) / n_q, 2),
                        recall_at_3_pct=round(
                            (sum(recall_hits) / len(recall_hits)) * 100.0, 2
                        )
                        if recall_hits
                        else 100.0,
                        trap_abstention_pct=round(
                            (sum(trap_hits) / len(trap_hits)) * 100.0, 2
                        )
                        if trap_hits
                        else 100.0,
                        avg_latency_sec=round(sum(latencies) / n_q, 3),
                        avg_tokens_per_sec=round(sum(tps_values) / n_q, 2),
                        peak_memory_mb=round(max(peak_memories, default=0.0), 2),
                        total_questions=len(questions),
                    )
                )
            finally:
                backend.unload()

        return summaries


def format_markdown_table(summaries: list[ModelBenchmarkSummary]) -> str:
    """Format benchmark summaries into a GitHub-flavored Markdown comparison table."""
    header = (
        "| Model | Correctness (%) | Faithfulness (%) | Recall@3 (%) | Trap Abstention (%) | "
        "Avg Latency (s) | Throughput (tok/s) | Peak Memory (MB) |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    rows = [
        (
            f"| `{s.model_name}` | {s.answer_correctness_pct:.1f}% | "
            f"{s.faithfulness_pct:.1f}% | {s.recall_at_3_pct:.1f}% | "
            f"{s.trap_abstention_pct:.1f}% | {s.avg_latency_sec:.2f} | "
            f"{s.avg_tokens_per_sec:.1f} | {s.peak_memory_mb:.1f} |"
        )
        for s in summaries
    ]
    return "\n".join([header, *rows])


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint (`proofagent-bench`) for sequential model evaluation."""
    settings = Settings()
    parser = argparse.ArgumentParser(
        prog="proofagent-bench",
        description="Run sequential multi-model ProofAgent evaluation benchmarks.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=settings.benchmark_models,
        help="Hugging Face model IDs to evaluate sequentially.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval" / "golden_dataset.json",
        help="Path to golden evaluation JSON dataset.",
    )
    parser.add_argument(
        "--docs",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample_docs",
        help="Path to knowledge base documents directory.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save JSON benchmark results.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional path to save Markdown benchmark table.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic MockLLMBackend instead of local HuggingFace weights.",
    )

    args = parser.parse_args(argv)
    factory = _build_mock_benchmark_backend if args.mock else None
    retriever = (
        HybridRetriever(embedder=HashEmbedder(), reranker=LexicalOverlapReranker())
        if args.mock
        else None
    )

    runner = BenchmarkRunner(
        retriever=retriever,
        backend_factory=factory,
        max_agent_steps=settings.max_agent_steps,
        settings=settings,
    )
    summaries = runner.run(models=args.models, dataset_path=args.dataset, docs_dir=args.docs)
    table = format_markdown_table(summaries)
    print(table)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps([s.model_dump() for s in summaries], indent=2),
            encoding="utf-8",
        )
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(table + "\n", encoding="utf-8")

    return 0
