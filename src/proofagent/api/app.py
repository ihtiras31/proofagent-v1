"""FastAPI REST API, SSE streaming endpoint, KB management, and Web UI host."""

import json
import queue
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from proofagent.agent.loop import AgentStep, ResearchAgent
from proofagent.auditor.verifier import AuditReport, HallucinationAuditor
from proofagent.config import PROJECT_ROOT, Settings, detect_device
from proofagent.eval.runner import (
    BenchmarkRunner,
    ModelBenchmarkSummary,
    default_embedder,
    default_reranker,
    format_markdown_table,
)
from proofagent.finetune.lora import LoRAClaimVerifier
from proofagent.models.base import LLMBackend
from proofagent.models.hf_local import HFLocalBackend
from proofagent.rag.github_ingest import fetch_github_repo_chunks
from proofagent.rag.loader import SUPPORTED_EXTENSIONS, load_and_chunk_file, load_directory
from proofagent.rag.retriever import HybridRetriever, RetrievalResult

STATIC_DIR = Path(__file__).resolve().parents[1] / "web" / "static"


class AskRequest(BaseModel):
    """Query payload for evidence-verified research."""

    question: str = Field(..., min_length=1)
    model_name: str | None = None
    top_k: int = Field(default=4, ge=1, le=12)
    chat_history: list[dict[str, str]] = Field(default_factory=list)
    enable_self_correction: bool = True
    use_lora_auditor: bool = False


class GitHubIngestRequest(BaseModel):
    """Public GitHub repository URL or 'owner/repo' string to index."""

    repo: str = Field(..., min_length=3)
    max_files: int = Field(default=20, ge=1, le=50)


class AskResponse(BaseModel):
    """Full response containing answer, audit report, agent trace, and telemetry."""

    model_name: str
    answer: str
    abstained: bool
    audit: AuditReport
    steps: list[AgentStep]
    retrieved_chunks: list[RetrievalResult]
    telemetry: dict[str, float]


class BenchmarkRequest(BaseModel):
    """Optional model list override for sequential benchmarking."""

    models: list[str] | None = None


class BenchmarkResponse(BaseModel):
    """Structured benchmark results and rendered Markdown comparison table."""

    results: list[ModelBenchmarkSummary]
    markdown: str


class IngestResponse(BaseModel):
    """Confirmation of newly indexed chunks."""

    added_chunks: int
    total_chunks: int
    sources: list[str]


def _load_sample_docs_into(retriever: HybridRetriever, cfg: Settings) -> int:
    sample_docs_dir = cfg.data_dir / "sample_docs"
    if not sample_docs_dir.exists():
        return 0
    chunks = load_directory(
        sample_docs_dir,
        chunk_size=cfg.chunk_size,
        overlap=cfg.chunk_overlap,
    )
    return retriever.add_chunks(chunks)


def create_app(
    settings: Settings | None = None,
    llm: LLMBackend | None = None,
    retriever: HybridRetriever | None = None,
    backend_factory: Callable[[str], LLMBackend] | None = None,
) -> FastAPI:
    """Create and configure the ProofAgent FastAPI application."""
    cfg = settings or Settings()
    active_retriever = retriever
    if active_retriever is None:
        active_retriever = HybridRetriever(
            embedder=default_embedder(cfg),
            reranker=default_reranker(cfg),
            candidate_pool=cfg.rerank_candidate_pool,
        )
    if not active_retriever.chunks:
        _load_sample_docs_into(active_retriever, cfg)

    factory: Callable[[str], LLMBackend] = backend_factory or (
        lambda name: HFLocalBackend(model_name=name)
    )
    active_llm: LLMBackend = llm or factory(cfg.default_llm_model)

    app = FastAPI(
        title="ProofAgent API",
        description="Local Evidence-Verified AI Research Agent & Multi-Model Evaluator",
        version="1.0.0",
    )
    app.state.settings = cfg
    app.state.retriever = active_retriever
    app.state.llm = active_llm
    app.state.backend_factory = factory
    app.state.custom_llm_injected = llm is not None
    app.state.lora_verifier = None

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _select_llm(requested_model: str | None) -> LLMBackend:
        current_llm: LLMBackend = app.state.llm
        if (
            requested_model
            and requested_model != current_llm.model_name
            and not app.state.custom_llm_injected
        ):
            current_llm.unload()
            current_llm = app.state.backend_factory(requested_model)
            app.state.llm = current_llm
        return current_llm

    @app.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Web UI index.html not found")
        return FileResponse(index_path)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "1.0.0",
            "device": detect_device(),
            "indexed_chunks": len(app.state.retriever.chunks),
            "documents": app.state.retriever.list_documents(),
            "default_model": app.state.llm.model_name,
            "benchmark_models": app.state.settings.benchmark_models,
            "reranker_enabled": app.state.retriever.reranker is not None,
        }

    @app.get("/documents")
    def list_documents() -> dict[str, Any]:
        return {
            "documents": app.state.retriever.list_documents(),
            "total_chunks": len(app.state.retriever.chunks),
        }

    @app.get("/documents/view")
    def view_document(source: str) -> dict[str, Any]:
        chunks = app.state.retriever.get_document_chunks(source)
        if not chunks:
            raise HTTPException(status_code=404, detail=f"Document '{source}' not found")
        return {
            "source": source,
            "chunks": [c.model_dump() for c in chunks],
        }

    @app.post("/documents/reset")
    def reset_documents() -> dict[str, Any]:
        app.state.retriever.clear()
        added = _load_sample_docs_into(app.state.retriever, cfg)
        return {
            "added_chunks": added,
            "total_chunks": len(app.state.retriever.chunks),
            "documents": app.state.retriever.list_documents(),
        }

    @app.delete("/documents")
    def delete_document_query(source: str) -> dict[str, Any]:
        removed = app.state.retriever.remove_document(source)
        if removed == 0:
            raise HTTPException(status_code=404, detail=f"Document '{source}' not found")
        return {
            "removed_chunks": removed,
            "total_chunks": len(app.state.retriever.chunks),
            "documents": app.state.retriever.list_documents(),
        }

    @app.delete("/documents/{source:path}")
    def delete_document(source: str) -> dict[str, Any]:
        removed = app.state.retriever.remove_document(source)
        if removed == 0:
            raise HTTPException(status_code=404, detail=f"Document '{source}' not found")
        return {
            "removed_chunks": removed,
            "total_chunks": len(app.state.retriever.chunks),
            "documents": app.state.retriever.list_documents(),
        }

    @app.post("/ingest/github", response_model=IngestResponse)
    def ingest_github(payload: GitHubIngestRequest) -> IngestResponse:
        try:
            chunks, sources = fetch_github_repo_chunks(
                payload.repo,
                max_files=payload.max_files,
                chunk_size=cfg.chunk_size,
                overlap=cfg.chunk_overlap,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"GitHub fetch error: {exc}") from exc

        if not chunks:
            raise HTTPException(
                status_code=404,
                detail="No supported .md/.py/.txt files found in repository",
            )
        added = app.state.retriever.add_chunks(chunks)
        return IngestResponse(
            added_chunks=added,
            total_chunks=len(app.state.retriever.chunks),
            sources=sources,
        )

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(request: Request) -> IngestResponse:
        content_type = request.headers.get("content-type", "").lower()
        new_chunks = []
        sources: list[str] = []

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            if "application/json" in content_type:
                payload = await request.json()
                source_name = Path(str(payload.get("source", "note.txt"))).name
                text = str(payload.get("text", ""))
                if not text.strip():
                    raise HTTPException(status_code=400, detail="Text content cannot be empty")
                suffix = Path(source_name).suffix.lower()
                if suffix not in SUPPORTED_EXTENSIONS:
                    source_name = f"{source_name}.txt"
                target = tmp_root / source_name
                target.write_text(text, encoding="utf-8")
                new_chunks.extend(
                    load_and_chunk_file(
                        target,
                        chunk_size=cfg.chunk_size,
                        overlap=cfg.chunk_overlap,
                    )
                )
                sources.append(source_name)
            else:
                form = await request.form()
                for item in form.getlist("files"):
                    filename = getattr(item, "filename", None)
                    read_fn = getattr(item, "read", None)
                    if not filename or read_fn is None:
                        continue
                    safe_name = Path(str(filename)).name
                    if Path(safe_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                        raise HTTPException(
                            status_code=400,
                            detail=f"Unsupported file extension for '{safe_name}'",
                        )
                    target = tmp_root / safe_name
                    target.write_bytes(await read_fn())
                    new_chunks.extend(
                        load_and_chunk_file(
                            target,
                            chunk_size=cfg.chunk_size,
                            overlap=cfg.chunk_overlap,
                        )
                    )
                    sources.append(safe_name)

        if not new_chunks:
            raise HTTPException(status_code=400, detail="No valid document content ingested")

        added = app.state.retriever.add_chunks(new_chunks)
        return IngestResponse(
            added_chunks=added,
            total_chunks=len(app.state.retriever.chunks),
            sources=sources,
        )

    def _run_pipeline(
        payload: AskRequest,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> AskResponse:
        current_llm = _select_llm(payload.model_name)
        if on_event is not None:
            on_event({"type": "status", "message": f"Running agent ({current_llm.model_name})..."})

        agent = ResearchAgent(
            llm=current_llm,
            retriever=app.state.retriever,
            max_steps=cfg.max_agent_steps,
            top_k=payload.top_k,
        )
        agent_resp = agent.run(
            payload.question,
            chat_history=payload.chat_history,
            on_event=on_event,
        )

        if on_event is not None:
            on_event({"type": "status", "message": "Auditing claims against retrieved quotes..."})

        claim_clf = None
        adapter_exists = (cfg.lora_adapter_dir / "adapter_config.json").exists()
        if payload.use_lora_auditor and adapter_exists:
            if app.state.lora_verifier is None:
                app.state.lora_verifier = LoRAClaimVerifier(adapter_dir=cfg.lora_adapter_dir)
            claim_clf = app.state.lora_verifier.classify

        auditor = HallucinationAuditor(llm=current_llm, claim_classifier=claim_clf)
        corrected_answer, corrected_abstained, audit_report = auditor.audit_and_correct(
            agent_resp.answer,
            agent_resp.retrieved_chunks,
            abstained=agent_resp.abstained,
            enable_correction=payload.enable_self_correction,
            on_event=on_event,
        )
        return AskResponse(
            model_name=current_llm.model_name,
            answer=corrected_answer,
            abstained=corrected_abstained,
            audit=audit_report,
            steps=agent_resp.steps,
            retrieved_chunks=agent_resp.retrieved_chunks,
            telemetry=agent_resp.telemetry,
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest) -> AskResponse:
        return _run_pipeline(payload)

    @app.post("/ask/stream")
    def ask_stream(payload: AskRequest) -> StreamingResponse:
        event_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def _worker() -> None:
            try:
                result = _run_pipeline(payload, on_event=event_queue.put)
                event_queue.put({"type": "final", "response": result.model_dump()})
            except Exception as exc:
                event_queue.put({"type": "error", "detail": str(exc)})
            finally:
                event_queue.put(None)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        def _event_generator() -> Iterator[str]:
            while True:
                item = event_queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

        return StreamingResponse(_event_generator(), media_type="text/event-stream")

    @app.get("/benchmark/latest")
    def benchmark_latest() -> dict[str, Any]:
        bench_path = cfg.data_dir / "eval" / "m5_benchmark.json"
        if not bench_path.exists():
            return {"available": False, "results": [], "markdown": ""}
        raw = json.loads(bench_path.read_text(encoding="utf-8"))
        summaries = [ModelBenchmarkSummary.model_validate(item) for item in raw]
        return {
            "available": True,
            "results": [s.model_dump() for s in summaries],
            "markdown": format_markdown_table(summaries),
        }

    @app.post("/benchmark", response_model=BenchmarkResponse)
    def benchmark(payload: BenchmarkRequest | None = None) -> BenchmarkResponse:
        models = (
            payload.models
            if payload and payload.models
            else list(cfg.benchmark_models)
        )
        dataset_path = cfg.data_dir / "eval" / "golden_dataset.json"
        if not dataset_path.exists():
            dataset_path = PROJECT_ROOT / "data" / "eval" / "golden_dataset.json"

        # Unload currently active LLM before sequential benchmarking to protect 16 GB RAM
        if not app.state.custom_llm_injected:
            app.state.llm.unload()

        runner = BenchmarkRunner(
            retriever=app.state.retriever,
            backend_factory=app.state.backend_factory,
            max_agent_steps=cfg.max_agent_steps,
            settings=cfg,
        )
        summaries = runner.run(models=models, dataset_path=dataset_path)
        return BenchmarkResponse(
            results=summaries,
            markdown=format_markdown_table(summaries),
        )

    @app.get("/lora/status")
    def lora_status() -> dict[str, Any]:
        report_path = cfg.data_dir / "eval" / "lora_benchmark.json"
        adapter_exists = (cfg.lora_adapter_dir / "adapter_config.json").exists()
        if not report_path.exists():
            return {"available": False, "adapter_exists": adapter_exists, "report": None}
        report = json.loads(report_path.read_text(encoding="utf-8"))
        return {"available": True, "adapter_exists": adapter_exists, "report": report}

    return app
