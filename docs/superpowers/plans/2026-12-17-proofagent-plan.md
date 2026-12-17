# ProofAgent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build ProofAgent, a 100% local evidence-verified AI research agent with TR/EN Hybrid RAG, claim-level hallucination auditing, sequential multi-model benchmarking, FastAPI, and a dark-mode Web UI across 5 GitHub PR phases.

**Architecture:** Pure Python modular core (`rag`, `models`, `agent`, `auditor`, `eval`) behind `Protocol` abstractions so deterministic `MockLLMBackend` tests run cleanly in lightweight CI while `HFLocalBackend` runs real Qwen2.5 models on `mps`/`cuda`/`cpu` locally. FastAPI serves both REST endpoints and static Web UI assets.

**Tech Stack:** Python 3.12 (`uv`), FastAPI, Pydantic v2, NumPy, pypdf, httpx, PyTorch + Transformers + Sentence-Transformers (`local-llm` extra), pytest + Ruff (`dev` extra).

**Spec:** `docs/superpowers/specs/2026-12-17-proofagent-design.md`

## Global Constraints
- Project directory: `/Users/emirhan/.gemini/antigravity/scratch/proofagent`.
- Python version & manager: `requires-python = ">=3.12"`, managed via `uv` (no Homebrew, Ollama, or Node.js).
- Language policy: Code, identifiers, docstrings, sample docs, eval dataset, CI, commits, and `README.md` in English; user-facing conversation in Turkish.
- No black-box frameworks: Do NOT use `langchain`, `llama-index`, or `crewai`.
- Memory safety: Never hold two LLMs in memory simultaneously during benchmarks; always unload and flush `gc.collect()` + `torch.mps.empty_cache()` / `torch.cuda.empty_cache()`.
- Interactive GitHub checkpoints: Each feature phase runs on its own `feat/*` branch and pauses for user PR creation, CI verification, and Merge.

## Review Focus
1. **Turkish `İ/ı` case-folding & Unicode tokenization in `bm25.py`:** Lowercasing `"İstanbul"` or `"IŞIK"` using naive ASCII or broken regex must preserve/normalize Turkish characters consistently across indexing and querying.
2. **Malformed or markdown-fenced JSON from small 0.5B–3B local LLMs in `agent/loop.py` and `auditor/verifier.py`:** Small models frequently wrap JSON in ` ```json ... ``` ` or add preamble text; JSON extraction must tolerate fences/chatter and perform 1 structured retry before graceful fallback.
3. **SSRF blocking and payload caps in `fetch_url`:** Reject `file://`, `localhost`, `127.0.0.1`, loopback/private/link-local IPs (`ipaddress`), enforce 5s timeout and response byte cap (e.g., 200 KB).
4. **Unsafe AST nodes and huge exponents in `python_calc`:** Allow only arithmetic literals, binary/unary operators, and safe math functions; reject attribute access, imports, calls to non-whitelisted names, and huge exponents (e.g., `abs(exp) > 1000` or `base ** exp` overflow).
5. **Empty knowledge base and unanswerable trap questions:** Querying an empty index or trap question must return clean abstention with zero fabricated citations.

---

## Phase 1 (`main` Branch): Repository Foundation
- [x] Initialize git on `main`, create `pyproject.toml`, `.gitignore`, `.github/workflows/ci.yml`.
- [x] Implement `src/proofagent/__init__.py` and `src/proofagent/config.py` (`Settings`, `detect_device`).
- [x] Create 4 technical Markdown files in `data/sample_docs/` and 12-question `data/eval/golden_dataset.json` (8 normal + 4 trap).
- [x] Write `README.md`, design spec, this implementation plan, and `tests/test_config.py`.
- [x] Verify `uv sync --extra dev`, `uv run ruff check src tests`, and `uv run pytest -v`.

---

## Phase 2 (`feat/hybrid-rag` Branch): Multilingual Hybrid RAG Engine

### Task 1: Document Loader & Chunker (`src/proofagent/rag/loader.py`)
**Files:**
- Create: `src/proofagent/rag/__init__.py`, `src/proofagent/rag/loader.py`
- Test: `tests/test_rag_loader.py`

**Interfaces:**
- Produces:
  - `DocumentChunk(BaseModel)`: `chunk_id: str`, `source: str`, `page_or_line: str`, `text: str`
  - `load_and_chunk_file(path: Path, chunk_size: int = 600, overlap: int = 100) -> list[DocumentChunk]`
  - `load_directory(directory: Path, chunk_size: int = 600, overlap: int = 100) -> list[DocumentChunk]`

- [ ] **Step 1:** Write failing tests in `tests/test_rag_loader.py` covering `.md`, `.txt`, `.py` line metadata, `.pdf` loading (via mocked/generated minimal PDF or pypdf test), empty files, and chunk overlap invariants.
- [ ] **Step 2:** Implement `loader.py` supporting `.md`, `.txt`, `.py`, and `.pdf` (`pypdf`), preserving line ranges or PDF page numbers in `page_or_line`.
- [ ] **Step 3:** Run `uv run pytest tests/test_rag_loader.py -v` and commit.

### Task 2: Turkish/Unicode-Safe BM25 Engine (`src/proofagent/rag/bm25.py`)
**Files:**
- Create: `src/proofagent/rag/bm25.py`
- Test: `tests/test_bm25.py`

**Interfaces:**
- Produces:
  - `tokenize_text(text: str) -> list[str]` (handles Turkish `İ -> i`, `I -> ı` or folded unicode cleanly)
  - `BM25Index`: `.fit(corpus: list[str])`, `.score(query: str) -> list[float]`, `.top_k(query: str, k: int) -> list[tuple[int, float]]`

- [ ] **Step 1:** Write failing tests in `tests/test_bm25.py` testing English ranking, Turkish `İstanbul` / `ışık` case-folding, empty corpus, and empty query behavior.
- [ ] **Step 2:** Implement pure-Python `BM25Index` (`k1=1.5`, `b=0.75`).
- [ ] **Step 3:** Run `uv run pytest tests/test_bm25.py -v` and commit.

### Task 3: Multilingual Embedder & RRF Hybrid Retriever (`src/proofagent/rag/retriever.py`)
**Files:**
- Create: `src/proofagent/rag/retriever.py`
- Test: `tests/test_retriever.py`

**Interfaces:**
- Consumes: `DocumentChunk`, `BM25Index`, `Settings`
- Produces:
  - `Embedder(Protocol)`: `embed(texts: list[str]) -> np.ndarray`
  - `HashEmbedder` (deterministic lightweight fallback for CI/tests) & `SentenceTransformerEmbedder` (lazy loads `paraphrase-multilingual-MiniLM-L12-v2`)
  - `RetrievalResult(BaseModel)`: `chunk: DocumentChunk`, `score: float`, `bm25_rank: int | None`, `dense_rank: int | None`
  - `HybridRetriever`: `.add_chunks(chunks)`, `.search(query: str, top_k: int = 4) -> list[RetrievalResult]`, `.save(index_dir: Path)`, `.load(index_dir: Path)`

- [ ] **Step 1:** Write failing tests in `tests/test_retriever.py` verifying RRF fusion (`1 / (60 + rank)`), empty index safety, and `.save()` / `.load()` roundtrip using JSON + `.npz`.
- [ ] **Step 2:** Implement `HybridRetriever` and embedders.
- [ ] **Step 3:** Run `uv run ruff check src tests && uv run pytest -v`, commit, push `feat/hybrid-rag`, and pause for user PR + Merge.

---

## Phase 3 (`feat/local-llm-and-agent` Branch): Local LLM Backends, Safe Tools & Agent Loop

### Task 4: LLM Protocol, Mock Backend & HuggingFace Local Backend
**Files:**
- Create: `src/proofagent/models/__init__.py`, `src/proofagent/models/base.py`, `src/proofagent/models/mock.py`, `src/proofagent/models/hf_local.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Produces:
  - `GenerationResult(BaseModel)`: `text: str`, `tokens_generated: int`, `latency_sec: float`, `tokens_per_sec: float`, `peak_memory_mb: float`
  - `LLMBackend(Protocol)`: `model_name: str`, `generate(messages: list[dict[str, str]], max_new_tokens: int = 512, temperature: float = 0.1) -> GenerationResult`, `unload() -> None`
  - `MockLLMBackend` & `HFLocalBackend`

- [ ] **Step 1:** Write failing tests in `tests/test_models.py` for `MockLLMBackend` scripted responses and telemetry fields, plus `unload()` cleanup contract.
- [ ] **Step 2:** Implement `base.py`, `mock.py`, and `hf_local.py` (with `torch.float16` on `mps`/`cuda`, `float32` on `cpu`, `tracemalloc`/device memory telemetry, and `unload()` calling `gc.collect()` + cache empty).
- [ ] **Step 3:** Run `uv run pytest tests/test_models.py -v` and commit.

### Task 5: Safe Agent Tools (`src/proofagent/agent/tools.py`)
**Files:**
- Create: `src/proofagent/agent/__init__.py`, `src/proofagent/agent/tools.py`
- Test: `tests/test_tools.py`

**Interfaces:**
- Produces:
  - `python_calc(expression: str) -> str`
  - `fetch_url(url: str) -> str`
  - `ToolRegistry` wrapping `search_docs`, `fetch_url`, `python_calc`

- [ ] **Step 1:** Write failing tests in `tests/test_tools.py`: AST-safe arithmetic (`2 * 3 + sqrt(16)`), rejecting `__import__('os')`, rejecting `10**100000`, SSRF blocking (`http://127.0.0.1`, `http://169.254.169.254`, `file:///etc/passwd`), and `search_docs` integration.
- [ ] **Step 2:** Implement `tools.py`.
- [ ] **Step 3:** Run `uv run pytest tests/test_tools.py -v` and commit.

### Task 6: Bounded Agent Loop (`src/proofagent/agent/loop.py`)
**Files:**
- Create: `src/proofagent/agent/loop.py`
- Test: `tests/test_agent_loop.py`

**Interfaces:**
- Produces:
  - `AgentStep(BaseModel)`: `step_num: int`, `thought: str`, `tool_name: str | None`, `tool_args: dict`, `observation: str | None`
  - `AgentResponse(BaseModel)`: `answer: str`, `abstained: bool`, `steps: list[AgentStep]`, `retrieved_chunks: list[RetrievalResult]`, `telemetry: dict[str, float]`
  - `extract_json_object(text: str) -> dict | None`
  - `ResearchAgent(llm: LLMBackend, retriever: HybridRetriever, max_steps: int = 4).run(question: str) -> AgentResponse`

- [ ] **Step 1:** Write failing tests in `tests/test_agent_loop.py` for: multi-step tool call -> final answer, malformed/fenced JSON recovery + 1 retry, max-step cap enforcement, and empty-index / trap abstention.
- [ ] **Step 2:** Implement `loop.py`.
- [ ] **Step 3:** Run `uv run ruff check src tests && uv run pytest -v`, commit, push `feat/local-llm-and-agent`, and pause for user PR + Merge.

---

## Phase 4 (`feat/hallucination-auditor` Branch): Claim-Level Hallucination Auditor

### Task 7: Claim Decomposer & Verifier (`src/proofagent/auditor/verifier.py`)
**Files:**
- Create: `src/proofagent/auditor/__init__.py`, `src/proofagent/auditor/verifier.py`
- Test: `tests/test_auditor.py`

**Interfaces:**
- Consumes: `LLMBackend`, `RetrievalResult`, `extract_json_object`
- Produces:
  - `ClaimStatus = Literal["SUPPORTED", "CONTRADICTED", "UNSUPPORTED"]`
  - `AuditedClaim(BaseModel)`: `claim: str`, `status: ClaimStatus`, `evidence_quote: str | None`, `source: str | None`, `overlap_score: float`
  - `AuditReport(BaseModel)`: `faithfulness_score: float`, `claims: list[AuditedClaim]`, `supported_count: int`, `total_claims: int`
  - `HallucinationAuditor(llm: LLMBackend).audit(answer: str, evidence_chunks: list[RetrievalResult], abstained: bool = False) -> AuditReport`

- [ ] **Step 1:** Write failing tests in `tests/test_auditor.py` covering fully supported claims, unsupported claims, contradicted claims, lexical overlap guard preventing self-rubber-stamping when quote is missing from chunks, and clean abstention scoring.
- [ ] **Step 2:** Implement `verifier.py`.
- [ ] **Step 3:** Run `uv run ruff check src tests && uv run pytest -v`, commit, push `feat/hallucination-auditor`, and pause for user PR + Merge.

---

## Phase 5 (`feat/benchmark-and-ui` Branch): Multi-Model Benchmark, FastAPI & Web UI

### Task 8: Sequential Multi-Model Benchmark Runner & CLI (`src/proofagent/eval/runner.py`)
**Files:**
- Create: `src/proofagent/eval/__init__.py`, `src/proofagent/eval/runner.py`
- Test: `tests/test_eval_runner.py`

**Interfaces:**
- Produces:
  - `ModelBenchmarkSummary(BaseModel)`: `model_name: str`, `faithfulness_pct: float`, `recall_at_3_pct: float`, `trap_abstention_pct: float`, `avg_latency_sec: float`, `avg_tokens_per_sec: float`, `peak_memory_mb: float`
  - `BenchmarkRunner.run(models: list[str], dataset_path: Path, docs_dir: Path) -> list[ModelBenchmarkSummary]`
  - `main()` CLI entrypoint (`proofagent-bench`) outputting JSON + Markdown table.

- [ ] **Step 1:** Write failing tests in `tests/test_eval_runner.py` with two `MockLLMBackend` factory callables verifying sequential execution, `unload()` called between models, and exact calculation of Faithfulness, Recall@3, and Trap Abstention.
- [ ] **Step 2:** Implement `runner.py`.
- [ ] **Step 3:** Run `uv run pytest tests/test_eval_runner.py -v` and commit.

### Task 9: FastAPI Service & Dark-Mode Web UI
**Files:**
- Create: `src/proofagent/api/__init__.py`, `src/proofagent/api/app.py`, `src/proofagent/web/__init__.py`, `src/proofagent/web/static/index.html`, `src/proofagent/web/static/app.js`, `src/proofagent/web/static/styles.css`
- Test: `tests/test_api.py`

**Interfaces:**
- Produces FastAPI `create_app(...)` with `/health`, `/ingest`, `/ask`, `/benchmark`, and static `/` serving `index.html`.

- [ ] **Step 1:** Write failing FastAPI `TestClient` tests in `tests/test_api.py` covering `/health`, `/ingest`, `/ask` (returning answer + steps + audit report), and `/benchmark`.
- [ ] **Step 2:** Implement `app.py` and the two-tab single-page Web UI (Tab 1: Upload Docs & Evidence-Verified Ask; Tab 2: Multi-Model Benchmark Comparison).
- [ ] **Step 3:** Run `uv run ruff check src tests && uv run pytest -v`.
- [ ] **Step 4 (Local Real Model Run):** Install `uv sync --extra local-llm --extra dev`, run `proofagent-bench` on Apple M5 (`Qwen2.5-0.5B-Instruct` vs `Qwen2.5-1.5B-Instruct`), and update `README.md` with real measured benchmark numbers.
- [ ] **Step 5:** Commit, push `feat/benchmark-and-ui`, and guide user through final PR + Merge.
