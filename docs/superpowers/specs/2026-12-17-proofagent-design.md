# ProofAgent — Design Specification

**Date:** 2026-12-17  
**Project Name:** `proofagent` (Evidence-Verified Local AI Research Agent & Multi-Model Benchmark Engine)  
**Scope:** Full modular portfolio project

---

## 1. Intent & Motivation

`proofagent` is designed as an engineering-grade portfolio project demonstrating applied AI systems skills:

1. **100% Local Privacy-First Inference:** Run open-weights LLMs and multilingual embeddings directly in Python (`Hugging Face Transformers` + `PyTorch`) across `mps` (Apple Silicon), `cuda`, or `cpu` without requiring external desktop runtimes (`Ollama`) or paid cloud APIs.
2. **Transparent Core Engineering (No Black-Box Frameworks):** Implement Hybrid RAG (BM25 + dense vector similarity with Reciprocal Rank Fusion), a bounded JSON tool-calling agent loop, and a claim-level hallucination auditor in pure, readable Python (`langchain`/`llama-index` intentionally avoided).
3. **Scientific Multi-Model Benchmarking:** Evaluate multiple open-weight model sizes sequentially on the same 12-question golden dataset (including unanswerable trap questions), tracking Faithfulness, Retrieval Recall@3, Trap Abstention Accuracy, throughput (`tokens/sec`), and peak memory (`MB`).

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Zero External App Dependencies:** Python-native local inference via `uv` (`Python 3.12`) and `PyTorch`/`Transformers`, with automatic device detection (`mps` / `cuda` / `cpu`).
2. **Multilingual (TR + EN) Hybrid RAG:** Parse `.md`, `.txt`, `.pdf`, and `.py` files into chunks with source file + line/page metadata; combine Turkish/Unicode-safe BM25 keyword scores with multilingual dense embeddings (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) using Reciprocal Rank Fusion (RRF).
3. **Pure-Python Tool-Calling Agent:** Bounded JSON tool-calling loop (`max_agent_steps = 4`) supporting `search_docs`, SSRF-guarded `fetch_url`, and AST-safe `python_calc`, recording full step traces.
4. **Claim-by-Claim Hallucination Auditor:** Decompose generated answers into atomic claims, verify each claim against retrieved evidence (combining LLM judgment with lexical/vector overlap checks), label each `SUPPORTED`, `CONTRADICTED`, or `UNSUPPORTED`, attach exact source quotes, and compute a **Faithfulness Score (%)**.
5. **Sequential Multi-Model Benchmark Runner:** Load models one at a time, run the 12-question golden dataset (8 grounded + 4 unanswerable trap questions), unload and clear device caches (`gc.collect()` + `torch.mps.empty_cache()` / `torch.cuda.empty_cache()`) between models, and emit JSON + Markdown benchmark reports.
6. **FastAPI + Single-Page Web UI + CI:** REST API (`/health`, `/ingest`, `/ask`, `/benchmark`), dark-mode single-page web UI, `proofagent-bench` CLI, deterministic mock-backed `pytest` suite, and GitHub Actions CI (`ruff` + `pytest`).

### Non-Goals
- Multi-user authentication, billing, or external database servers (indices persist locally as JSON + NumPy `.npz`).
- LoRA fine-tuning or pre-training in v0.1.
- Headless-browser JS scraping in `fetch_url` (standard HTTP text/HTML & raw GitHub files only).

### Anti-Goals
- Hiding core RAG or agent loops inside `LangChain` / `LlamaIndex`.
- Requiring paid API keys or `Ollama` installation.
- Holding two local LLMs in memory simultaneously on a 16 GB unified-memory machine.
- Pushing the entire project in a single monolithic commit instead of incremental feature branches and PRs.

---

## 3. Hardware & Platform Constraints

- **Development Environment:** Apple M5 with 16 GB unified memory, `uv`, and `git`.
- **Sequential Unloading:** Benchmark execution must unload each model and free device memory before loading the next model.
- **Lightweight CI:** Base dependencies + `[dev]` extras stay lightweight so GitHub Actions runs `ruff` and mock-backed `pytest` in seconds; heavy ML dependencies live under `[project.optional-dependencies] local-llm`.

---

## 4. Technical Architecture

```text
proofagent/
├── pyproject.toml
├── README.md
├── .github/workflows/ci.yml
├── docs/superpowers/
│   ├── specs/2026-12-17-proofagent-design.md
│   └── plans/2026-12-17-proofagent-plan.md
├── data/
│   ├── sample_docs/
│   └── eval/golden_dataset.json
├── src/proofagent/
│   ├── config.py
│   ├── models/ (base.py, hf_local.py, mock.py)
│   ├── rag/ (loader.py, bm25.py, retriever.py)
│   ├── agent/ (tools.py, loop.py)
│   ├── auditor/ (verifier.py)
│   ├── eval/ (runner.py)
│   ├── api/ (app.py)
│   └── web/static/ (index.html, app.js, styles.css)
└── tests/
```

---

## 5. Interactive GitHub Branch & PR Workflow

1. `main` — Foundation, config, sample docs, golden dataset, CI, design & plan docs.
2. `feat/hybrid-rag` — Document loader/chunker, TR/EN BM25, multilingual embeddings, RRF hybrid retriever + tests -> PR & Merge.
3. `feat/local-llm-and-agent` — `LLMBackend` protocol, `MockLLMBackend`, `HFLocalBackend`, safe tools (`search_docs`, `fetch_url`, `python_calc`), bounded agent loop + tests -> PR & Merge.
4. `feat/hallucination-auditor` — Claim decomposer & evidence verifier + tests -> PR & Merge.
5. `feat/benchmark-and-ui` — Multi-model benchmark runner + CLI, FastAPI app, Web UI, real Apple M5 benchmark results in `README.md` + tests -> PR & Merge.
