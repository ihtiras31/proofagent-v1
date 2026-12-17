# ProofAgent (`v1.0.0`)

[![CI: Ruff + Pytest](https://img.shields.io/badge/CI-Ruff_%2B_Pytest-22c55e?style=flat-square&logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Tests: 55 Passed](https://img.shields.io/badge/Tests-55_Passed-10b981?style=flat-square&logo=pytest&logoColor=white)](tests/)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776ab?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Hardware: Apple Silicon MPS | CUDA | CPU](https://img.shields.io/badge/Device-MPS_%7C_CUDA_%7C_CPU-8b5cf6?style=flat-square)](src/proofagent/config.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b?style=flat-square)](LICENSE)

**100% Local, Evidence-Verified AI Research Agent, Self-Correcting Auditor & Apple M5 LoRA Lab**

ProofAgent is an applied AI systems project built from scratch in pure Python—without black-box agent frameworks (`LangChain`, `LlamaIndex`) or external runtimes (`Ollama`). It runs open-weight Hugging Face models directly on `mps` (Apple Silicon), `cuda`, or `cpu`, pairs **Two-Stage Hybrid RAG + Cross-Encoder Reranking** with a **Self-Correcting Claim-Level Hallucination Auditor**, indexes public GitHub repositories on the fly, and includes an **Apple M5 LoRA Fine-Tuning Lab** with empirical scaling and before/after evaluation.

## UI Showcase

![ProofAgent Live Verified Answer & Claim Audit](docs/screenshots/00_hero_verified_answer.png)

| Live Research, GitHub Indexer & Source Inspector | 3-Model Apple M5 Scaling Benchmark | Apple M5 LoRA Fine-Tuning Lab |
| :---: | :---: | :---: |
| ![Live Research and Source Inspector](docs/screenshots/01_live_research_and_inspector.png) | ![Multi-Model Benchmark](docs/screenshots/02_multimodel_benchmark.png) | ![LoRA Fine-Tuning Lab](docs/screenshots/03_lora_finetuning_lab.png) |

## Architecture

```mermaid
flowchart LR
    Q[User Query + Chat History] --> Agent[Bounded Tool-Calling Agent]
    GH[Public GitHub Repo / File Upload] --> RAG[Hybrid RAG: TR/EN BM25 + Multilingual Vectors + RRF]
    Agent -->|search_docs| RAG
    RAG -->|Top 10 Candidates| Rerank[Multilingual Cross-Encoder Reranker]
    Agent -->|python_calc| Calc[AST-Safe Calculator]
    Agent -->|fetch_url| Web[SSRF-Guarded HTTP Reader]
    Rerank --> Draft[Draft Answer + Retrieved Evidence]
    Agent --> Draft
    Draft --> Auditor[Claim-Level Auditor + Optional LoRA Verifier]
    Auditor -->|Faithfulness < 100%| Repair[Self-Correction Rewrite Loop]
    Repair --> Final[Verified Answer + SSE Stream + Source Inspector]
    Auditor -->|Faithfulness == 100%| Final
    LoRA[PEFT LoRA Trainer on M5] -->|0.22% Params| Auditor
```

## Core Engineering Highlights

- **Zero External App Dependencies:** Direct Python inference via `transformers` + `torch` + `peft` with automatic `mps` / `cuda` / `cpu` detection.
- **Two-Stage Multilingual RAG (TR + EN):** Combines Turkish/Unicode-safe BM25 keyword scoring (`İ/ı` case-folding) with `paraphrase-multilingual-MiniLM-L12-v2` embeddings via Reciprocal Rank Fusion (`k = 60`), then reranks the top 10 candidates with `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.
- **One-Click Public GitHub Repo Indexer & Source Inspector:** Fetches `.md`, `.py`, and `.txt` files from any public `owner/repo` or GitHub URL (`POST /ingest/github`) without cloning, and highlights exact verified quotes inside an interactive Source Document Inspector (`GET /documents/view`).
- **Safe Tool-Calling Loop & Multi-Turn Memory:** Bounded 4-step JSON agent loop with few-shot prompting, AST-safe math (`python_calc`), SSRF-protected web reading (`fetch_url`), duplicate-call guards, and multi-turn conversation history.
- **Self-Correcting Hallucination Auditor + Live LoRA Verifier:** Decomposes draft responses into atomic claims (`SUPPORTED` / `CONTRADICTED` / `UNSUPPORTED`), blocks self-rubber-stamping via verbatim quote + stopword-aware lexical overlap checks, optionally invokes the Apple M5 LoRA verifier adapter, and automatically strips/rewrites unsupported claims when `Faithfulness < 100%`.
- **Live SSE Streaming & Production Packaging:** Streams agent reasoning steps in real time (`POST /ask/stream`), exports Markdown audit reports, and ships with `Dockerfile`, `docker-compose.yml`, `Makefile`, and GitHub Actions CI.

## Real Measured Results (Apple M5, 16 GB Unified Memory)

### 1. 3-Model Scaling Benchmark (`uv run proofagent-bench`)

Measured on **2026-12-17** (`mps`, `float16`, sequential model unloading, Cross-Encoder Reranker + Self-Correction enabled) over the 12-question golden dataset (8 grounded + 4 unanswerable trap questions):

| Model | Correctness (%) | Faithfulness (%) | Recall@3 (%) | Trap Abstention (%) | Avg Latency (s) | Throughput (tok/s) | Peak Memory (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-0.5B-Instruct` | 0.0% | 100.0% | 100.0% | 100.0% | 2.88 | 69.6 | 1868.6 |
| `Qwen/Qwen2.5-1.5B-Instruct` | 18.8% | 100.0% | 100.0% | 100.0% | 10.21 | 28.2 | 3876.5 |
| `Qwen/Qwen2.5-3B-Instruct` | **29.2%** | **100.0%** | **100.0%** | **100.0%** | 9.01 | 13.6 | 6803.6 |

> **Key Engineering Finding:** Two-stage Hybrid RAG + Cross-Encoder Reranking delivers **100.0% Recall@3** across all three models, while the Self-Correcting Auditor enforces **100.0% Faithfulness** and **100.0% Trap Abstention**. Separating `Answer Correctness` exposes the real capability scaling curve (`0.5B: 0.0% → 1.5B: 18.8% → 3B: 29.2%`) alongside the throughput/memory trade-off (`69.6 → 13.6 tok/s`, `1.87 GB → 6.80 GB`).

### 2. Apple M5 LoRA Fine-Tuning: Adversarial Claim Verifier (`uv run proofagent-train-lora`)

Trained `Qwen/Qwen2.5-0.5B-Instruct` with LoRA (`1,081,344 / 495,114,112` trainable params = **0.22%**) for **4 epochs** in **54.71s** on Apple M5 (`mps`, `float32` stability, loss `0.1825 → 0.0181`), evaluated on **30 disjoint bilingual (EN + TR) held-out test cases**:

| Model Variant | Test Accuracy (%) | Macro-F1 (%) | `SUPPORTED` F1 | `CONTRADICTED` F1 | `UNSUPPORTED` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen/Qwen2.5-0.5B-Instruct` | 66.67% | 54.74% | 95.24% | 0.00% | 68.97% |
| **LoRA Fine-Tuned `Qwen/Qwen2.5-0.5B`** | **90.00%** | **89.50%** | **95.24%** | **82.35%** | **90.91%** |

Raw evaluation artifacts: [`data/eval/m5_benchmark.json`](data/eval/m5_benchmark.json) · [`data/eval/lora_benchmark.json`](data/eval/lora_benchmark.json)

## Quickstart

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/) (or Docker).

```bash
# 1. Install core + dev tools (fast lightweight setup for CI & tests)
make install

# 2. Run Ruff lint & deterministic test suite
make lint && make test

# 3. Install local PyTorch / HuggingFace / PEFT dependencies for real Apple Silicon / GPU inference
make install-llm

# 4. Launch FastAPI + 3-Tab Streaming Web UI (http://127.0.0.1:8000)
make run

# 5. Run sequential 3-model scaling benchmark CLI
make bench

# 6. Train & evaluate LoRA adversarial claim verifier locally
make train-lora

# Or run via Docker Compose:
docker compose up --build
```

## Project Structure

```text
proofagent/
├── .github/workflows/ci.yml       # Automated Ruff lint + pytest on every PR
├── Dockerfile & docker-compose.yml
├── Makefile
├── data/
│   ├── sample_docs/               # Grounded AI systems engineering knowledge base
│   ├── eval/                      # Golden dataset + saved Apple M5 benchmark & LoRA JSONs
│   └── finetune/                  # Bilingual 120 train / 30 test adversarial claim splits
├── docs/
│   ├── screenshots/               # Captured UI screenshots of all 3 tabs
│   └── superpowers/               # v1–v3 design specifications and implementation plans
├── src/proofagent/
│   ├── config.py                  # Settings & device auto-detection (mps/cuda/cpu)
│   ├── models/                    # Protocol, MockLLMBackend, HFLocalBackend (+ PEFT adapter)
│   ├── rag/                       # Loader, TR/EN BM25, RRF, CrossEncoder Reranker, GitHub Ingest
│   ├── agent/                     # Safe tools & bounded multi-turn loop
│   ├── auditor/                   # Claim verification + Self-Correction rewrite loop
│   ├── eval/                      # Sequential multi-model benchmark runner & CLI
│   ├── finetune/                  # Bilingual adversarial dataset & Apple M5 LoRA trainer
│   ├── api/                       # FastAPI REST + SSE streaming endpoints
│   └── web/static/                # Dark-mode 3-tab control panel + Source Inspector
└── tests/                         # 55 unit & integration tests
```
