# ProofAgent

**100% Local, Evidence-Verified AI Research Agent & Multi-Model Evaluation Engine**

ProofAgent is an applied AI systems project built from scratch in pure Python—without black-box agent frameworks (`LangChain`, `LlamaIndex`) or external runtimes (`Ollama`). It runs open-weight Hugging Face models directly on `mps` (Apple Silicon), `cuda`, or `cpu`, verifies every generated claim against retrieved evidence, and benchmarks multiple model sizes on accuracy, hallucination resistance, latency, and memory footprint.

## Architecture

```mermaid
flowchart LR
    Q[User Query] --> Agent[Bounded Tool-Calling Agent]
    Agent -->|search_docs| RAG[Hybrid RAG: TR/EN BM25 + Multilingual Vectors + RRF]
    Agent -->|python_calc| Calc[AST-Safe Calculator]
    Agent -->|fetch_url| Web[SSRF-Guarded HTTP Reader]
    RAG --> Draft[Draft Answer + Retrieved Evidence]
    Agent --> Draft
    Draft --> Auditor[Claim-Level Hallucination Auditor]
    Auditor --> Report[Verified Answer + Exact Quotes + Faithfulness %]
    Benchmark[Multi-Model Benchmark Runner] -->|Sequential Unload| Agent
```

## Core Engineering Highlights

- **Zero External App Dependencies:** Direct Python inference via `transformers` + `torch` with automatic `mps` / `cuda` / `cpu` detection.
- **Multilingual Hybrid RAG (TR + EN):** Combines Turkish/Unicode-safe BM25 keyword scoring (`İ/ı` case-folding) with `paraphrase-multilingual-MiniLM-L12-v2` embeddings via Reciprocal Rank Fusion (`k = 60`).
- **Safe Tool-Calling Loop:** Bounded 4-step JSON agent loop with AST-safe math evaluation (`python_calc`), SSRF-protected web reading (`fetch_url`), and resilient JSON recovery for compact 0.5B–3B models.
- **Claim-Level Hallucination Auditor:** Decomposes draft responses into atomic claims, attaches verbatim evidence quotes, prevents self-rubber-stamping via lexical overlap checks, and calculates a **Faithfulness (%)** score.
- **Sequential Multi-Model Benchmarking:** Evaluates models one at a time with explicit memory cleanup (`gc.collect()` + `empty_cache()`) on a 12-question golden dataset (8 grounded + 4 unanswerable trap questions).
- **FastAPI + Single-Page Control Panel:** Upload `.md`/`.txt`/`.py`/`.pdf` documents, inspect claim-level citations and reasoning traces, or run multi-model evaluations from a dark-mode UI.

## Quickstart

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install core + dev tools (fast lightweight setup for CI & tests)
uv sync --extra dev

# 2. Run Ruff lint & deterministic test suite
uv run ruff check src tests
uv run pytest -v

# 3. Install local PyTorch / HuggingFace dependencies for real local inference
uv sync --extra local-llm --extra dev

# 4. Launch FastAPI + Web UI (http://127.0.0.1:8000)
uv run uvicorn proofagent.api.app:create_app --factory --host 127.0.0.1 --port 8000

# 5. Run sequential multi-model benchmark CLI
uv run proofagent-bench --output-json benchmark_results.json --output-md benchmark_results.md
# Or fast mock dry-run without downloading model weights:
uv run proofagent-bench --mock
```

## Benchmark Results (Apple M5, 16 GB Unified Memory)

Measured on **2026-12-17** using `uv run proofagent-bench` on Apple M5 (`mps`, `float16`, sequential model unloading) over the 12-question golden dataset (8 grounded + 4 unanswerable trap questions, with `paraphrase-multilingual-MiniLM-L12-v2` dense embeddings + BM25 RRF):

| Model | Faithfulness (%) | Recall@3 (%) | Trap Abstention (%) | Avg Latency (s) | Throughput (tok/s) | Peak Memory (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-0.5B-Instruct` | 100.0% | 100.0% | 100.0% | 3.02 | 78.7 | 1416.8 |
| `Qwen/Qwen2.5-1.5B-Instruct` | 100.0% | 100.0% | 100.0% | 8.49 | 27.2 | 3419.0 |

Raw outputs are saved in [`data/eval/m5_benchmark.json`](data/eval/m5_benchmark.json) and [`data/eval/m5_benchmark.md`](data/eval/m5_benchmark.md).

## Project Structure

```text
proofagent/
├── .github/workflows/ci.yml       # Automated Ruff lint + pytest on every PR
├── data/
│   ├── sample_docs/               # Grounded AI systems engineering knowledge base
│   └── eval/golden_dataset.json   # 12-question evaluation suite (8 normal + 4 trap)
├── docs/superpowers/
│   ├── specs/                     # Design specification
│   └── plans/                     # 5-phase implementation plan
├── src/proofagent/
│   ├── config.py                  # Settings & device auto-detection (mps/cuda/cpu)
│   ├── models/                    # Protocol, MockLLMBackend, HFLocalBackend
│   ├── rag/                       # Loader, TR/EN BM25, Multilingual RRF Retriever
│   ├── agent/                     # Safe tools & bounded tool-calling loop
│   ├── auditor/                   # Atomic claim decomposition & faithfulness audit
│   ├── eval/                      # Sequential multi-model benchmark runner & CLI
│   ├── api/                       # FastAPI REST endpoints
│   └── web/static/                # Dark-mode single-page control panel
└── tests/                         # Unit & integration test suite
```
