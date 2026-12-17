# ProofAgent

**100% Local, Evidence-Verified AI Research Agent, Self-Correcting Auditor & Apple M5 LoRA Lab**

ProofAgent (`v0.2.0`) is an applied AI systems project built from scratch in pure Python—without black-box agent frameworks (`LangChain`, `LlamaIndex`) or external runtimes (`Ollama`). It runs open-weight Hugging Face models directly on `mps` (Apple Silicon), `cuda`, or `cpu`, pairs **Two-Stage Hybrid RAG + Cross-Encoder Reranking** with a **Self-Correcting Claim-Level Hallucination Auditor**, and includes an **Apple M5 LoRA Fine-Tuning Lab** with empirical before/after evaluation.

## Architecture

```mermaid
flowchart LR
    Q[User Query + Chat History] --> Agent[Bounded Tool-Calling Agent]
    Agent -->|search_docs| RAG[Hybrid RAG: TR/EN BM25 + Multilingual Vectors + RRF]
    RAG -->|Top 10 Candidates| Rerank[Multilingual Cross-Encoder Reranker]
    Agent -->|python_calc| Calc[AST-Safe Calculator]
    Agent -->|fetch_url| Web[SSRF-Guarded HTTP Reader]
    Rerank --> Draft[Draft Answer + Retrieved Evidence]
    Agent --> Draft
    Draft --> Auditor[Claim-Level Hallucination Auditor]
    Auditor -->|Faithfulness < 100%| Repair[Self-Correction Rewrite Loop]
    Repair --> Final[Verified Answer + SSE Stream + Audit Export]
    Auditor -->|Faithfulness == 100%| Final
    LoRA[PEFT LoRA Trainer on M5] -->|0.22% Params| Auditor
```

## Core Engineering Highlights

- **Zero External App Dependencies:** Direct Python inference via `transformers` + `torch` + `peft` with automatic `mps` / `cuda` / `cpu` detection.
- **Two-Stage Multilingual RAG (TR + EN):** Combines Turkish/Unicode-safe BM25 keyword scoring (`İ/ı` case-folding) with `paraphrase-multilingual-MiniLM-L12-v2` embeddings via Reciprocal Rank Fusion (`k = 60`), then reranks the top 10 candidates with `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.
- **Safe Tool-Calling Loop & Multi-Turn Memory:** Bounded 4-step JSON agent loop with AST-safe math (`python_calc`), SSRF-protected web reading (`fetch_url`), duplicate-call guards, and multi-turn conversation history.
- **Self-Correcting Hallucination Auditor:** Decomposes draft responses into atomic claims (`SUPPORTED` / `CONTRADICTED` / `UNSUPPORTED`), blocks self-rubber-stamping via verbatim quote + lexical overlap checks, and automatically strips/rewrites unsupported claims when `Faithfulness < 100%`.
- **Live SSE Streaming & 3-Tab Control Panel:** Streams agent reasoning steps in real time (`POST /ask/stream`), manages indexed documents (`GET`/`DELETE`/`RESET`), exports Markdown audit reports, and visualizes multi-model & LoRA benchmarks.
- **Apple M5 LoRA Fine-Tuning Lab:** Trains a `PEFT` LoRA adapter (`r=8`, `alpha=16`, `float32` on `mps`) on 120 bilingual adversarial claim-evidence examples and evaluates generalization on 30 disjoint held-out test cases.

## Real Measured Results (Apple M5, 16 GB Unified Memory)

### 1. Multi-Model Agent Benchmark (`uv run proofagent-bench`)

Measured on **2026-12-17** (`mps`, `float16`, sequential model unloading, Cross-Encoder Reranker + Self-Correction enabled) over the 12-question golden dataset (8 grounded + 4 unanswerable trap questions):

| Model | Correctness (%) | Faithfulness (%) | Recall@3 (%) | Trap Abstention (%) | Avg Latency (s) | Throughput (tok/s) | Peak Memory (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-0.5B-Instruct` | 0.0% | 100.0% | 100.0% | 100.0% | 2.87 | 82.3 | 1868.1 |
| `Qwen/Qwen2.5-1.5B-Instruct` | 27.1% | 100.0% | 100.0% | 100.0% | 8.92 | 30.4 | 3877.2 |

> **Key Engineering Finding:** Two-stage Hybrid RAG + Cross-Encoder Reranking achieves **100.0% Recall@3**, while the Self-Correcting Auditor maintains **100.0% Faithfulness** and **100.0% Trap Abstention**. Measuring `Answer Correctness` separately prevents over-abstaining small models (`0.5B`) from masking multi-step tool-calling limitations.

### 2. Apple M5 LoRA Fine-Tuning: Adversarial Claim Verifier (`uv run proofagent-train-lora`)

Trained `Qwen/Qwen2.5-0.5B-Instruct` with LoRA (`1,081,344 / 495,114,112` trainable params = **0.22%**) for **4 epochs** in **54.71s** on Apple M5 (`mps`, `float32` stability, loss `0.1825 → 0.0181`), evaluated on **30 disjoint bilingual (EN + TR) held-out test cases**:

| Model Variant | Test Accuracy (%) | Macro-F1 (%) | `SUPPORTED` F1 | `CONTRADICTED` F1 | `UNSUPPORTED` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen/Qwen2.5-0.5B-Instruct` | 66.67% | 54.74% | 95.24% | 0.00% | 68.97% |
| **LoRA Fine-Tuned `Qwen2.5-0.5B`** | **90.00%** | **89.50%** | **95.24%** | **82.35%** | **90.91%** |

Raw evaluation artifacts: [`data/eval/m5_benchmark.json`](data/eval/m5_benchmark.json) · [`data/eval/lora_benchmark.json`](data/eval/lora_benchmark.json)

## Quickstart

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install core + dev tools (fast lightweight setup for CI & tests)
uv sync --extra dev

# 2. Run Ruff lint & deterministic test suite
uv run ruff check src tests
uv run pytest -v

# 3. Install local PyTorch / HuggingFace / PEFT dependencies for real Apple Silicon / GPU inference
uv sync --extra local-llm --extra dev

# 4. Launch FastAPI + 3-Tab Streaming Web UI (http://127.0.0.1:8000)
uv run uvicorn proofagent.api.app:create_app --factory --host 127.0.0.1 --port 8000

# 5. Run sequential multi-model benchmark CLI
uv run proofagent-bench --output-json data/eval/m5_benchmark.json --output-md data/eval/m5_benchmark.md

# 6. Train & evaluate LoRA adversarial claim verifier locally
uv run proofagent-train-lora --epochs 4 --report-json data/eval/lora_benchmark.json
```

## Project Structure

```text
proofagent/
├── .github/workflows/ci.yml       # Automated Ruff lint + pytest on every PR
├── data/
│   ├── sample_docs/               # Grounded AI systems engineering knowledge base
│   ├── eval/                      # Golden dataset + saved Apple M5 benchmark & LoRA JSONs
│   └── finetune/                  # Bilingual 120 train / 30 test adversarial claim splits
├── docs/superpowers/
│   ├── specs/                     # v1 & v2 design specifications
│   └── plans/                     # Phased implementation plans
├── src/proofagent/
│   ├── config.py                  # Settings & device auto-detection (mps/cuda/cpu)
│   ├── models/                    # Protocol, MockLLMBackend, HFLocalBackend (+ PEFT adapter)
│   ├── rag/                       # Loader, TR/EN BM25, Multilingual RRF, CrossEncoder Reranker
│   ├── agent/                     # Safe tools & bounded multi-turn loop
│   ├── auditor/                   # Claim verification + Self-Correction rewrite loop
│   ├── eval/                      # Sequential multi-model benchmark runner & CLI
│   ├── finetune/                  # Bilingual adversarial dataset & Apple M5 LoRA trainer
│   ├── api/                       # FastAPI REST + SSE streaming endpoints
│   └── web/static/                # Dark-mode 3-tab control panel
└── tests/                         # 49 unit & integration tests
```
