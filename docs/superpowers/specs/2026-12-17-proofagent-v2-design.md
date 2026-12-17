# ProofAgent v2.0 + LoRA Fine-Tuning — Design Specification

**Date:** 2026-12-17  
**Version:** 0.2.0  

## Upgrades Over v0.1.0

1. **Two-Stage Retrieval (`CrossEncoderReranker`):** Hybrid RAG (`BM25 + Multilingual Dense Embeddings + RRF`) retrieves `rerank_candidate_pool = 10` candidates and passes them to a multilingual Cross-Encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) or deterministic `LexicalOverlapReranker` (for lightweight CI) to select the top `k` sharpest evidence chunks.
2. **Self-Correction Verification Loop:** `HallucinationAuditor.audit_and_correct(...)` runs a single automated repair pass whenever initial `Faithfulness < 100%`, preserving only `SUPPORTED` claims or cleanly abstaining if none remain, and recording `initial_faithfulness_score` + `removed_claims`.
3. **Multi-Turn Memory, Live SSE Streaming & KB Management:** `ResearchAgent` accepts bounded `chat_history` and emits `on_event` callbacks streamed via `POST /ask/stream` (`text/event-stream`). FastAPI also exposes `GET /documents`, `DELETE /documents/{source}`, `POST /documents/reset`, `GET /benchmark/latest`, and `GET /lora/status`.
4. **Answer Correctness Metric & Visual 3-Tab UI:** `BenchmarkRunner` scores `answer_correctness_pct` separately from `faithfulness_pct` and `trap_abstention_pct` so abstaining on answerable questions penalizes correctness (`0%`). The Web UI adds live streaming steps, Markdown audit export, visual benchmark bars, and a LoRA Lab tab.
5. **Apple M5 LoRA Fine-Tuning (`peft`):** Trains a lightweight LoRA adapter (`r=8`, `alpha=16`, `float32` on `mps`) for `Qwen/Qwen2.5-0.5B-Instruct` on a 150-example bilingual adversarial claim-verification dataset (120 train / 30 held-out test) and compares Base vs. Fine-Tuned Accuracy and Macro-F1.
