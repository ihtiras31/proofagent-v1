# ProofAgent v2.0 + Apple M5 LoRA Implementation Plan

**Spec:** `docs/superpowers/specs/2026-12-17-proofagent-v2-design.md`

## Branches
1. `feat/v2-reranker-and-self-correct`: `Reranker` (`LexicalOverlapReranker` + `CrossEncoderReranker`), `HybridRetriever` doc management (`list_documents`, `remove_document`, `clear`), multi-turn `chat_history` + `on_event`, `HallucinationAuditor.audit_and_correct`.
2. `feat/v2-streaming-ui-and-benchmark`: `answer_correctness_pct` in `BenchmarkRunner`, `POST /ask/stream` SSE, `/documents` CRUD, `/benchmark/latest`, `/lora/status`, and 3-tab Web UI.
3. `feat/v2-lora-finetuning`: 150-example TR/EN adversarial claim dataset (`120/30`), `peft` LoRA trainer + `proofagent-train-lora` CLI, real Apple M5 LoRA training + v2 benchmark run, and updated `README.md`.
