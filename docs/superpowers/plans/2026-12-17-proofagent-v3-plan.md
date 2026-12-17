# ProofAgent v1.0.0 Flagship Implementation Plan

**Spec:** `docs/superpowers/specs/2026-12-17-proofagent-v3-design.md`

1. `feat/v3-accuracy-and-lora-live`: Few-shot + final-step synthesis, content-word overlap in `verifier.py`, `LoRAClaimVerifier`, 3-model `benchmark_models`, `version = "1.0.0"`.
2. `feat/v3-github-ingest-and-viewer`: `github_ingest.py`, `/ingest/github`, `/documents/view`, slash-safe `DELETE`, UI GitHub repo input, LoRA toggle, and Source Document Inspector.
3. `feat/v3-docker-and-showcase`: `Dockerfile`, `docker-compose.yml`, `Makefile`, real 3-model Apple M5 benchmark (`0.5B` vs `1.5B` vs `3B`), real browser screenshots, updated `README.md`, and `v1.0.0` tag.
