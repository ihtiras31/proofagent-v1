# ProofAgent v1.0.0 (`v3` Flagship Release) — Design Specification

**Date:** 2026-12-17  
**Version:** 1.0.0  

## Final Upgrades

1. **Agent Accuracy & 3-Model Scaling (`0.5B` vs `1.5B` vs `3B`):**
   - Few-shot grounded + trap examples in `SYSTEM_PROMPT` and final-step synthesis when retrieved evidence exists.
   - Stopword-aware content-word overlap in `HallucinationAuditor` to avoid false downgrades on valid multi-clause answers.
   - `LoRAClaimVerifier` connecting the Apple M5 fine-tuned adapter directly into `HallucinationAuditor`.
2. **Public GitHub Repo Indexer & Interactive Source Inspector:**
   - Index `.md`, `.py`, and `.txt` files from any public `owner/repo` or GitHub URL (`POST /ingest/github`) without cloning.
   - Clickable document viewer (`GET /documents/view?source=...`) with quote/chunk highlighting in the Web UI.
3. **Production & Showcase Packaging:**
   - `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `Makefile`, real UI screenshots in `docs/screenshots/`, and final `v1.0.0` README.
