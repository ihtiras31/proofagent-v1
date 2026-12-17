"""Baseline tests for ProofAgent configuration and golden evaluation dataset."""

import json
from pathlib import Path

from proofagent.config import PROJECT_ROOT, Settings, detect_device


def test_settings_defaults() -> None:
    settings = Settings()
    assert settings.embedding_model == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    assert settings.default_llm_model == "Qwen/Qwen2.5-1.5B-Instruct"
    assert settings.benchmark_models == [
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Qwen/Qwen2.5-3B-Instruct",
    ]
    assert settings.max_agent_steps == 4
    assert settings.chunk_size == 600
    assert settings.chunk_overlap == 100
    assert settings.top_k_retrieval == 4


def test_detect_device_returns_valid_backend() -> None:
    device = detect_device()
    assert device in {"mps", "cuda", "cpu"}


def test_golden_dataset_integrity() -> None:
    dataset_path: Path = PROJECT_ROOT / "data" / "eval" / "golden_dataset.json"
    sample_docs_dir: Path = PROJECT_ROOT / "data" / "sample_docs"

    assert dataset_path.exists(), "golden_dataset.json must exist"
    items = json.loads(dataset_path.read_text(encoding="utf-8"))

    assert len(items) == 12
    normal_items = [item for item in items if not item["is_trap"]]
    trap_items = [item for item in items if item["is_trap"]]

    assert len(normal_items) == 8
    assert len(trap_items) == 4

    for item in normal_items:
        doc_name = item["expected_doc"]
        assert doc_name is not None
        assert (sample_docs_dir / doc_name).exists(), f"Missing sample doc: {doc_name}"
        assert len(item["expected_keywords"]) > 0

    for item in trap_items:
        assert item["expected_doc"] is None
        assert item["expected_keywords"] == []
