"""Tests for bilingual LoRA claim dataset, metrics, and trainer CLI."""

import json
from pathlib import Path

from proofagent.finetune import (
    compute_classification_metrics,
    extract_label,
    generate_claim_splits,
    save_splits,
)
from proofagent.finetune.lora import main


def test_claim_dataset_disjoint_balanced_and_bilingual(tmp_path: Path) -> None:
    train, test = generate_claim_splits()
    assert len(train) == 120
    assert len(test) == 30

    assert {ex.language for ex in train} == {"en", "tr"}
    assert {ex.language for ex in test} == {"en", "tr"}

    train_evidences = {ex.evidence for ex in train}
    test_evidences = {ex.evidence for ex in test}
    assert train_evidences.isdisjoint(test_evidences)

    for label in ("SUPPORTED", "CONTRADICTED", "UNSUPPORTED"):
        assert sum(1 for ex in train if ex.label == label) == 40
        assert sum(1 for ex in test if ex.label == label) == 10

    train_path, test_path = save_splits(tmp_path)
    assert train_path.exists()
    assert test_path.exists()


def test_extract_label_and_classification_metrics() -> None:
    assert extract_label("UNSUPPORTED") == "UNSUPPORTED"
    assert extract_label("The claim is contradicted by evidence.") == "CONTRADICTED"
    assert extract_label("SUPPORTED") == "SUPPORTED"

    metrics = compute_classification_metrics(
        y_true=["SUPPORTED", "CONTRADICTED", "UNSUPPORTED"],
        y_pred=["SUPPORTED", "SUPPORTED", "UNSUPPORTED"],
    )
    assert metrics["accuracy_pct"] == 66.67
    assert metrics["per_class_f1"]["UNSUPPORTED"] == 100.0
    assert metrics["per_class_f1"]["CONTRADICTED"] == 0.0


def test_lora_cli_mock_dry_run(tmp_path: Path) -> None:
    report_path = tmp_path / "lora_report.json"
    code = main(["--mock", "--report-json", str(report_path)])
    assert code == 0
    assert report_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["lora_metrics"]["accuracy_pct"] > report["base_metrics"]["accuracy_pct"]
    assert report["lora_metrics"]["macro_f1_pct"] == 100.0
