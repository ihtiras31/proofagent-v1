"""LoRA fine-tuning dataset and Apple M5 PEFT trainer for claim verification."""

from proofagent.finetune.dataset import ClaimExample, generate_claim_splits, save_splits
from proofagent.finetune.lora import (
    LoRAClaimVerifier,
    compute_classification_metrics,
    extract_label,
)

__all__ = [
    "ClaimExample",
    "LoRAClaimVerifier",
    "compute_classification_metrics",
    "extract_label",
    "generate_claim_splits",
    "save_splits",
]
