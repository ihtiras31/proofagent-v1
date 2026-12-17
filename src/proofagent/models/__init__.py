"""LLM backend protocol and implementations (Mock and Hugging Face Local)."""

from proofagent.models.base import GenerationResult, LLMBackend
from proofagent.models.hf_local import HFLocalBackend
from proofagent.models.mock import MockLLMBackend

__all__ = [
    "GenerationResult",
    "HFLocalBackend",
    "LLMBackend",
    "MockLLMBackend",
]
