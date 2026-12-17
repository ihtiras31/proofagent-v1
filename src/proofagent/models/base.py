"""Shared protocol and telemetry result model for LLM inference backends."""

from typing import Protocol

from pydantic import BaseModel


class GenerationResult(BaseModel):
    """Output text and hardware telemetry from a single LLM generation call."""

    text: str
    tokens_generated: int
    latency_sec: float
    tokens_per_sec: float
    peak_memory_mb: float


class LLMBackend(Protocol):
    """Common interface implemented by local HuggingFace and mock test backends."""

    model_name: str

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.1,
    ) -> GenerationResult:
        """Generate a completion for chat-formatted messages."""
        ...

    def unload(self) -> None:
        """Release model weights and clear accelerator caches."""
        ...
