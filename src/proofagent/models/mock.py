"""Deterministic mock LLM backend for CI and fast unit/integration tests."""

from collections.abc import Callable

from proofagent.models.base import GenerationResult


class MockLLMBackend:
    """Scriptable or callback-driven LLM backend requiring zero ML dependencies."""

    def __init__(
        self,
        responses: list[str] | None = None,
        model_name: str = "mock-llm",
        response_fn: Callable[[list[dict[str, str]]], str] | None = None,
    ) -> None:
        self.model_name = model_name
        self._responses = list(responses) if responses else []
        self._response_fn = response_fn
        self._cursor = 0
        self.call_count = 0
        self.unloaded = False
        self.history: list[list[dict[str, str]]] = []

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.1,
    ) -> GenerationResult:
        self.call_count += 1
        self.history.append([dict(m) for m in messages])

        if self._response_fn is not None:
            text = self._response_fn(messages)
        elif self._responses:
            idx = min(self._cursor, len(self._responses) - 1)
            text = self._responses[idx]
            self._cursor += 1
        else:
            text = (
                '{"action": "final_answer", "answer": "Insufficient evidence.", '
                '"abstained": true}'
            )

        token_est = max(1, len(text.split()))
        latency = 0.01
        return GenerationResult(
            text=text,
            tokens_generated=token_est,
            latency_sec=latency,
            tokens_per_sec=round(token_est / latency, 2),
            peak_memory_mb=12.5,
        )

    def unload(self) -> None:
        self.unloaded = True
