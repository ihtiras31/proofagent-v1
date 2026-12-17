"""Tests for LLMBackend protocol, MockLLMBackend, and HFLocalBackend contracts."""

from proofagent.models import GenerationResult, HFLocalBackend, MockLLMBackend


def test_mock_llm_sequential_responses_and_telemetry() -> None:
    backend = MockLLMBackend(
        responses=["first response", "second response here"],
        model_name="mock-0.5b",
    )

    r1 = backend.generate([{"role": "user", "content": "hi"}])
    r2 = backend.generate([{"role": "user", "content": "next"}])
    r3 = backend.generate([{"role": "user", "content": "repeat last"}])

    assert isinstance(r1, GenerationResult)
    assert r1.text == "first response"
    assert r2.text == "second response here"
    assert r3.text == "second response here"
    assert backend.call_count == 3
    assert r2.tokens_generated == 3
    assert r2.tokens_per_sec > 0
    assert r2.peak_memory_mb > 0


def test_mock_llm_response_fn_and_unload() -> None:
    backend = MockLLMBackend(
        response_fn=lambda msgs: f"echo:{msgs[-1]['content']}",
    )
    res = backend.generate([{"role": "user", "content": "hello"}])
    assert res.text == "echo:hello"
    assert backend.unloaded is False

    backend.unload()
    assert backend.unloaded is True


def test_hf_local_backend_lazy_init_and_unload() -> None:
    backend = HFLocalBackend(model_name="Qwen/Qwen2.5-0.5B-Instruct", device="cpu")
    assert backend._model is None
    backend.unload()
    assert backend._model is None
