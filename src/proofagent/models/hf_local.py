"""Local Hugging Face Transformers backend with MPS/CUDA/CPU telemetry & cleanup."""

import gc
import resource
import sys
import time
from pathlib import Path
from typing import Any

from proofagent.config import detect_device
from proofagent.models.base import GenerationResult


def _process_rss_mb() -> float:
    """Return current process peak RSS in megabytes across macOS and Linux."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024


class HFLocalBackend:
    """Lazy-loading local Hugging Face causal LM runner with explicit memory unloading."""

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        lora_adapter_path: Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device or detect_device()
        self.lora_adapter_path = lora_adapter_path
        self._model: Any = None
        self._tokenizer: Any = None
        self._torch: Any = None

    def _ensure_loaded(self) -> tuple[Any, Any, Any]:
        if self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer, self._torch

        try:
            import torch  # type: ignore[import-not-found]
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForCausalLM,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise ImportError(
                "PyTorch and Transformers are required for local inference. "
                "Install them with: uv sync --extra local-llm"
            ) from exc

        dtype = torch.float16 if self.device in {"mps", "cuda"} else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
        )
        if (
            self.lora_adapter_path is not None
            and (self.lora_adapter_path / "adapter_config.json").exists()
        ):
            from peft import PeftModel  # type: ignore[import-not-found]

            model = PeftModel.from_pretrained(model, str(self.lora_adapter_path))
        model.to(self.device)
        model.eval()

        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        return model, tokenizer, torch

    def _measure_memory_mb(self, torch: Any) -> float:
        if self.device == "cuda" and torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if self.device == "mps" and hasattr(torch, "mps"):
            try:
                return round(torch.mps.current_allocated_memory() / (1024 * 1024), 2)
            except Exception:
                pass
        return round(_process_rss_mb(), 2)

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.1,
    ) -> GenerationResult:
        model, tokenizer, torch = self._ensure_loaded()

        if hasattr(tokenizer, "apply_chat_template"):
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            joined = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            prompt_text = f"{joined}\nassistant:"

        inputs = tokenizer(prompt_text, return_tensors="pt").to(self.device)
        input_len = int(inputs["input_ids"].shape[1])

        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature

        start = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)
        if self.device == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
        elif self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - start, 1e-6)

        generated_ids = outputs[0][input_len:]
        tokens_generated = int(generated_ids.shape[0])
        text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        return GenerationResult(
            text=text,
            tokens_generated=tokens_generated,
            latency_sec=round(elapsed, 4),
            tokens_per_sec=round(tokens_generated / elapsed, 2),
            peak_memory_mb=self._measure_memory_mb(torch),
        )

    def unload(self) -> None:
        """Delete loaded weights and flush MPS/CUDA memory caches."""
        torch = self._torch
        self._model = None
        self._tokenizer = None
        gc.collect()
        if torch is not None:
            if self.device == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()
            elif self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
        self._torch = None
