# Local LLM Inference on Unified Memory Hardware

Running open-weight Large Language Models (LLMs) locally guarantees data privacy and zero per-token API costs, making it essential for enterprise deployments with sensitive documents. However, local inference is bounded primarily by **memory bandwidth** and **memory capacity** rather than raw compute FLOPs.

## Estimating Model Memory Footprint

In standard half-precision inference (`float16` or `bfloat16`), each model parameter occupies **2 bytes** of memory. A straightforward capacity rule of thumb is:

- `0.5B` parameter model (`Qwen2.5-0.5B-Instruct`): ~1.0 GB for weights, roughly **1.3–1.6 GB** total including KV cache and runtime buffers.
- `1.5B` parameter model (`Qwen2.5-1.5B-Instruct`): ~3.0 GB for weights, roughly **3.5–4.0 GB** total at runtime.
- `3.0B` parameter model (`Qwen2.5-3B-Instruct`): ~6.0 GB for weights, roughly **6.8–7.5 GB** total at runtime.

On a `float32` CPU fallback, weights require **4 bytes per parameter**, doubling the memory footprint (e.g., 6.0 GB for weights alone on a 1.5B model).

## Apple Silicon Unified Memory & Device Selection

Apple Silicon machines (M-series chips) share a single **Unified Memory** pool between CPU and GPU cores via Metal Performance Shaders (`mps`). On a **16 GB unified memory** laptop, macOS itself reserves roughly 3–4 GB, leaving approximately **11–12 GB** usable for active ML workloads.

Because of this ceiling, a benchmark suite comparing multiple models **must execute models sequentially** and explicitly release memory between runs:

1. Delete references to the active model and tokenizer (`del model, tokenizer`).
2. Trigger Python garbage collection (`gc.collect()`).
3. Flush backend device allocators (`torch.mps.empty_cache()` on Apple Silicon or `torch.cuda.empty_cache()` on NVIDIA GPUs).

Holding a 1.5B model and a 3B model simultaneously in memory alongside a 470 MB multilingual embedding model would push peak usage close to swapping thresholds, severely degrading `tokens/sec` throughput.
