"""Application configuration and hardware device detection."""

from pathlib import Path

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def detect_device() -> str:
    """Detect the best available compute device ('mps', 'cuda', or 'cpu').

    Falls back gracefully to 'cpu' when PyTorch is not installed (e.g., lightweight CI).
    """
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return "cpu"

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Settings(BaseModel):
    """Runtime settings for ProofAgent RAG, Agent Loop, Auditor, and Benchmark."""

    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    use_reranker: bool = True
    rerank_candidate_pool: int = 10
    enable_self_correction: bool = True
    default_llm_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    benchmark_models: list[str] = Field(
        default_factory=lambda: [
            "Qwen/Qwen2.5-0.5B-Instruct",
            "Qwen/Qwen2.5-1.5B-Instruct",
            "Qwen/Qwen2.5-3B-Instruct",
        ]
    )
    max_agent_steps: int = 4
    chunk_size: int = 600
    chunk_overlap: int = 100
    top_k_retrieval: int = 4
    data_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "data")
    index_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "data" / "index")
    lora_adapter_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "data" / "lora_auditor"
    )
