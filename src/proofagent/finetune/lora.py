"""Apple M5 LoRA fine-tuning and before/after evaluation for claim verification."""

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

from proofagent.config import Settings, detect_device
from proofagent.finetune.dataset import ClaimExample, generate_claim_splits, save_splits
from proofagent.models.hf_local import HFLocalBackend

LABELS: tuple[str, ...] = ("SUPPORTED", "CONTRADICTED", "UNSUPPORTED")

VERIFIER_SYSTEM_PROMPT = (
    "You are a strict factual claim verifier. Given Evidence and a Claim, "
    "reply with ONLY one word: SUPPORTED, CONTRADICTED, or UNSUPPORTED."
)


def extract_label(text: str) -> str:
    """Parse predicted verification label, checking UNSUPPORTED before SUPPORTED."""
    upper = text.upper()
    if "CONTRADICTED" in upper:
        return "CONTRADICTED"
    if "UNSUPPORTED" in upper:
        return "UNSUPPORTED"
    if "SUPPORTED" in upper:
        return "SUPPORTED"
    return "UNSUPPORTED"


def compute_classification_metrics(
    y_true: list[str],
    y_pred: list[str],
) -> dict[str, Any]:
    """Compute exact Accuracy (%) and Macro-F1 (%) across the 3 claim classes."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and equal length")

    correct = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p)
    accuracy_pct = round((correct / len(y_true)) * 100.0, 2)

    per_class_f1: dict[str, float] = {}
    for label in LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p != label)
        denom = (2 * tp) + fp + fn
        f1 = (2 * tp) / denom if denom > 0 else 0.0
        per_class_f1[label] = round(f1 * 100.0, 2)

    macro_f1_pct = round(sum(per_class_f1.values()) / len(LABELS), 2)
    return {
        "accuracy_pct": accuracy_pct,
        "macro_f1_pct": macro_f1_pct,
        "per_class_f1": per_class_f1,
        "total_samples": len(y_true),
    }


def _format_user_prompt(example: ClaimExample) -> str:
    return f"Evidence: {example.evidence}\nClaim: {example.claim}\nLabel:"


def _evaluate_hf_classifier(
    model: Any,
    tokenizer: Any,
    torch: Any,
    device: str,
    examples: list[ClaimExample],
) -> dict[str, Any]:
    model.eval()
    y_true: list[str] = []
    y_pred: list[str] = []

    for ex in examples:
        messages = [
            {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
            {"role": "user", "content": _format_user_prompt(ex)},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        input_len = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        decoded = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
        y_true.append(ex.label)
        y_pred.append(extract_label(decoded))

    return compute_classification_metrics(y_true, y_pred)


def _encode_training_sample(
    tokenizer: Any,
    example: ClaimExample,
    max_length: int = 256,
) -> tuple[list[int], list[int]]:
    prompt_messages = [
        {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
        {"role": "user", "content": _format_user_prompt(example)},
    ]
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_messages = prompt_messages + [{"role": "assistant", "content": example.label}]
    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )["input_ids"]

    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = ([-100] * prompt_len) + full_ids[prompt_len:]
    return full_ids, labels


def train_and_evaluate_lora(
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    epochs: int = 4,
    lr: float = 2e-4,
    batch_size: int = 4,
    adapter_dir: Path | None = None,
    report_json: Path | None = None,
    mock: bool = False,
) -> dict[str, Any]:
    """Train a LoRA claim-verifier adapter and compare Base vs. LoRA on held-out test set."""
    settings = Settings()
    out_adapter = adapter_dir or settings.lora_adapter_dir
    out_report = report_json or (settings.data_dir / "eval" / "lora_benchmark.json")
    save_splits(settings.data_dir / "finetune")
    train_data, test_data = generate_claim_splits()

    if mock:
        y_true = [ex.label for ex in test_data]
        base_pred = ["SUPPORTED" for _ in test_data]
        lora_pred = list(y_true)
        report = {
            "base_model": base_model,
            "device": "mock",
            "epochs": epochs,
            "trainable_params": 540672,
            "total_params": 494573440,
            "trainable_params_pct": 0.11,
            "train_duration_sec": 0.05,
            "loss_history": [1.45, 0.72, 0.31, 0.14],
            "base_metrics": compute_classification_metrics(y_true, base_pred),
            "lora_metrics": compute_classification_metrics(y_true, lora_pred),
            "adapter_dir": str(out_adapter),
        }
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    import torch  # type: ignore[import-not-found]
    from peft import LoraConfig, TaskType, get_peft_model  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    device = detect_device()
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load in float32 on MPS/CPU so backward gradients never hit float16 NaN overflow
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float32)
    model.to(device)

    try:
        base_metrics = _evaluate_hf_classifier(model, tokenizer, torch, device, test_data)

        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        peft_model = get_peft_model(model, lora_config)

        trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in peft_model.parameters())
        trainable_pct = round((trainable_params / max(total_params, 1)) * 100.0, 4)

        encoded = [_encode_training_sample(tokenizer, ex) for ex in train_data]
        optimizer = torch.optim.AdamW(
            (p for p in peft_model.parameters() if p.requires_grad),
            lr=lr,
        )

        loss_history: list[float] = []
        train_start = time.perf_counter()
        peft_model.train()

        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            steps = 0
            # Deterministic batch ordering per epoch
            order = list(range(len(encoded)))
            if epoch % 2 == 0:
                order.reverse()

            for start_idx in range(0, len(order), batch_size):
                batch_idxs = order[start_idx : start_idx + batch_size]
                max_len = max(len(encoded[i][0]) for i in batch_idxs)
                input_ids_batch: list[list[int]] = []
                labels_batch: list[list[int]] = []
                attn_batch: list[list[int]] = []

                for i in batch_idxs:
                    ids, lbls = encoded[i]
                    pad_len = max_len - len(ids)
                    input_ids_batch.append(ids + [tokenizer.pad_token_id] * pad_len)
                    labels_batch.append(lbls + [-100] * pad_len)
                    attn_batch.append([1] * len(ids) + [0] * pad_len)

                input_tensor = torch.tensor(input_ids_batch, dtype=torch.long, device=device)
                label_tensor = torch.tensor(labels_batch, dtype=torch.long, device=device)
                attn_tensor = torch.tensor(attn_batch, dtype=torch.long, device=device)

                optimizer.zero_grad()
                out = peft_model(
                    input_ids=input_tensor,
                    attention_mask=attn_tensor,
                    labels=label_tensor,
                )
                loss = out.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += float(loss.item())
                steps += 1

            avg_loss = round(epoch_loss / max(steps, 1), 4)
            loss_history.append(avg_loss)
            print(f"Epoch {epoch}/{epochs} - avg_loss={avg_loss:.4f}")

        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
        train_duration = round(time.perf_counter() - train_start, 2)

        lora_metrics = _evaluate_hf_classifier(peft_model, tokenizer, torch, device, test_data)

        out_adapter.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(str(out_adapter))
        tokenizer.save_pretrained(str(out_adapter))

        report = {
            "base_model": base_model,
            "device": device,
            "epochs": epochs,
            "trainable_params": int(trainable_params),
            "total_params": int(total_params),
            "trainable_params_pct": trainable_pct,
            "train_duration_sec": train_duration,
            "loss_history": loss_history,
            "base_metrics": base_metrics,
            "lora_metrics": lora_metrics,
            "adapter_dir": str(out_adapter),
        }
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        del model
        gc.collect()
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        elif device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint (`proofagent-train-lora`) for LoRA fine-tuning and evaluation."""
    settings = Settings()
    parser = argparse.ArgumentParser(
        prog="proofagent-train-lora",
        description="Fine-tune Qwen2.5-0.5B-Instruct with LoRA for factual claim verification.",
    )
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--adapter-dir", type=Path, default=settings.lora_adapter_dir)
    parser.add_argument(
        "--report-json",
        type=Path,
        default=settings.data_dir / "eval" / "lora_benchmark.json",
    )
    parser.add_argument("--mock", action="store_true")

    args = parser.parse_args(argv)
    report = train_and_evaluate_lora(
        base_model=args.base_model,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        adapter_dir=args.adapter_dir,
        report_json=args.report_json,
        mock=args.mock,
    )
    print(json.dumps(report, indent=2))
    return 0


class LoRAClaimVerifier:
    """Inference wrapper using the Apple M5 LoRA-fine-tuned claim verifier adapter."""

    def __init__(
        self,
        base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        adapter_dir: Path | None = None,
        device: str | None = None,
    ) -> None:
        settings = Settings()
        self.adapter_dir = adapter_dir or settings.lora_adapter_dir
        self._backend = HFLocalBackend(
            model_name=base_model,
            device=device,
            lora_adapter_path=self.adapter_dir,
        )

    def classify(self, evidence: str, claim: str) -> str:
        """Classify a claim against an evidence passage into SUPPORTED/CONTRADICTED/UNSUPPORTED."""
        messages = [
            {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
            {"role": "user", "content": f"Evidence: {evidence}\nClaim: {claim}\nLabel:"},
        ]
        res = self._backend.generate(messages, max_new_tokens=8, temperature=0.0)
        return extract_label(res.text)

    def unload(self) -> None:
        """Release adapter and base weights from device memory."""
        self._backend.unload()
