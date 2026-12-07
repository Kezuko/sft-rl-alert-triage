"""Model loading helpers shared by training and evaluation."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def precision_flags() -> dict:
    """bf16 on GPUs that support it (A100, L4); otherwise full fp32 (e.g. Colab's T4).

    fp32 is slower than fp16 but avoids fp16 overflow problems, and a 0.5B model fits easily.
    """
    # Check the hardware generation, not torch.cuda.is_bf16_supported(): recent PyTorch reports True on a
    # T4 (bf16 is emulated there), but TRL's training kernels need native bf16 (compute capability 8.0+).
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return {"bf16": True, "fp16": False}
    return {"bf16": False, "fp16": False}


def model_dtype():
    return torch.bfloat16 if precision_flags()["bf16"] else torch.float32


def load(model_path: str, adapter: str | None = None):
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"  # required for batched generation with decoder-only models
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=model_dtype())
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), tok
