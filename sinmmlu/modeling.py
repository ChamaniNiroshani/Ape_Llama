"""Model and tokenizer loading + parameter counting (the 8B rule)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch

LIMIT = 8_000_000_000


def set_determinism(seed: int) -> None:
    """Same input -> same predictions on every run (needed for verification)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def pick_dtype(name: str):
    if name == "auto":
        if torch.cuda.is_available():
            # T4/P100 (Kaggle, free Colab) have no fast bf16 -> float16
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    return getattr(torch, name)


def load_tokenizer(model_cfg: dict):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        model_cfg["name_or_path"],
        revision=model_cfg["revision"],
        trust_remote_code=model_cfg["trust_remote_code"],
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # last position = next-token prediction for every row
    return tok


def load_model(model_cfg: dict, for_training: bool = False):
    from transformers import AutoModelForCausalLM

    kwargs = {
        "revision": model_cfg["revision"],
        "trust_remote_code": model_cfg["trust_remote_code"],
        "dtype": pick_dtype(model_cfg["dtype"]),
    }
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    if model_cfg["load_in_4bit"]:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=kwargs["dtype"] if kwargs["dtype"] != torch.float32 else torch.float16,
        )

    if model_cfg.get("text_only"):
        from transformers import AutoConfig

        full = AutoConfig.from_pretrained(
            model_cfg["name_or_path"], revision=model_cfg["revision"], trust_remote_code=model_cfg["trust_remote_code"]
        )
        kwargs["config"] = getattr(full, "text_config", full)
        # multimodal checkpoints store the text weights as model.language_model.* ; the text-only class wants model.*
        # (vision/audio tensors have no counterpart in the text-only model, so they are not loaded)
        kwargs["key_mapping"] = {r"^model\.language_model\.": "model."}
        model, info = AutoModelForCausalLM.from_pretrained(model_cfg["name_or_path"], output_loading_info=True, **kwargs)
        tied = getattr(kwargs["config"], "tie_word_embeddings", False)
        missing = [k for k in info["missing_keys"] if not (tied and k == "lm_head.weight")]
        if missing:  # a name mismatch would leave random weights and silently ruin the score
            raise RuntimeError(f"text_only load: {len(missing)} weights missing, e.g. {missing[:5]}")
        print(f"[model] text_only: {type(model).__name__}, ignored {len(info['unexpected_keys'])} non-text tensors")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_cfg["name_or_path"], **kwargs)

    if model_cfg.get("adapter_path") and not for_training:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, model_cfg["adapter_path"])
    if not for_training:
        model.eval()
    return model


def prepare_for_kbit_training(model, use_gradient_checkpointing: bool, fp32_below: int = 100_000_000):
    """peft.prepare_model_for_kbit_training, except that only SMALL fp16/bf16 parameters (norms) become float32.

    peft casts every non-quantised parameter. Gemma 4 E4B has a 2.8 B-parameter per-layer embedding table
    (10.5 GiB in float32), which does not fit on a 15 GB T4 (OOM on Oct 17). Big tables stay in half precision.
    """
    for p in model.parameters():
        p.requires_grad = False
        if p.dtype in (torch.float16, torch.bfloat16) and p.numel() < fp32_below:
            p.data = p.data.to(torch.float32)
    if use_gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    return model


def count_parameters(model) -> int:
    """Parameters of the loaded model (base + any adapter).

    Note: 4-bit loading packs two weights per stored element, so for a
    4-bit model this UNDER-counts. Use tools/count_params.py (reads the
    original checkpoint) for the number that goes in the manifest.
    """
    return sum(p.numel() for p in model.parameters())


def describe_budget(n_params: int) -> str:
    status = "OK" if n_params <= LIMIT else "OVER THE 8B LIMIT"
    return f"{n_params:,} params ({n_params / 1e9:.3f}B) -> {status}"
