"""Load experiment configs (YAML) with defaults.

One YAML file = one experiment. To try something new, copy a config and
change it; don't edit the Python code. That keeps every leaderboard
submission reproducible from (git commit + config file).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "name": None,  # defaults to the config file name
    "seed": 42,
    "model": {
        "name_or_path": None,  # Hugging Face id or local folder
        "revision": None,  # pin a HF commit hash for the final run
        "dtype": "auto",  # auto | bfloat16 | float16 | float32
        "load_in_4bit": False,  # needs bitsandbytes + GPU
        "adapter_path": None,  # LoRA adapter folder (from train.py)
        "trust_remote_code": False,
        # multimodal checkpoints (Gemma 4): build only the text model, so vision/audio encoders are never loaded
        # (organisers: unused encoders do not count towards 8B). Fails if any text weight is missing.
        "text_only": False,
    },
    "prompt": {
        "template": "si_basic",  # see sinmmlu/prompts.py TEMPLATES
        "fewshot_k": 0,  # number of solved examples in the prompt
        "fewshot_file": None,  # jsonl with gold answers (dev TRAIN split only)
        "use_chat_template": "auto",  # auto | true | false
        "chat_template_kwargs": {},  # e.g. {enable_thinking: false} for Qwen3
    },
    "inference": {
        "batch_size": 4,
        "max_length": 2048,  # prompts longer than this are left-truncated
        "permutations": 1,  # >1 = average over cyclic option orders (debias)
        "option_bias": None,  # optional [b1..b4] added to the option log-probs (position-bias correction, tools/calibrate.py)
    },
    "data": {
        "answer_base": "auto",  # gold labels: auto | 0 | 1
    },
    "output": {
        "answer_base": 1,  # predictions.jsonl uses "1".."4" (check with organisers)
    },
    "train": {
        "train_file": None,
        "eval_file": None,
        "output_dir": "outputs/adapter",
        "epochs": 2,
        "learning_rate": 2.0e-4,
        "batch_size": 2,
        "grad_accum": 8,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "gradient_checkpointing": True,
        "rotate_options": True,  # move the right answer to every position equally
        "logging_steps": 10,
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = _merge(DEFAULTS, user_cfg)
    if overrides:
        cfg = _merge(cfg, overrides)
    if not cfg["name"]:
        cfg["name"] = path.stem
    if not cfg["model"]["name_or_path"]:
        raise ValueError(f"{path}: model.name_or_path is required")
    return cfg
