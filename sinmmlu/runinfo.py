"""Record what produced each result, so any score can be reproduced later."""

from __future__ import annotations

import csv
import datetime as dt
import json
import platform
import subprocess
from pathlib import Path

RESULTS_CSV = Path("results/results.csv")
FIELDS = [
    "time", "who", "config", "model", "adapter", "template", "fewshot_k",
    "permutations", "data_file", "n", "easy", "medium", "hard", "macro", "git_commit", "note",
]


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], stderr=subprocess.DEVNULL) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "no-git"


def env_info() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("torch", "transformers", "peft", "accelerate", "bitsandbytes"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    try:
        import torch

        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return info


def write_run_info(path: Path, cfg: dict, extra: dict) -> None:
    payload = {
        "time": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "config": cfg,
        "environment": env_info(),
        **extra,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def append_result(cfg: dict, data_file: str, result: dict, who: str = "", note: str = "") -> None:
    """Add one row to results/results.csv (the team's experiment log and,
    later, the report's ablation table)."""
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    new = not RESULTS_CSV.exists()
    acc = result["acc"]
    row = {
        "time": dt.datetime.now().isoformat(timespec="minutes"),
        "who": who,
        "config": cfg["name"],
        "model": cfg["model"]["name_or_path"],
        "adapter": cfg["model"]["adapter_path"] or "",
        "template": cfg["prompt"]["template"],
        "fewshot_k": cfg["prompt"]["fewshot_k"],
        "permutations": cfg["inference"]["permutations"],
        "data_file": data_file,
        "n": sum(result["count"].values()),
        "easy": f"{acc.get('easy', float('nan')) * 100:.2f}",
        "medium": f"{acc.get('medium', float('nan')) * 100:.2f}",
        "hard": f"{acc.get('hard', float('nan')) * 100:.2f}",
        "macro": f"{result['macro'] * 100:.2f}",
        "git_commit": git_commit(),
        "note": note,
    }
    with RESULTS_CSV.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
