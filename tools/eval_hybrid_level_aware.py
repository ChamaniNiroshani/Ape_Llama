"""Hybrid Level-Aware Evaluation (Zero-Shot + Adapter).

Evaluates and blends:
  - Zero-Shot Gemma 4 (si_basic, en_basic, si_teacher, perm4, subject-fewshot3)
  - LoRA Adapter (Run A v3 or gentle MLP real)
  - Level-Aware Routing (Easy -> fewshot+en+perm4, Medium -> perm4+teacher, Hard -> adapter perm4)
  - Position bias prior calibration (5-fold cross-validated)

Usage:
  python tools/eval_hybrid_level_aware.py \
      --adapter adapters/ft_gemma4_e4b_v3 \
      --input data/eval_v2.jsonl \
      --pool data/train_g4_real_clean.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peft import PeftModel
from sinmmlu.config import load_config
from sinmmlu.data import load_questions
from sinmmlu.modeling import load_model, load_tokenizer, set_determinism
import sinmmlu.scoring as scoring_mod
from sinmmlu.scoring import Scorer

LEVELS = ("easy", "medium", "hard")


def select_subject_fewshot(record, pool_list, k):
    if k <= 0 or not pool_list:
        return []
    subj = record.get("subject")
    s1 = [p for p in pool_list if subj and p.get("subject") == subj and p["level"] == record["level"] and p["id"] != record["id"]]
    s2 = [p for p in pool_list if (not subj or p.get("subject") != subj) and p["level"] == record["level"] and p["id"] != record["id"]]
    s3 = [p for p in pool_list if p["level"] != record["level"] and p["id"] != record["id"]]
    return (s1 + s2 + s3)[:k]


def to_mat(sc):
    m = np.full((len(sc), 4), -1e9)
    for i, r in enumerate(sc):
        m[i, : len(r)] = r[:4]
    return m


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def fit_prior(s):
    b = -np.log(softmax(s).mean(axis=0) + 1e-9)
    return b - b.mean()


def cv_pred(s, y, mode, k=5, seed=0):
    if mode == "raw":
        return s.argmax(axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    pred = np.zeros(len(y), dtype=int)
    for f in np.array_split(idx, k):
        tr = np.setdiff1d(idx, f)
        b = fit_prior(s[tr])
        pred[f] = (s[f] + b).argmax(axis=1)
    return pred


def report(pred, lv, y):
    out = {n: float((pred[lv == n] == y[lv == n]).mean()) * 100 for n in LEVELS}
    out["em"] = (out["easy"] + out["medium"]) / 2.0
    out["macro"] = float(np.mean([out[n] for n in LEVELS]))
    out["overall"] = float((pred == y).mean()) * 100
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/zs_gemma4_e4b_si_text.yaml")
    ap.add_argument("--adapter", default="outputs/ft_gemma4_e4b_real_mlp_gentle/adapter", help="Adapter directory or HF repo")
    ap.add_argument("--input", default="data/eval_v2.jsonl")
    ap.add_argument("--pool", default="data/train_g4_real_clean.jsonl")
    ap.add_argument("--out", default="outputs/eval_hybrid_raw.json")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    set_determinism(cfg["seed"])
    records = load_questions(args.input, cfg["data"]["answer_base"])
    pool = load_questions(args.pool, cfg["data"]["answer_base"]) if Path(args.pool).exists() else []

    tok = load_tokenizer(cfg["model"])
    base_model = load_model(cfg["model"])

    runs = {}

    # 1. Zero-shot scoring
    print("\n================ 1. ZERO-SHOT PASSES ================")
    for tpl in ("si_basic", "en_basic", "si_teacher"):
        c = copy.deepcopy(cfg)
        c["prompt"]["template"] = tpl
        print(f">>> [ZS] Scoring template: {tpl} ...")
        runs[tpl] = Scorer(base_model, tok, c, []).score(records)

    c_p4 = copy.deepcopy(cfg)
    c_p4["inference"]["permutations"] = 4
    print(">>> [ZS] Scoring si_basic (permutations=4) ...")
    runs["si_perm4"] = Scorer(base_model, tok, c_p4, []).score(records)

    if pool:
        orig_fn = scoring_mod.select_fewshot
        scoring_mod.select_fewshot = select_subject_fewshot
        try:
            c_fs = copy.deepcopy(cfg)
            c_fs["prompt"]["fewshot_k"] = 3
            c_fs["inference"]["batch_size"] = 2
            c_fs["inference"]["max_length"] = 2048
            print(">>> [ZS] Scoring Subject-Matched Few-Shot (k=3) ...")
            runs["fewshot3_subj"] = Scorer(base_model, tok, c_fs, pool).score(records)
        finally:
            scoring_mod.select_fewshot = orig_fn

    # 2. Adapter scoring
    ad_path = args.adapter
    if not Path(ad_path).exists() and (Path(ad_path) / "adapter").exists():
        ad_path = str(Path(ad_path) / "adapter")

    print(f"\n================ 2. ADAPTER PASSES ({ad_path}) ================")
    model = PeftModel.from_pretrained(base_model, ad_path)
    model.eval()

    for tpl in ("si_basic", "en_basic", "si_teacher"):
        c = copy.deepcopy(cfg)
        c["prompt"]["template"] = tpl
        print(f">>> [Adapter] Scoring template: {tpl} ...")
        runs[f"ft_{tpl}"] = Scorer(model, tok, c, []).score(records)

    c_p4 = copy.deepcopy(cfg)
    c_p4["inference"]["permutations"] = 4
    print(">>> [Adapter] Scoring si_basic (permutations=4) ...")
    runs["ft_perm4"] = Scorer(model, tok, c_p4, []).score(records)

    # Save raw logprobs
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"input": args.input, "runs": runs}), encoding="utf-8")
    print(f"\n[saved] Raw score matrices saved -> {out_p}")

    # Build combination matrices
    y = np.array([int(r["gold"]) for r in records])
    lv = np.array([r["level"] for r in records])
    mats = {k: to_mat(v) for k, v in runs.items()}

    s_si, s_en, s_tr, s_p4 = mats["si_basic"], mats["en_basic"], mats["si_teacher"], mats["si_perm4"]
    s_fs = mats.get("fewshot3_subj", s_p4)
    f_si, f_en, f_tr, f_p4 = mats["ft_si_basic"], mats["ft_en_basic"], mats["ft_si_teacher"], mats["ft_perm4"]

    combos = {}
    combos["1. ZS baseline (si_basic)"] = s_si
    combos["2. ZS perm4"] = s_p4

    # ZS Level-Aware
    zs_lvl = s_p4.copy()
    zs_lvl[lv == "easy"] = 0.4 * s_p4[lv == "easy"] + 0.3 * s_en[lv == "easy"] + 0.3 * s_fs[lv == "easy"]
    zs_lvl[lv == "medium"] = 0.7 * s_p4[lv == "medium"] + 0.3 * s_tr[lv == "medium"]
    combos["3. ZS Level-Aware (p4+en+fs / p4+tr)"] = zs_lvl

    # Adapter combos
    combos["4. Adapter si_basic"] = f_si
    combos["5. Adapter perm4"] = f_p4
    combos["6. Adapter perm4 + ensemble_3"] = 0.5 * f_p4 + 0.5 * ((f_si + f_en + f_tr) / 3.0)

    # Hybrid Level-Aware (Zero-Shot + Adapter)
    hyb_p4_ens = 0.5 * (0.5 * s_p4 + 0.5 * (s_si + s_en + s_tr) / 3.0) + 0.5 * (0.5 * f_p4 + 0.5 * (f_si + f_en + f_tr) / 3.0)
    combos["7. Hybrid (ZS + Adapter) perm4+ens3"] = hyb_p4_ens

    hyb_lvl = hyb_p4_ens.copy()
    hyb_lvl[lv == "easy"] = 0.4 * s_p4[lv == "easy"] + 0.3 * f_p4[lv == "easy"] + 0.3 * s_fs[lv == "easy"]
    hyb_lvl[lv == "medium"] = 0.5 * s_p4[lv == "medium"] + 0.5 * f_p4[lv == "medium"]
    hyb_lvl[lv == "hard"] = 0.5 * f_p4[lv == "hard"] + 0.5 * f_si[lv == "hard"]
    combos["8. Hybrid Level-Aware (Best All)"] = hyb_lvl

    base_em = 48.70
    print("\n" + "=" * 105)
    print(f"{'Method':<42} | {'Easy':>6} | {'Medium':>6} | {'Hard':>6} | {'(E+M)/2 (vs 48.7)':>18} | {'Macro':>6} | {'Overall':>7}")
    print("-" * 105)

    for name, m in combos.items():
        for mode in ("raw", "prior"):
            r = report(cv_pred(m, y, mode), lv, y)
            tag = f"{name} [{mode}]"
            print(f"{tag:<42} | {r['easy']:5.2f}% | {r['medium']:5.2f}% | {r['hard']:5.2f}% | {r['em']:5.2f}% ({r['em']-base_em:+5.2f})    | {r['macro']:5.2f}% | {r['overall']:6.2f}%")
        print("-" * 105)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
