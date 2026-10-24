"""All-in-one zero-shot & inference boost experiment on eval_v2.jsonl.

Loads Gemma 4 E4B-it (text_only, 4-bit) ONCE and evaluates:
  1. Individual templates: si_basic, en_basic, si_teacher
  2. Level-specific routing: Easy -> en_basic, Medium -> si_teacher, Hard -> si_basic
  3. Prompt Logit Ensembling: average log-probs of (si_basic + en_basic + si_teacher)
  4. Cyclic Permutation Debiasing: permutations=4 on si_basic (and combined with ensemble)
  5. Subject-matched Few-Shot (k=3 from data/train_g4_real.jsonl or train_g4_real_clean.jsonl)
  6. Position-bias Calibration (unsupervised prior & 5-fold CV fitted bias) on all of the above.

Usage:
    python tools/eval_boost.py --input data/eval_v2.jsonl --fewshot-pool data/train_g4_real_clean.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sinmmlu.config import load_config
from sinmmlu.data import has_gold, load_questions
from sinmmlu.modeling import load_model, load_tokenizer, set_determinism
from sinmmlu.scoring import Scorer
from tools.calibrate import _matrix, _softmax, acc_by_level, cross_validate, fit_ce, fit_prior


def select_subject_fewshot(record: dict, pool: list[dict], k: int) -> list[dict]:
    if k <= 0 or not pool:
        return []
    subj = record.get("subject")
    same_subj_lvl = [
        p for p in pool
        if subj and p.get("subject") == subj and p["level"] == record["level"] and p["id"] != record["id"]
    ]
    same_lvl = [
        p for p in pool
        if (not subj or p.get("subject") != subj) and p["level"] == record["level"] and p["id"] != record["id"]
    ]
    other = [p for p in pool if p["level"] != record["level"] and p["id"] != record["id"]]
    return (same_subj_lvl + same_lvl + other)[:k]


def eval_scores(s: np.ndarray, y: np.ndarray, lv: np.ndarray) -> dict[str, float]:
    pred = s.argmax(axis=1)
    r = acc_by_level(pred, y, lv)
    r["em_avg"] = (r.get("easy", 0.0) + r.get("medium", 0.0)) / 2.0
    r["overall"] = float((pred == y).mean())
    return r


def eval_cv(s: np.ndarray, y: np.ndarray, lv: np.ndarray, method: str) -> dict[str, float]:
    pred = cross_validate(s, y, method)
    r = acc_by_level(pred, y, lv)
    r["em_avg"] = (r.get("easy", 0.0) + r.get("medium", 0.0)) / 2.0
    r["overall"] = float((pred == y).mean())
    return r


def print_row(name: str, r: dict[str, float], base_em: float) -> None:
    em = r["em_avg"] * 100
    diff = em - base_em
    print(
        f"{name:<36} | {r['easy']*100:6.2f}% | {r['medium']*100:6.2f}% | {r['hard']*100:6.2f}% | "
        f"{em:6.2f}% ({diff:+5.2f}) | {r['macro']*100:6.2f}% | {r['overall']*100:6.2f}%"
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/zs_gemma4_e4b_si_text.yaml")
    ap.add_argument("--adapter", help="optional LoRA adapter folder to load on top of base model")
    ap.add_argument("--input", default="data/eval_v2.jsonl")
    ap.add_argument("--fewshot-pool", default="data/train_g4_real_clean.jsonl")
    ap.add_argument("--out", default="outputs/calib/eval_boost_scores.json")
    ap.add_argument("--skip-perm4", action="store_true", help="skip permutations=4 run")
    ap.add_argument("--from-saved", help="re-analyse saved json without GPU")
    args = ap.parse_args(argv)

    if args.from_saved:
        data = json.loads(Path(args.from_saved).read_text(encoding="utf-8"))
    else:
        cfg = load_config(args.config)
        if args.adapter:
            cfg["model"]["adapter_path"] = args.adapter
        set_determinism(cfg["seed"])
        records = load_questions(args.input, cfg["data"]["answer_base"])
        if not has_gold(records):
            sys.exit("--input must have gold answers")

        pool = []
        if args.fewshot_pool and Path(args.fewshot_pool).exists():
            pool = load_questions(args.fewshot_pool, cfg["data"]["answer_base"])
            print(f"[pool] loaded {len(pool)} few-shot pool examples from {args.fewshot_pool}")

        tok = load_tokenizer(cfg["model"])
        model = load_model(cfg["model"])

        runs: dict[str, list[list[float]]] = {}

        # 1. Single-pass templates: si_basic, en_basic, si_teacher
        for tpl in ("si_basic", "en_basic", "si_teacher"):
            c = copy.deepcopy(cfg)
            c["prompt"]["template"] = tpl
            c["inference"]["permutations"] = 1
            print(f"\n>>> Scoring template: {tpl} (permutations=1) ...")
            runs[tpl] = Scorer(model, tok, c, []).score(records)

        # 2. Cyclic permutations=4 on si_basic
        if not args.skip_perm4:
            c_p4 = copy.deepcopy(cfg)
            c_p4["prompt"]["template"] = "si_basic"
            c_p4["inference"]["permutations"] = 4
            print("\n>>> Scoring si_basic with permutations=4 ...")
            runs["si_perm4"] = Scorer(model, tok, c_p4, []).score(records)

        # 3. Subject-matched 3-shot (if pool exists)
        if pool:
            import sinmmlu.scoring as scoring_mod
            orig_select = scoring_mod.select_fewshot
            scoring_mod.select_fewshot = select_subject_fewshot
            try:
                c_fs = copy.deepcopy(cfg)
                c_fs["prompt"]["template"] = "si_basic"
                c_fs["prompt"]["fewshot_k"] = 3
                c_fs["inference"]["batch_size"] = 2
                c_fs["inference"]["max_length"] = 2048
                print("\n>>> Scoring Subject-Matched Few-Shot (k=3) ...")
                runs["si_fewshot3_subj"] = Scorer(model, tok, c_fs, pool).score(records)
            finally:
                scoring_mod.select_fewshot = orig_select

        data = {
            \"input\": args.input,
            \"levels\": [r[\"level\"] for r in records],
            \"gold\": [int(r[\"gold\"]) for r in records],
            \"runs\": runs,
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(data), encoding=\"utf-8\")
        print(f\"\n[saved] all raw log-probs -> {out_path}\")

    y = np.array(data[\"gold\"])
    lv = np.array(data[\"levels\"])
    mats = {k: _matrix(v) for k, v in data[\"runs\"].items()}

    # Build combined score matrices
    s_si = mats[\"si_basic\"]
    s_en = mats[\"en_basic\"]
    s_tr = mats[\"si_teacher\"]

    # Level-routed matrix: Easy -> en_basic, Medium -> si_teacher, Hard -> si_basic
    s_routed = s_si.copy()
    s_routed[lv == \"easy\"] = s_en[lv == \"easy\"]
    s_routed[lv == \"medium\"] = s_tr[lv == \"medium\"]
    mats[\"level_routed (en/teacher/si)\"] = s_routed

    # Prompt Ensembles (log-prob averaging)
    mats[\"ensemble_3 (si+en+teacher)\"] = (s_si + s_en + s_tr) / 3.0
    mats[\"ensemble_2 (en+teacher)\"] = (s_en + s_tr) / 2.0

    if \"si_perm4\" in mats:
        s_p4 = mats[\"si_perm4\"]
        mats[\"perm4 + ensemble_3\"] = 0.5 * s_p4 + 0.5 * mats[\"ensemble_3 (si+en+teacher)\"]
        s_routed_p4 = s_p4.copy()
        s_routed_p4[lv == \"easy\"] = 0.5 * s_p4[lv == \"easy\"] + 0.5 * s_en[lv == \"easy\"]
        s_routed_p4[lv == \"medium\"] = 0.5 * s_p4[lv == \"medium\"] + 0.5 * s_tr[lv == \"medium\"]
        mats[\"perm4 + level_routed\"] = s_routed_p4

    base_r = eval_scores(s_si, y, lv)
    base_em = base_r[\"em_avg\"] * 100

    print(\"\n\" + \"=\" * 100)
    print(f\"{'Method (Raw & Calibrated)':<36} | {'Easy':>7} | {'Medium':>7} | {'Hard':>7} | {'(E+M)/2 (vs ZS)':>15} | {'Macro':>7} | {'Overall':>7}\")
    print(\"-\" * 100)

    best_name, best_em, best_mat, best_mode = \"si_basic\", base_em, s_si, \"raw\"

    for name, mat in mats.items():
        r_raw = eval_scores(mat, y, lv)
        print_row(f\"{name} [raw]\", r_raw, base_em)
        if r_raw[\"em_avg\"] * 100 > best_em:
            best_name, best_em, best_mat, best_mode = name, r_raw[\"em_avg\"] * 100, mat, \"raw\"

        for mode in (\"prior\", \"fitted\"):
            r_cal = eval_cv(mat, y, lv, mode)
            print_row(f\"  + calib ({mode})\", r_cal, base_em)
            if r_cal[\"em_avg\"] * 100 > best_em:
                best_name, best_em, best_mat, best_mode = name, r_cal[\"em_avg\"] * 100, mat, mode
        print(\"-\" * 100)

    print(f\"\n🏆 BEST ON (Easy + Medium)/2: {best_name} [{best_mode}] -> {best_em:.2f}% ({best_em - base_em:+.2f} pts over si_basic)\")
    b_prior = np.round(fit_prior(best_mat), 4).tolist()
    b_fit = np.round(fit_ce(best_mat, y), 4).tolist()
    print(f\"   option_bias (prior, unsupervised): {b_prior}\")
    print(f\"   option_bias (fitted on eval_v2)  : {b_fit}\")
    return 0


if __name__ == \"__main__\":
    raise SystemExit(main())
