"""Position-bias calibration for logit scoring (no extra runtime at test time).

The model may prefer some option numbers ("3" more than "1") regardless of the content. A small
bias vector b = [b1..b4] added to the option log-probs can fix that. This script:

  1. (GPU) scores a dev file WITH gold answers once and saves the raw option log-probs
        python tools/calibrate.py --config configs/final_gemma4_zs.yaml --input data/eval_v2.jsonl
  2. (CPU, also works alone on the saved scores) compares, by 5-fold cross-validation:
        raw    : argmax of the log-probs (what we submit now)
        prior  : subtract log(mean predicted prob per option)  (unsupervised, no gold needed)
        fitted : bias fitted on gold with cross-entropy (4 parameters)
        python tools/calibrate.py --scores outputs/calib/<name>.scores.json
  3. prints a verdict + the YAML line `option_bias: [...]` to paste into a config.

Only accuracy numbers are printed, never question text.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root

LEVELS = ("easy", "medium", "hard")
NEG = -1e9


def _matrix(scores):
    s = np.full((len(scores), 4), NEG)
    for i, row in enumerate(scores):
        s[i, : len(row)] = row[:4]
    return s


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_prior(s):
    """b = -log(mean prob of each option): makes the average prediction uniform."""
    b = -np.log(_softmax(s).mean(axis=0) + 1e-9)
    return b - b.mean()


def fit_ce(s, y, l2=1e-2, iters=400, lr=0.5):
    """4 bias parameters by gradient descent on the cross-entropy (convex, tiny)."""
    b = np.zeros(4)
    onehot = np.eye(4)[y]
    for _ in range(iters):
        p = _softmax(s + b)
        b -= lr * ((p - onehot).mean(axis=0) + l2 * b)
    return b - b.mean()


def acc_by_level(pred, y, lv):
    out = {}
    for name in LEVELS:
        m = lv == name
        if m.any():
            out[name] = float((pred[m] == y[m]).mean())
    out["macro"] = float(np.mean([out[n] for n in LEVELS if n in out]))
    return out


def cross_validate(s, y, method, k=5, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    pred = np.zeros(len(y), dtype=int)
    for f in np.array_split(idx, k):
        train = np.setdiff1d(idx, f)
        if method == "raw":
            b = np.zeros(4)
        elif method == "prior":
            b = fit_prior(s[train])  # no gold used
        else:
            b = fit_ce(s[train], y[train])
        pred[f] = (s[f] + b).argmax(axis=1)
    return pred


def analyse(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    s = _matrix(d["scores"])
    y = np.array(d["gold"])
    lv = np.array(d["levels"])
    print(f"[calib] {len(y)} questions from {path}")
    print("[calib] gold distribution     :", np.round(np.bincount(y, minlength=4) / len(y), 3).tolist())
    raw_pred = s.argmax(axis=1)
    print("[calib] predicted distribution:", np.round(np.bincount(raw_pred, minlength=4) / len(y), 3).tolist(),
          "(close to gold = little position bias)")
    print("[calib] mean predicted prob   :", np.round(_softmax(s).mean(axis=0), 3).tolist())

    results = {m: acc_by_level(cross_validate(s, y, m), y, lv) for m in ("raw", "prior", "fitted")}
    cols = (*LEVELS, "macro")
    print(f"\n{'method':<8} " + " ".join(f"{n:>8}" for n in cols) + "   (5-fold CV, %)")
    for m, r in results.items():
        print(f"{m:<8} " + " ".join(f"{r.get(n, float('nan')) * 100:>8.2f}" for n in cols))

    b_prior, b_fit = fit_prior(s), fit_ce(s, y)
    print("\n[calib] bias (prior) :", np.round(b_prior, 3).tolist())
    print("[calib] bias (fitted):", np.round(b_fit, 3).tolist())

    # judge on Easy+Medium (Hard is unreliable): need a clear gain and no loss on either
    em = lambda r: (r["easy"] + r["medium"]) / 2
    best, best_gain = None, 0.0
    for m in ("prior", "fitted"):
        gain = (em(results[m]) - em(results["raw"])) * 100
        ok = results[m]["easy"] >= results["raw"]["easy"] - 0.005 and results[m]["medium"] >= results["raw"]["medium"] - 0.005
        print(f"[calib] {m}: Easy+Medium gain {gain:+.2f} pts" + ("" if ok else "  (Easy or Medium got worse)"))
        if ok and gain > best_gain:
            best, best_gain = m, gain
    print()
    if best is None or best_gain < 1.5:
        print("[calib] VERDICT: no clear gain (< +1.5 pts on Easy+Medium). Not worth submitting; keep option_bias unset.")
    else:
        b = b_prior if best == "prior" else b_fit
        print(f"[calib] VERDICT: '{best}' gives {best_gain:+.2f} pts (n is small: confirm with ONE Codabench probe).")
        print("[calib] paste under `inference:` in a config:")
        print("  option_bias:", np.round(b, 4).tolist())


def score_dev(args):
    from sinmmlu.config import load_config
    from sinmmlu.data import has_gold, load_questions
    from sinmmlu.modeling import load_model, load_tokenizer, set_determinism
    from sinmmlu.scoring import Scorer

    cfg = load_config(args.config)
    set_determinism(cfg["seed"])
    records = load_questions(args.input, cfg["data"]["answer_base"])
    if not has_gold(records):
        sys.exit("--input must have gold answers")
    tok = load_tokenizer(cfg["model"])
    model = load_model(cfg["model"])
    scores = Scorer(model, tok, cfg, []).score(records)
    out = Path(args.out or f"outputs/calib/{cfg['name']}.scores.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "config": cfg["name"], "input": args.input,
        "levels": [r["level"] for r in records], "gold": [int(r["gold"]) for r in records], "scores": scores,
    }), encoding="utf-8")
    print(f"[calib] raw option log-probs saved -> {out}")
    return str(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="predict config (GPU step)")
    ap.add_argument("--input", help="dev jsonl WITH gold answers, e.g. data/eval_v2.jsonl (GPU step)")
    ap.add_argument("--out", help="where to save the scores (default outputs/calib/<config>.scores.json)")
    ap.add_argument("--scores", help="analyse already saved scores (CPU only, no model)")
    args = ap.parse_args(argv)
    if args.scores:
        analyse(args.scores)
    else:
        if not (args.config and args.input):
            ap.error("give --config and --input (scores the dev file), or --scores <file>")
        analyse(score_dev(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
