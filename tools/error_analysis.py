"""Where does the model go wrong? Accuracy per subject (and level) from a
predictions file + the gold file. Weakest subjects first.

    python tools/error_analysis.py --pred outputs/pt_mix_all_base/dev_heldout.predictions.jsonl --gold data/dev_heldout.jsonl
    -> table on screen + errors_by_subject_easy.csv next to the predictions

Also prints how often each answer number (1-4) is predicted vs. correct,
which shows position bias (e.g. the model picks "4" too often).
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sinmmlu.data import load_questions, match_key, read_jsonl  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--level", default="easy", help="easy | medium | hard | all (default easy: our reliable eval)")
    args = ap.parse_args(argv)

    gold = {match_key(r): r for r in load_questions(args.gold)}
    pred = {match_key(p): int(p["answer"]) - 1 for p in read_jsonl(args.pred)}

    by_subj = defaultdict(lambda: [0, 0])  # subject -> [n, wrong]
    picked, correct = Counter(), Counter()
    for k, r in gold.items():
        if args.level != "all" and r["level"] != args.level:
            continue
        p = pred.get(k, -1)
        s = r.get("subject") or "unknown"
        by_subj[s][0] += 1
        by_subj[s][1] += int(p != r["gold"])
        picked[p + 1] += 1
        correct[r["gold"] + 1] += 1

    rows = sorted(
        ({"subject": s, "n": n, "wrong": w, "acc": round(100 * (n - w) / n, 1)} for s, (n, w) in by_subj.items()),
        key=lambda x: x["acc"],
    )
    total_n = sum(r["n"] for r in rows)
    total_w = sum(r["wrong"] for r in rows)
    print(f"level={args.level}  questions={total_n}  accuracy={100 * (total_n - total_w) / max(total_n, 1):.1f}%\n")
    print(f"{'subject':<32}{'n':>5}{'wrong':>7}{'acc%':>7}")
    for r in rows:
        print(f"{str(r['subject'])[:31]:<32}{r['n']:>5}{r['wrong']:>7}{r['acc']:>7}")

    print("\nanswer number:  predicted vs correct  (big gap = position bias)")
    for i in range(1, 5):
        print(f"  {i}: predicted {picked[i]:>4}   correct {correct[i]:>4}")

    out = Path(args.pred).parent / f"errors_by_subject_{args.level}.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["subject", "n", "wrong", "acc"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
