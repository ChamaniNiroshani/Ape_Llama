"""Score a predictions file against a file with gold answers.

Uses the official metric: accuracy per level + macro average (E + M + H) / 3.

    python evaluate.py --pred outputs/qwen25_7b/dev_heldout.predictions.jsonl --gold data/dev_heldout.jsonl
"""

from __future__ import annotations

import argparse
import sys

from sinmmlu.data import load_questions, match_key, read_jsonl
from sinmmlu.metrics import accuracy_by_level, format_report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--gold-answer-base", default="auto", help="auto | 0 | 1")
    ap.add_argument("--pred-answer-base", type=int, default=1)
    args = ap.parse_args(argv)

    gold = {match_key(r): r for r in load_questions(args.gold, args.gold_answer_base)}
    preds = {match_key(p): int(p["answer"]) - args.pred_answer_base for p in read_jsonl(args.pred)}

    missing = [i for i in gold if i not in preds]
    extra = [i for i in preds if i not in gold]
    if missing:
        print(f"WARNING: {len(missing)} gold ids have no prediction (counted wrong), e.g. {missing[:3]}", file=sys.stderr)
    if extra:
        print(f"WARNING: {len(extra)} predictions have unknown ids, e.g. {extra[:3]}", file=sys.stderr)

    ids = list(gold)
    result = accuracy_by_level(
        [gold[i]["level"] for i in ids],
        [preds.get(i, -1) for i in ids],
        [gold[i]["gold"] for i in ids],
    )
    print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
