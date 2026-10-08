"""Split the dev set into a TRAIN part and a HELD-OUT part.

Use TRAIN for few-shot examples and fine-tuning; use HELD-OUT only for
measuring scores. Measuring on data the system has seen gives fake-high
numbers (overfitting). The split keeps the easy/medium/hard proportions and
is identical every time for the same seed, so everyone on the team uses the
same split.

    python tools/split_dev.py --dev data/dev.json --heldout-ratio 0.3   (.json array or .jsonl)
    -> data/dev_train.jsonl, data/dev_heldout.jsonl
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sinmmlu.data import level_of, read_jsonl, row_ids, write_jsonl  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--heldout-ratio", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=None, help="default: same folder as --dev")
    args = ap.parse_args(argv)

    rows = read_jsonl(args.dev)
    # give every row a stable id taken from the FULL dev file, so ids match across splits
    for rid, row in zip(row_ids(rows), rows):
        row.setdefault("id", rid)
    by_level = defaultdict(list)
    for row in rows:
        level = str(level_of(row) or "unknown").strip().lower()
        by_level[level].append(row)

    rng = random.Random(args.seed)
    train, held = [], []
    for level in sorted(by_level):
        items = by_level[level][:]
        rng.shuffle(items)
        k = round(len(items) * args.heldout_ratio)
        held += items[:k]
        train += items[k:]
        print(f"{level:<8} total {len(items):>5}  train {len(items) - k:>5}  held-out {k:>5}")

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.dev).parent
    stem = Path(args.dev).stem
    write_jsonl(train, out_dir / f"{stem}_train.jsonl")
    write_jsonl(held, out_dir / f"{stem}_heldout.jsonl")
    print(f"-> {out_dir / f'{stem}_train.jsonl'}\n-> {out_dir / f'{stem}_heldout.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
