"""Build the training subset for the Gemma 4 E4B fine-tune (Oct 17) from data/train_all_v3.jsonl.

    python tools/build_g4_subset.py
    -> data/train_g4_v3.jsonl

Why a subset: test is mostly Medium (1,105 of 2,146), our AI-generated Medium/Hard data did not transfer to the real
exam questions (Gemma-3 runs), and Easy is already strong. So: ALL real exam questions (olal past papers, dev_train),
all new Medium, a part of new Hard, and only some Easy. The `public` rows (mostly AI-generated) are left out.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sinmmlu.data import read_jsonl, write_jsonl  # noqa: E402

# (source, level) -> max rows (None = all)
PLANS = {
    # main candidate: real exam questions + new Medium/Hard + some Easy
    "v3": {
        ("olal", "medium"): None,
        ("olal", "hard"): None,
        ("dev_train", "easy"): None,
        ("v3", "medium"): None,
        ("v3", "hard"): 2500,
        ("v3", "easy"): 2000,
    },
    # control: real exam questions only (does the textbook / AI-generated data add anything?)
    "real": {
        ("olal", "medium"): None,
        ("olal", "hard"): None,
        ("dev_train", "easy"): None,
    },
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mix", choices=sorted(PLANS), default="v3", help="v3 -> data/train_g4_v3.jsonl | real -> data/train_g4_real.jsonl")
    args = ap.parse_args(argv)
    d = Path(args.data_dir)

    rows = read_jsonl(d / "train_all_v3.jsonl")
    rng = random.Random(args.seed)
    out = []
    for key, cap in PLANS[args.mix].items():
        pool = [r for r in rows if (r.get("source"), r.get("level")) == key]
        if cap is not None and len(pool) > cap:
            pool = rng.sample(pool, cap)
        print(f"{key}: {len(pool)}")
        out += pool
    rng.shuffle(out)
    write_jsonl(out, d / f"train_g4_{args.mix}.jsonl")
    print(f"-> train_g4_{args.mix} {len(out)} rows | levels {dict(Counter(r['level'] for r in out))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
