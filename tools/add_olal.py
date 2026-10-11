"""Add M2's O/L + A/L past-paper MCQs (v2 data) to the training data.

    python tools/add_olal.py --v2 data/all-ol-al-after-remove-dup.jsonl
    -> data/olal_heldout.jsonl  (--holdout medium + --holdout hard, NEVER trained on: real exam questions
                                 -> a better medium/hard check than the generated pub_heldout)
    -> data/train_all_v2.jsonl  (train_all + the rest of v2)
    -> data/eval_v2.jsonl       (dev_heldout easy + olal_heldout medium/hard -> one macro score)

Cleaning: removes "[cite: ...]" tags left by the extraction tool, removes options that were
copied into the question text ("(1) ... (4)"), drops rows without exactly one answer 1-4,
drops duplicates and anything already in dev / train_all / eval files, shuffles options (seed 42).
eval_all.jsonl and dev_heldout.jsonl are NOT changed.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from overlap_check import norm  # noqa: E402
from sinmmlu.data import load_questions, read_jsonl, write_jsonl  # noqa: E402

CITE = re.compile(r"\s*\[cite[^\]]*\]")
EMBEDDED = re.compile(r"\n\s*\(1\).*", re.S)


def clean(text) -> str:
    return CITE.sub("", str(text or "")).strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v2", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--holdout", type=int, default=150, help="held-out rows per level (medium, hard)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    d = Path(args.data_dir)

    known = set()
    for f in ["dev.json", "train_all.jsonl", "eval_all.jsonl", "dev_heldout.jsonl", "pub_heldout.jsonl"]:
        known |= {norm(r["question"]) for r in load_questions(d / f)}

    stats, seen, rows = Counter(), set(), []
    rng = random.Random(args.seed)
    for i, r in enumerate(read_jsonl(args.v2)):
        q = EMBEDDED.sub("", clean(r.get("question")))
        opts = [clean(o) for o in (r.get("options") or r.get("choices") or [])]
        ans = clean(r.get("answer"))
        if not q or len(opts) != 4 or any(not o for o in opts) or ans not in {"1", "2", "3", "4"}:
            stats["dropped_bad"] += 1
            continue
        key = norm(q)
        if key in known:
            stats["dropped_known"] += 1
            continue
        if key in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add(key)
        order = list(range(4))
        rng.shuffle(order)
        rows.append({
            "id": f"olal_{r.get('id', i)}",
            "question": q,
            "choices": [opts[j] for j in order],
            "answer": order.index(int(ans) - 1) + 1,
            "level": str(r.get("level") or "unknown").strip().lower(),
            "source": "olal",
        })
    print(f"v2 kept {len(rows)}  {dict(stats)}  levels {dict(Counter(r['level'] for r in rows))}")

    held = []
    pick = random.Random(args.seed)
    for level in ("medium", "hard"):
        pool = [r for r in rows if r["level"] == level]
        held += pick.sample(pool, min(args.holdout, len(pool)))
    held_ids = {r["id"] for r in held}
    train_new = [r for r in rows if r["id"] not in held_ids]

    train_all = read_jsonl(d / "train_all.jsonl")
    dev_held = read_jsonl(d / "dev_heldout.jsonl")
    write_jsonl(held, d / "olal_heldout.jsonl")
    write_jsonl(train_all + train_new, d / "train_all_v2.jsonl")
    write_jsonl(dev_held + held, d / "eval_v2.jsonl")
    print(f"-> olal_heldout {len(held)} | train_all_v2 {len(train_all) + len(train_new)} "
          f"(train_all {len(train_all)} + v2 {len(train_new)}) | eval_v2 {len(dev_held) + len(held)}")
    print("answer balance in v2 train rows:", dict(sorted(Counter(r['answer'] for r in train_new).items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
