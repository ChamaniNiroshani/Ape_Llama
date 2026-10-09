"""Build the fine-tuning file(s) for M3 from dev_train + the public training data.

What it fixes in the public data (M2's file):
  * answer skew: ~70% of public answers are "1". Options are shuffled per question
    (seed 42) and the answer number updated, so answers end up ~25% each.
  * broken keys like "Level" instead of "level".
  * bad rows (not 4 options, answer not 1-4, empty question) are dropped.
  * duplicate questions (same normalised text) are kept once.
  * any question that is also in the full dev set is dropped (dev_heldout must stay unseen).
dev_train rows are copied unchanged (already balanced, official format).

    python tools/build_train.py --dev data/dev.json --dev-train data/dev_train.jsonl \
        --dev-heldout data/dev_heldout.jsonl --public data/public_dataset.jsonl --out-dir data
    -> data/train_all.jsonl   (dev_train + public easy/medium/hard)
    -> data/train_easy.jsonl  (dev_train + public easy only)
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from overlap_check import norm  # noqa: E402
from sinmmlu.data import load_questions, read_jsonl, write_jsonl  # noqa: E402


def public_rows(path: str, rng: random.Random, dev_norm: set[str], stats: Counter) -> list[dict]:
    out, seen = [], set()
    for i, row in enumerate(read_jsonl(path)):
        low = {str(k).strip().lower(): v for k, v in row.items()}
        q = str(low.get("question") or "").strip()
        opts = low.get("options") or low.get("choices") or []
        try:
            ans = int(str(low.get("answer")).strip())
        except ValueError:
            ans = -1
        if not q or len(opts) != 4 or not 1 <= ans <= 4:
            stats["dropped_bad"] += 1
            continue
        key = norm(q)
        if key in dev_norm:
            stats["dropped_in_dev"] += 1
            continue
        if key in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add(key)
        order = list(range(4))
        rng.shuffle(order)
        level = str(low.get("level") or low.get("difficulty") or "unknown").strip().lower()
        out.append({
            "id": f"pub_{low.get('id', i)}",
            "question": q,
            "choices": [opts[j] for j in order],
            "answer": order.index(ans - 1) + 1,
            "level": level,
            "source": "public",
        })
    return out


def dev_train_rows(path: str, heldout_norm: set[str], stats: Counter) -> list[dict]:
    rows = []
    for r in load_questions(path):
        if norm(r["question"]) in heldout_norm:  # same question text also sits in dev_heldout
            stats["dev_train_dropped_in_heldout"] += 1
            continue
        rows.append(r)
    return [{
        "id": f"devtrain_{r['id']}",
        "question": r["question"],
        "choices": r["options"],
        "answer": r["gold"] + 1,
        "level": r["level"],
        "source": "dev_train",
    } for r in rows]


def report(name: str, rows: list[dict]) -> None:
    ans = Counter(r["answer"] for r in rows)
    lv = Counter(r["level"] for r in rows)
    src = Counter(r["source"] for r in rows)
    pct = "  ".join(f"{k}:{100 * ans[k] / len(rows):.0f}%" for k in sorted(ans))
    print(f"{name}: {len(rows)} rows | answers {pct} | levels {dict(lv)} | sources {dict(src)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", required=True, help="FULL dev file (to make sure no dev question leaks in)")
    ap.add_argument("--dev-train", required=True)
    ap.add_argument("--dev-heldout", required=True, help="no training question may also be in here")
    ap.add_argument("--public", required=True)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    dev_norm = {norm(r["question"]) for r in load_questions(args.dev)}
    stats = Counter()
    pub = public_rows(args.public, random.Random(args.seed), dev_norm, stats)
    held_norm = {norm(r["question"]) for r in load_questions(args.dev_heldout)}
    dtr = dev_train_rows(args.dev_train, held_norm, stats)
    print(f"public kept {len(pub)}, dev_train kept {len(dtr)}  {dict(stats)}")

    out = Path(args.out_dir)
    sets = {"train_all.jsonl": dtr + pub, "train_easy.jsonl": dtr + [r for r in pub if r["level"] == "easy"]}
    for name, rows in sets.items():
        write_jsonl(rows, out / name)
        report(name, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
