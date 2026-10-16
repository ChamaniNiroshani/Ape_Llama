"""Add the Oct 16 data (data/new-final-data/{easy,medium,hard}) to the training data (v3).

    python tools/add_v3.py
    -> data/new_v3_clean.jsonl   (only the cleaned NEW rows, with level + subject)
    -> data/train_all_v3.jsonl   (train_all_v2 + the new rows)

The input files are not changed. Cleaning (same rules as add_olal.py): "[cite: ...]" tags and options copied
into the question text are removed; rows without exactly 4 non-empty options or without an answer 1-4 are
dropped (e.g. hard rows with answer "5" or only 3 choices); duplicates inside the new data are dropped; anything
whose question is already in our dev / training / eval files is dropped; options are shuffled (seed 42).
Test set: rows with the same question AND the same options as a test question are dropped; only counts are printed.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_olal import EMBEDDED, clean  # noqa: E402
from overlap_check import norm  # noqa: E402
from sinmmlu.data import load_questions, read_jsonl, write_jsonl  # noqa: E402

KNOWN_FILES = [
    "dev.json", "train_all.jsonl", "train_all_v2.jsonl", "eval_all.jsonl", "eval_v2.jsonl",
    "dev_heldout.jsonl", "pub_heldout.jsonl", "olal_heldout.jsonl",
]


def read_rows(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig")
    if text.lstrip().startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--new", default="new-final-data", help="folder inside --data-dir with easy/ medium/ hard/")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    d = Path(args.data_dir)

    known = set()
    for f in KNOWN_FILES:
        if (d / f).exists():
            known |= {norm(r["question"]) for r in load_questions(d / f)}
    test_keys, test_questions = set(), set()
    if (d / "test").exists():
        for r in load_questions(d / "test"):
            test_questions.add(norm(r["question"]))
            test_keys.add((norm(r["question"]), tuple(norm(o) for o in r["options"][:4])))
    print(f"known questions: {len(known)} | test questions: {len(test_keys)}")

    rng = random.Random(args.seed)
    seen, rows = set(), []
    short_test_match = 0
    for level in ("easy", "medium", "hard"):
        stats = Counter()
        for path in sorted((d / args.new / level).glob("*")):
            for i, r in enumerate(read_rows(path)):
                q = EMBEDDED.sub("", clean(r.get("question")))
                opts = [clean(o) for o in (r.get("choices") or r.get("options") or [])]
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
                if (key, tuple(norm(o) for o in opts)) in test_keys:
                    stats["dropped_test_overlap"] += 1
                    continue
                if key in test_questions:
                    short_test_match += 1
                seen.add(key)
                order = list(range(4))
                rng.shuffle(order)
                rows.append({
                    "id": f"v3_{level}_{path.stem[:12]}_{i}",
                    "question": q,
                    "choices": [opts[j] for j in order],
                    "answer": order.index(int(ans) - 1) + 1,
                    "level": level,
                    "subject": str(r.get("subject") or "").strip(),
                    "source": "v3",
                })
                stats["kept"] += 1
        print(f"{level}: {dict(stats)}")

    print(f"same question text as a test question but different options (kept, counts only): {short_test_match}")
    train_v2 = read_jsonl(d / "train_all_v2.jsonl")
    write_jsonl(rows, d / "new_v3_clean.jsonl")
    write_jsonl(train_v2 + rows, d / "train_all_v3.jsonl")
    print(f"-> new_v3_clean {len(rows)} | train_all_v3 {len(train_v2) + len(rows)} (train_all_v2 {len(train_v2)} + new {len(rows)})")
    print("answer balance (new rows):", dict(sorted(Counter(str(r['answer']) for r in rows).items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
