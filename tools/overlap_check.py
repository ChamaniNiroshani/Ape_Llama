"""Find questions that appear in two files (leak / contamination check).

Use it for two jobs:
  1. Is our dev set inside the public SinhalaMMLU release?
       python tools/overlap_check.py --a data/dev.jsonl --b data/public_sinhalammlu.jsonl
  2. Did any dev_heldout question sneak into our training data?
       python tools/overlap_check.py --a data/dev_heldout.jsonl --b data/train.jsonl --write-clean data/train_clean.jsonl

Matching: question text is normalised (Unicode NFC, zero-width chars removed,
punctuation and spaces squashed), then compared exactly. --fuzzy also flags
near-duplicates (same question with small edits) using character 5-gram overlap.

--b can be .jsonl (same formats load_questions accepts) or .csv (--b-text-col
names the question column).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sinmmlu.data import load_questions  # noqa: E402

_ZW = re.compile("[​-‏⁠﻿]")
_PUNCT = re.compile(r"[\s\W_]+", re.UNICODE)


def norm(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "")
    t = _ZW.sub("", t)
    return _PUNCT.sub(" ", t).strip().lower()


def grams(t: str, n: int = 5) -> set[str]:
    t = t.replace(" ", "")
    return {t[i : i + n] for i in range(max(1, len(t) - n + 1))}


def read_any(path: str, text_col: str | None) -> list[dict]:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        if not text_col:
            sys.exit("--b-text-col is required for a .csv file")
        with p.open(encoding="utf-8-sig", newline="") as f:
            return [{"id": str(i), "question": row[text_col], "raw": row} for i, row in enumerate(csv.DictReader(f))]
    return load_questions(p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="file whose questions we protect (dev / dev_heldout / test)")
    ap.add_argument("--b", required=True, help="file to search in (public dataset / train data)")
    ap.add_argument("--b-text-col", help="question column name when --b is a .csv")
    ap.add_argument("--fuzzy", type=float, default=0.0, help="also flag near-duplicates with 5-gram Jaccard >= this (e.g. 0.8)")
    ap.add_argument("--write-clean", help="write --b without the overlapping questions to this .jsonl")
    ap.add_argument("--show", type=int, default=5, help="print this many example matches")
    args = ap.parse_args(argv)

    a = load_questions(args.a)
    b = read_any(args.b, args.b_text_col)
    a_norm = {norm(r["question"]): r["id"] for r in a}
    a_grams = [(r["id"], grams(norm(r["question"]))) for r in a] if args.fuzzy else []

    hits = []  # (b_index, a_id, kind)
    for i, r in enumerate(b):
        q = norm(r["question"])
        if q in a_norm:
            hits.append((i, a_norm[q], "exact"))
        elif args.fuzzy:
            g = grams(q)
            for aid, ag in a_grams:
                inter = len(g & ag)
                if inter and inter / len(g | ag) >= args.fuzzy:
                    hits.append((i, aid, "fuzzy"))
                    break

    matched_a = {aid for _, aid, _ in hits}
    print(f"[a] {args.a}: {len(a)} questions")
    print(f"[b] {args.b}: {len(b)} questions")
    print(f"[overlap] {len(matched_a)} of {len(a)} questions in A also appear in B "
          f"({100 * len(matched_a) / max(1, len(a)):.1f}%)")
    print(f"          exact: {sum(k == 'exact' for *_, k in hits)}, fuzzy: {sum(k == 'fuzzy' for *_, k in hits)}")
    for i, aid, kind in hits[: args.show]:
        print(f"  - [{kind}] A id={aid} | B #{i}: {b[i]['question'][:80]}")

    if args.write_clean:
        drop = {i for i, *_ in hits}
        out = Path(args.write_clean)
        with out.open("w", encoding="utf-8") as f:
            for i, r in enumerate(b):
                if i in drop:
                    continue
                rec = {k: v for k, v in r.items() if k not in {"raw", "level_raw"}}
                if rec.get("gold") is not None:
                    rec["answer"] = rec.pop("gold") + 1  # back to 1-based, like the dev set
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[clean] wrote {len(b) - len(drop)} questions (removed {len(drop)}) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
