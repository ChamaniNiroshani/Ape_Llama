"""Merge the per-subject SinhalaMMLU dev files into ONE dev.json.

The official dev set = HF naist-nlp/SinhalaMMLU, folder TEST/easy (one .json per subject).
Files are read in sorted order so everyone gets the same file (and the same split).

    python tools/merge_dev.py --src "data/sinhalammlu_raw/TEST/easy/*.json" --out data/dev.json
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help='glob, e.g. "data/sinhalammlu_raw/TEST/easy/*.json"')
    ap.add_argument("--out", default="data/dev.json")
    args = ap.parse_args(argv)

    paths = sorted(glob.glob(args.src))
    if not paths:
        raise SystemExit(f"no files match {args.src}")
    rows = []
    for p in paths:
        data = json.load(open(p, encoding="utf-8-sig"))
        if isinstance(data, dict):  # some dumps wrap the list
            data = next(v for v in data.values() if isinstance(v, list))
        print(f"{Path(p).name:<62} {len(data):>5}")
        rows += data

    keys = Counter((str(r.get("subject")), str(r.get("q_no"))) for r in rows)
    dup = sum(c - 1 for c in keys.values() if c > 1)
    levels = Counter(str(r.get("level") or (r.get("metadata") or {}).get("difficulty")) for r in rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"total {len(rows)}  files {len(paths)}  levels {dict(levels)}  duplicate (subject,q_no): {dup}")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
