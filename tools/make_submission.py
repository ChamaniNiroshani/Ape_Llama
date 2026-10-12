"""Check a predictions file and zip it for Codabench.

Codabench wants predictions.zip containing predictions.jsonl at the top level
(no folder inside the zip), one line per question (official format):
    {"q_no":1,"subject":"Arts","category":"humanities","level":"easy","answer":"2"}

    python tools/make_submission.py --pred outputs/final/test.predictions.jsonl --test data/test.jsonl
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sinmmlu.data import load_questions, match_key, read_jsonl  # noqa: E402


def validate(pred_rows: list[dict], expected: list[dict] | None = None) -> list[str]:
    problems = []
    seen = set()
    for i, p in enumerate(pred_rows):
        required = ("q_no", "subject", "category", "level", "answer") if "q_no" in p else ("id", "level", "answer")
        for key in required:
            if key not in p:
                problems.append(f"line {i + 1}: missing '{key}'")
        # Codabench format: q_no is a number, every other value a string
        bad = [k for k in required if k in p and k != "q_no" and not isinstance(p[k], str)]
        if "q_no" in p and not isinstance(p["q_no"], int):
            bad.append("q_no (must be a number)")
        if bad:
            problems.append(f"line {i + 1}: wrong value types (Codabench format): {bad}")
        if not isinstance(p.get("answer"), str) or not p.get("answer", "").isdigit():
            problems.append(f"line {i + 1}: answer must be a digit string like \"2\", got {p.get('answer')!r}")
        elif "q_no" in p and p["answer"] not in ("1", "2", "3", "4"):
            # Codabench: "four options (1-4) and exactly one correct answer"
            problems.append(f"line {i + 1}: answer must be 1-4 (Codabench rule), got {p['answer']!r}")
        if "q_no" not in p and "id" not in p:
            continue
        k = match_key(p)
        if k in seen:
            problems.append(f"line {i + 1}: duplicate question {k[1:]}")
        seen.add(k)
    if expected is not None:
        want = {match_key(r) for r in expected}
        missing = want - seen
        unknown = seen - want
        if missing:
            problems.append(f"{len(missing)} questions have no prediction, e.g. {sorted(missing)[:3]}")
        if unknown:
            problems.append(f"{len(unknown)} predictions have ids not in the question file, e.g. {sorted(unknown)[:3]}")
    return problems


def make_zip(pred_path: Path, zip_path: Path, expected: list[dict] | None = None) -> Path:
    rows = read_jsonl(pred_path)
    problems = validate(rows, expected)
    if problems:
        print("Submission NOT created:\n  " + "\n  ".join(problems[:20]), file=sys.stderr)
        raise SystemExit(1)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(pred_path, arcname="predictions.jsonl")
    print(f"[zip] {len(rows)} predictions OK -> {zip_path}")
    return zip_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--test", help="question file, to check every id is answered")
    ap.add_argument("--out", help="default: predictions.zip next to --pred")
    args = ap.parse_args(argv)
    pred = Path(args.pred)
    expected = load_questions(args.test) if args.test else None
    make_zip(pred, Path(args.out) if args.out else pred.parent / "predictions.zip", expected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
