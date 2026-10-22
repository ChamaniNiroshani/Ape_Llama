"""Strict overlap & contamination check for candidate training/few-shot data batches.

Checks candidate datasets against test/evaluation sets for:
  1. Strict duplicate: Same normalized question text AND same normalized choices (Contamination / Leakage)
  2. Generic stem duplicate: Same question text but different choices (Warning / Informational)
  3. Fuzzy match: Character 5-gram Jaccard overlap >= threshold (Near-duplicate warning)
  4. Schema validity: Verifies required fields (question, choices/options, answer, explanation, subject, level, source)

Usage:
  # Check a candidate batch against the test dataset
  python tools/test_overlap_strict.py data/batch_group_b.jsonl

  # Check against a specific reference file or folder
  python tools/test_overlap_strict.py data/batch.jsonl --reference data/test_new

  # Automatically remove strict duplicates and write a clean file
  python tools/test_overlap_strict.py data/batch.jsonl --write-clean data/batch_clean.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sinmmlu.data import read_jsonl  # noqa: E402

_ZW = re.compile(r"[\u200B-\u200F\uFEFF\u2060]")
_PUNCT = re.compile(r"[\s\W_]+", re.UNICODE)

REQUIRED_FIELDS = ("question", "answer", "explanation", "subject", "level", "source")


def norm(text: str) -> str:
    """Normalize Sinhala / multilingual text for robust matching."""
    t = unicodedata.normalize("NFC", text or "")
    t = _ZW.sub("", t)
    return _PUNCT.sub(" ", t).strip().lower()


def norm_options(options: list[str]) -> set[str]:
    """Normalize options into a set of normalized strings for order-invariant comparison."""
    return {norm(str(opt)) for opt in options if str(opt).strip()}


def char_ngrams(text: str, n: int = 5) -> set[str]:
    t = text.replace(" ", "")
    if len(t) < n:
        return {t} if t else set()
    return {t[i : i + n] for i in range(len(t) - n + 1)}


def jaccard(set_a: set[str], set_b: set[str]) -> float:
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def extract_item(row: dict, idx: int) -> dict:
    """Extract standard fields from various row conventions."""
    q = row.get("question") or row.get("q") or row.get("prompt") or ""
    opts = row.get("choices") or row.get("options") or row.get("answers") or []
    if isinstance(opts, dict):
        opts = [opts[k] for k in sorted(opts.keys())]
    return {
        "id": str(row.get("id") or idx),
        "question": str(q),
        "options": [str(o) for o in opts],
        "raw": row,
    }


def find_default_reference() -> Path | None:
    candidates = [
        Path("data/test_new"),
        Path("data/test"),
        Path("data/eval_v2.jsonl"),
        Path("data/dev_heldout.jsonl"),
        Path("data/dev.jsonl"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def validate_schema(rows: list[dict]) -> list[str]:
    errors = []
    for i, r in enumerate(rows, 1):
        missing = [f for f in REQUIRED_FIELDS if f not in r]
        if "choices" not in r and "options" not in r:
            missing.append("choices")
        if missing:
            errors.append(f"Row #{i} (id={r.get('id', i)}): missing fields {missing}")
        # check answer range
        ans = r.get("answer")
        if ans is not None and ans not in (1, 2, 3, 4, "1", "2", "3", "4"):
            errors.append(f"Row #{i} (id={r.get('id', i)}): answer must be 1-4 (found {ans})")
    return errors


def check_overlap(
    candidate_path: Path,
    reference_path: Path,
    fuzzy_thresh: float = 0.85,
    write_clean: Path | None = None,
) -> int:
    print(f"\n=======================================================")
    print(f"🔍 STRICT OVERLAP & CONTAMINATION AUDIT")
    print(f"Candidate: {candidate_path}")
    print(f"Reference: {reference_path}")
    print(f"=======================================================\n")

    cand_raw = read_jsonl(candidate_path)
    ref_raw = read_jsonl(reference_path)

    cand_items = [extract_item(r, i) for i, r in enumerate(cand_raw)]
    ref_items = [extract_item(r, i) for i, r in enumerate(ref_raw)]

    print(f"📊 Loaded {len(cand_items)} candidate questions and {len(ref_items)} reference questions.")

    # Schema check on candidate
    schema_errs = validate_schema(cand_raw)
    if schema_errs:
        print(f"\n⚠️  SCHEMA VALIDATION WARNINGS ({len(schema_errs)} issues found):")
        for err in schema_errs[:5]:
            print(f"   • {err}")
        if len(schema_errs) > 5:
            print(f"   ... and {len(schema_errs) - 5} more.")
    else:
        print("✅ Schema check: All items have required fields (question, choices, answer, explanation, subject, level, source).")

    # Build reference lookup index: norm_q -> list of (ref_id, norm_opts_set, ref_q)
    ref_index: dict[str, list[tuple[str, set[str], str]]] = {}
    ref_grams: list[tuple[str, str, set[str], set[str]]] = []  # (id, norm_q, grams, opts)

    for item in ref_items:
        nq = norm(item["question"])
        nopts = norm_options(item["options"])
        if nq not in ref_index:
            ref_index[nq] = []
        ref_index[nq].append((item["id"], nopts, item["question"]))
        if fuzzy_thresh > 0:
            ref_grams.append((item["id"], nq, char_ngrams(nq), nopts))

    strict_hits = []      # (cand_idx, cand_item, ref_id, ref_item)
    stem_hits = []        # (cand_idx, cand_item, ref_id)
    fuzzy_hits = []       # (cand_idx, cand_item, ref_id, score)

    for i, c in enumerate(cand_items):
        cnq = norm(c["question"])
        copts = norm_options(c["options"])

        # 1. Exact match on normalized question
        if cnq in ref_index:
            is_strict = False
            for ref_id, ropts, ref_q in ref_index[cnq]:
                # Strict: choices overlap significantly (either subset or identical)
                if copts and ropts and (copts == ropts or len(copts & ropts) >= 3):
                    strict_hits.append((i, c, ref_id, ref_q))
                    is_strict = True
                    break
            if not is_strict:
                stem_hits.append((i, c, ref_index[cnq][0][0]))
        elif fuzzy_thresh > 0:
            cgrams = char_ngrams(cnq)
            for ref_id, rnq, rgrams, ropts in ref_grams:
                sim = jaccard(cgrams, rgrams)
                if sim >= fuzzy_thresh:
                    fuzzy_hits.append((i, c, ref_id, sim))
                    break

    # Results summary
    print(f"\n---------------- AUDIT RESULTS ----------------")
    print(f"🔴 Strict Duplicates (Q + Choices match): {len(strict_hits)}")
    print(f"🟡 Stem Matches (Different choices):      {len(stem_hits)}")
    print(f"⚪ Fuzzy Matches (Similarity >= {fuzzy_thresh:.2f}): {len(fuzzy_hits)}")

    if strict_hits:
        print("\n❌ CRITICAL: Strict test duplicates found! These MUST be removed:")
        for idx, c, ref_id, rq in strict_hits[:10]:
            print(f"   - Candidate #{idx} (id={c['id']}) matches Ref #{ref_id}:")
            print(f"     Q: {c['question'][:100]}...")
        if len(strict_hits) > 10:
            print(f"     ... and {len(strict_hits) - 10} more.")

    if stem_hits:
        print(f"\nℹ️  Notice: {len(stem_hits)} questions share generic stem text with different options (allowed, but review):")
        for idx, c, ref_id in stem_hits[:3]:
            print(f"   - Candidate #{idx} (id={c['id']}): {c['question'][:80]}...")

    if write_clean:
        drop_indices = {idx for idx, *_ in strict_hits}
        clean_rows = [r for i, r in enumerate(cand_raw) if i not in drop_indices]
        out_p = Path(write_clean)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            for r in clean_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n💾 Clean dataset written to {out_p} ({len(clean_rows)} questions, removed {len(drop_indices)})")

    if strict_hits:
        print("\n❌ OVERLAP AUDIT FAILED (Strict duplicates present).")
        return 1
    else:
        print("\n✅ OVERLAP AUDIT PASSED! No strict test contamination detected.")
        return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidate", help="Path to the candidate JSONL / JSON data file to audit")
    parser.add_argument(
        "--reference",
        "-r",
        help="Path to reference test/dev file or directory (defaults to test_new / eval_v2)",
    )
    parser.add_argument(
        "--fuzzy",
        type=float,
        default=0.85,
        help="Fuzzy character 5-gram Jaccard threshold (default: 0.85, 0.0 to disable)",
    )
    parser.add_argument(
        "--write-clean",
        "-w",
        help="Path to save cleaned dataset with strict duplicates removed",
    )
    args = parser.parse_args(argv)

    cand_path = Path(args.candidate)
    if not cand_path.exists():
        sys.exit(f"Error: Candidate file '{cand_path}' not found.")

    ref_path = Path(args.reference) if args.reference else find_default_reference()
    if not ref_path or not ref_path.exists():
        sys.exit(
            "Error: No reference test dataset found. Please provide --reference <path to test data>"
        )

    return check_overlap(cand_path, ref_path, args.fuzzy, Path(args.write_clean) if args.write_clean else None)


if __name__ == "__main__":
    raise SystemExit(main())
