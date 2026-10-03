"""Compare how well tokenizers handle Sinhala. Needs no GPU.

Fewer tokens per word usually means the model saw more Sinhala text in
training, and it also makes prompts shorter and faster. It is only a hint:
the dev-set baseline decides which model we use.

    python tools/tokenizer_test.py Qwen/Qwen2.5-7B-Instruct Qwen/Qwen3-4B google/gemma-3-4b-it
    python tools/tokenizer_test.py Qwen/Qwen3-4B --file data/sample/sample_dev.jsonl
"""

from __future__ import annotations

import argparse
import json

DEFAULT_SENTENCES = [
    "ශ්‍රී ලංකාවේ ඉතිහාසය ඉතා පැරණි වේ.",
    "ප්‍රභාසංශ්ලේෂණයේදී ශාක සූර්ය ශක්තිය භාවිතා කරයි.",
    "පහත ප්‍රශ්නයට නිවැරදි පිළිතුර තෝරන්න.",
    "විද්‍යාව, ගණිතය සහ ඉතිහාසය පාසල් විෂයයන් වේ.",
]


def sentences_from_file(path: str, limit: int = 200) -> list[str]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out.append(row.get("question", ""))
                out += [str(o) for o in row.get("options", [])]
            if len(out) >= limit:
                break
    return [s for s in out if s.strip()]


def main(argv=None) -> int:
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--file", help="jsonl of questions to measure instead of the built-in sentences")
    ap.add_argument("--show", action="store_true", help="print how the first sentence is split")
    args = ap.parse_args(argv)

    sents = sentences_from_file(args.file) if args.file else DEFAULT_SENTENCES
    words = sum(len(s.split()) for s in sents)
    print(f"{len(sents)} texts, {words} words\n")
    print(f"{'model':<45} {'tokens':>8} {'tokens/word':>12}")
    for m in args.models:
        try:
            tok = AutoTokenizer.from_pretrained(m)
        except Exception as e:
            print(f"{m:<45} ERROR {type(e).__name__}: {e}")
            continue
        n = sum(len(tok.tokenize(s)) for s in sents)
        print(f"{m:<45} {n:>8} {n / words:>12.2f}")
        if args.show:
            ids = tok(sents[0], add_special_tokens=False)["input_ids"]
            print("    " + " | ".join(tok.decode([i]) for i in ids))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
