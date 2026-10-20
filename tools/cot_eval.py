"""Chain-of-thought (CoT) check on a stratified subset of a dev file. Also scores the SAME subset with
the normal direct logit scoring, so the two numbers are comparable (same model, same questions).

Run on a GPU (Colab A100/L4):
  python tools/cot_eval.py --config configs/zs_gemma4_e4b_si_text.yaml --input data/eval_v2.jsonl --per-level 50

How it works
  1. The model writes a short reasoning and ends with "Final answer: N".
  2. N is parsed. If the reasoning was cut off / no answer was written, the answer is FORCED by scoring the
     digits 1-4 right after "...Final answer:" (so every question always gets a valid answer).
  3. Prints Easy / Medium / Hard / Macro for CoT and for direct scoring, the share of forced answers,
     generated tokens per question and seconds per question (use this to estimate the test-set runtime).

Never run this on test questions with printing turned on; it prints no question text, and it only writes
the model's reasoning + chosen answer (outputs/cot/<name>.jsonl).
"""

from __future__ import annotations

import argparse
import sys
import json
import random
import re
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, so `sinmmlu` imports work

INSTRUCTION = (
    "Answer the following multiple-choice question written in Sinhala. "
    "First reason step by step, briefly and carefully (you may think in English). "
    "Then finish with a last line in exactly this form: 'Final answer: N', "
    "where N is the number (1-4) of the correct option."
)

INSTRUCTION_SHORT = (
    "Answer the following multiple-choice question written in Sinhala. "
    "Think in English, but be VERY brief: at most 4 short sentences of reasoning, no restating the question, "
    "no analysing every option at length. "
    "Then finish with a last line in exactly this form: 'Final answer: N', "
    "where N is the number (1-4) of the correct option."
)

_FINAL = re.compile(r"final\s*answer\s*[:：]?\s*[\*\(\[]*\s*([1-4])", re.IGNORECASE)
_SI = re.compile(r"පිළිතුර\s*[:：]?\s*[\*\(\[]*\s*([1-4])")


def extract_answer(text: str):
    """1-based answer parsed from the generated text, or None."""
    m = _FINAL.findall(text)
    if m:
        return int(m[-1])
    m = _SI.findall(text)
    if m:
        return int(m[-1])
    return None


def cut_before_final(text: str) -> str:
    """Reasoning without a (possibly half-written or wrong-format) final-answer line."""
    m = re.search(r"final\s*answer", text, re.IGNORECASE)
    return text[: m.start()].rstrip() if m else text.rstrip()


def pick_subset(records: list[dict], per_level: int, seed: int) -> list[dict]:
    """Same questions every run: up to `per_level` per level, chosen with a fixed seed."""
    rng = random.Random(seed)
    out = []
    for level in ("easy", "medium", "hard"):
        group = [r for r in records if r["level"] == level]
        rng.shuffle(group)
        out += group[:per_level] if per_level > 0 else group
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="a predict config (e.g. configs/zs_gemma4_e4b_si_text.yaml)")
    ap.add_argument("--input", required=True, help="dev file WITH gold answers (e.g. data/eval_v2.jsonl)")
    ap.add_argument("--per-level", type=int, default=50, help="questions per level (0 = all)")
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--style", choices=["default", "short"], default="default",
                    help="'short' = very brief reasoning (fewer tokens, fewer cut-off answers)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0, help="subset selection seed")
    ap.add_argument("--template-kwargs", default="{}", help='JSON for apply_chat_template, e.g. \'{"enable_thinking": false}\'')
    ap.add_argument("--skip-direct", action="store_true", help="do not score the subset with direct logit scoring")
    args = ap.parse_args(argv)

    import torch

    from sinmmlu.config import load_config
    from sinmmlu.data import has_gold, load_questions
    from sinmmlu.metrics import accuracy_by_level, format_report
    from sinmmlu.modeling import load_model, load_tokenizer, set_determinism
    from sinmmlu.prompts import TEMPLATES, format_question, render_prompt
    from sinmmlu.scoring import MAX_SCORED, Scorer, label_token_id

    cfg = load_config(args.config)
    set_determinism(cfg["seed"])
    records = load_questions(args.input, cfg["data"]["answer_base"])
    if not has_gold(records):
        raise SystemExit("input has no gold answers")
    subset = pick_subset(records, args.per_level, args.seed)
    print(f"[data] {len(subset)} questions (per level: " + ", ".join(
        f"{lv}={sum(r['level'] == lv for r in subset)}" for lv in ("easy", "medium", "hard")) + ")")

    tok = load_tokenizer(cfg["model"])
    model = load_model(cfg["model"])
    device = next(model.parameters()).device
    kwargs = json.loads(args.template_kwargs) or cfg["prompt"]["chat_template_kwargs"]
    max_len = cfg["inference"]["max_length"]

    def build_prompt(r: dict) -> str:
        opts = r["options"][:MAX_SCORED]
        body = format_question({"question": r["question"], "options": opts}, TEMPLATES["en_basic"])
        text, _ = render_prompt(tok, [{"role": "user", "content": f"{INSTRUCTION_SHORT if args.style == 'short' else INSTRUCTION}\n\n{body}"}],
                                cfg["prompt"]["use_chat_template"], kwargs)
        return text

    prompts = [build_prompt(r) for r in subset]
    order = sorted(range(len(subset)), key=lambda i: len(prompts[i]))  # similar lengths together = less padding
    gens: list[str] = [""] * len(subset)
    n_tokens = [0] * len(subset)

    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                      max_length=max_len, add_special_tokens=False).to(device)
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
            new = out[:, enc["input_ids"].shape[1]:]
            for row, i in zip(new, idx):
                gens[i] = tok.decode(row, skip_special_tokens=True)
                n_tokens[i] = int((row != tok.pad_token_id).sum())
            done = start + len(idx)
            print(f"[gen] {done}/{len(order)}  {time.time() - t0:.0f}s", flush=True)
    gen_seconds = time.time() - t0

    # parse; force an answer when the model did not finish with a valid final line
    preds, forced = [], 0
    with torch.inference_mode():
        for r, text, g in zip(subset, prompts, gens):
            a = extract_answer(g)
            if a is None or a > len(r["options"][:MAX_SCORED]):
                forced += 1
                forced_text = text + cut_before_final(g) + "\nFinal answer: "
                ids = [label_token_id(tok, forced_text, str(k)) for k in range(1, len(r["options"][:MAX_SCORED]) + 1)]
                enc = tok(forced_text, return_tensors="pt", truncation=True, max_length=max_len + args.max_new_tokens,
                          add_special_tokens=False).to(device)
                logits = model(**enc).logits[0, -1].float()
                a = int(torch.argmax(logits[ids])) + 1
            preds.append(a - 1)

    golds = [r["gold"] for r in subset]
    levels = [r["level"] for r in subset]
    cot = accuracy_by_level(levels, preds, golds)
    print("\n=== CoT ===\n" + format_report(cot))
    print(f"forced answers: {forced}/{len(subset)} | mean generated tokens: {sum(n_tokens) / len(n_tokens):.0f} | "
          f"generation: {gen_seconds:.0f}s total, {gen_seconds / len(subset):.2f}s per question")

    if not args.skip_direct:
        direct_preds = Scorer(model, tok, cfg, []).predict(subset, progress=False)
        direct = accuracy_by_level(levels, direct_preds, golds)
        print("\n=== direct logit scoring, SAME questions ===\n" + format_report(direct))
        print(f"\nCoT macro {cot['macro'] * 100:.2f} vs direct macro {direct['macro'] * 100:.2f} "
              f"(difference {100 * (cot['macro'] - direct['macro']):+.2f} pts; n={len(subset)} is small, "
              "treat anything under ~3 pts as noise)")

    outp = Path("outputs/cot") / f"{cfg['name']}.cot.jsonl"
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open("w", encoding="utf-8") as f:
        for r, g, p in zip(subset, gens, preds):
            f.write(json.dumps({"id": r["id"], "level": r["level"], "gold": r["gold"], "pred": p, "generation": g},
                               ensure_ascii=False) + "\n")
    print(f"[out] reasoning + answers -> {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
