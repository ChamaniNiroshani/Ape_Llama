"""Two-stage QLoRA: (1) learn the KNOWLEDGE from explanations, (2) learn to ANSWER the MCQ.

    python train_two_stage.py --config configs/smoke_two_stage.yaml --max-steps 5   # check it runs
    python train_two_stage.py --config configs/smoke_two_stage.yaml                 # real run

Stage 1: plain-text LM on "Question + correct answer + explanation".
         Loss only on the answer + explanation tokens (not on the question).
Stage 2: the normal MCQ answer-token training from train.py (same prompt as inference).
The SAME LoRA adapter is trained in both stages, so the saved adapter loads exactly like
the one from train.py (model.adapter_path: outputs/<name>/adapter).

train.stage1_epochs: 0 skips stage 1 = plain train.py behaviour. So the A/B test
(with vs without the explanation stage) uses the same script and the same data.

Extra keys under `train:` (all optional)
    stage1_file    jsonl with `explanation` (default: train.train_file)
    stage1_epochs  default 2
    stage1_lr      default train.learning_rate
Stage 2 uses train.epochs and train.learning_rate.

Data rows: {question, choices[4], answer (1-4), explanation, subject, level, source}
Never train on test questions (rule 04). Run tools/test_overlap_strict.py first.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import torch

from sinmmlu.config import load_config
from sinmmlu.data import has_gold, load_questions, read_jsonl
from sinmmlu.metrics import accuracy_by_level, format_report
from sinmmlu.modeling import describe_budget, load_model, load_tokenizer, pick_dtype, prepare_for_kbit_training, set_determinism
from sinmmlu.runinfo import append_result, write_run_info
from sinmmlu.scoring import Scorer
from train import Collator, build_examples


def build_explanation_examples(rows: list[dict], tok, max_len: int) -> list[dict]:
    """Stage-1 examples: prefix = question, target = correct answer text + explanation."""
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
    examples, no_expl, too_long = [], 0, 0
    for r in rows:
        expl = str(r.get("explanation") or "").strip()
        choices = r.get("choices") or r.get("options")
        if not expl or not choices:
            no_expl += 1
            continue
        a = int(r["answer"])
        if not 1 <= a <= len(choices):
            raise ValueError(f"answer {a} out of range for question: {str(r['question'])[:40]}")
        prefix = f"Question: {str(r['question']).strip()}\nAnswer: "
        target = f"{str(choices[a - 1]).strip()}\nExplanation: {expl}"
        p_ids = bos + tok(prefix, add_special_tokens=False)["input_ids"]
        t_ids = tok(target, add_special_tokens=False)["input_ids"] + eos
        if len(p_ids) + len(t_ids) > max_len:
            too_long += 1
            continue
        examples.append({"input_ids": p_ids + t_ids, "labels": [-100] * len(p_ids) + t_ids})
    print(f"[stage1] {len(examples)} explanation examples (no explanation: {no_expl}, too long: {too_long})")
    return examples


def run_stage(model, examples, tok, cfg, *, name, epochs, lr, out_dir, max_steps):
    from transformers import Trainer, TrainingArguments

    tc = cfg["train"]
    steps_per_epoch = math.ceil(len(examples) / (tc["batch_size"] * tc["grad_accum"]))
    total_steps = max_steps if max_steps > 0 else steps_per_epoch * epochs
    dtype = pick_dtype(cfg["model"]["dtype"])
    on_gpu = torch.cuda.is_available()
    targs = TrainingArguments(
        output_dir=str(out_dir / f"checkpoints_{name}"),
        num_train_epochs=epochs,
        max_steps=max_steps,
        learning_rate=lr,
        per_device_train_batch_size=tc["batch_size"],
        gradient_accumulation_steps=tc["grad_accum"],
        lr_scheduler_type="cosine",
        warmup_steps=math.ceil(0.03 * total_steps),
        logging_steps=tc["logging_steps"],
        save_strategy="no",
        report_to=[],
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        bf16=on_gpu and dtype == torch.bfloat16,
        fp16=on_gpu and dtype == torch.float16,
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    print(f"[{name}] {len(examples)} examples, {epochs} epochs, lr {lr}, ~{total_steps} steps")
    Trainer(model=model, args=targs, train_dataset=examples, data_collator=Collator(tok.pad_token_id)).train()


def main(argv=None) -> int:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--who", default="")
    ap.add_argument("--max-steps", type=int, default=-1, help="stop each stage early (debugging)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    tc = cfg["train"]
    set_determinism(cfg["seed"])
    if not tc["train_file"]:
        sys.exit("train.train_file is required")
    stage1_file = tc.get("stage1_file") or tc["train_file"]
    stage1_epochs = int(tc.get("stage1_epochs", 2))
    stage1_lr = float(tc.get("stage1_lr", tc["learning_rate"]))

    train_records = load_questions(tc["train_file"], cfg["data"]["answer_base"])
    if not has_gold(train_records):
        sys.exit("training file has no gold answers")
    print(f"[train] {len(train_records)} MCQ training questions from {tc['train_file']}")

    tok = load_tokenizer(cfg["model"])
    model = load_model(cfg["model"], for_training=True)
    if cfg["model"]["load_in_4bit"] and cfg["model"].get("text_only"):
        model = prepare_for_kbit_training(model, use_gradient_checkpointing=tc["gradient_checkpointing"])
    elif cfg["model"]["load_in_4bit"]:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=tc["gradient_checkpointing"])
    elif tc["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lora = LoraConfig(
        r=tc["lora_r"], lora_alpha=tc["lora_alpha"], lora_dropout=tc["lora_dropout"],
        target_modules=tc["target_modules"], task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[lora] adapter parameters: {trainable:,}")
    out_dir = Path(tc["output_dir"])
    max_len = cfg["inference"]["max_length"]

    n_stage1 = 0
    if stage1_epochs > 0:
        ex1 = build_explanation_examples(read_jsonl(stage1_file), tok, max_len)
        if not ex1:
            sys.exit("stage 1 has no examples (does the file have an `explanation` field?)")
        n_stage1 = len(ex1)
        run_stage(model, ex1, tok, cfg, name="stage1", epochs=stage1_epochs, lr=stage1_lr,
                  out_dir=out_dir, max_steps=args.max_steps)
    else:
        print("[stage1] skipped (stage1_epochs: 0) -> answer-only training")

    ex2 = build_examples(train_records, tok, cfg)
    run_stage(model, ex2, tok, cfg, name="stage2", epochs=tc["epochs"], lr=tc["learning_rate"],
              out_dir=out_dir, max_steps=args.max_steps)

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    shutil.copy(args.config, out_dir / "train_config.yaml")
    total = sum(p.numel() for p in model.parameters())
    print(f"[save] adapter -> {adapter_dir}")
    print(f"[budget] base + adapter as loaded: {describe_budget(total)}")

    extra = {"train_file": tc["train_file"], "stage1_file": stage1_file, "stage1_epochs": stage1_epochs,
             "n_stage1": n_stage1, "n_train": len(ex2), "adapter_params": trainable}
    if tc["eval_file"]:
        model.eval()
        eval_records = load_questions(tc["eval_file"], cfg["data"]["answer_base"])
        preds = Scorer(model, tok, cfg).predict(eval_records)
        result = accuracy_by_level([r["level"] for r in eval_records], preds, [r["gold"] for r in eval_records])
        print(f"[eval] {tc['eval_file']}\n" + format_report(result))
        cfg_logged = json.loads(json.dumps(cfg))
        cfg_logged["model"]["adapter_path"] = str(adapter_dir)
        append_result(cfg_logged, tc["eval_file"], result, args.who, "after two-stage training")
        extra["eval_result"] = result
    write_run_info(out_dir / "train.run.json", cfg, extra)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
