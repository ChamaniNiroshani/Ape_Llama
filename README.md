# Ape_Llama · Sinhala MMLU Shared Task (ICTer 2026)

Sinhala බහුවරණ ප්‍රශ්න වලට ≤ 8B open-weight model එකකින් පිළිතුරු දෙන system එක.

## Repo structure

```text
Ape_Llama/
├── predict.py              # questions -> predictions.jsonl (+ scores if gold exists)
├── evaluate.py             # predictions vs gold -> Easy/Medium/Hard/Macro
├── train.py                # LoRA / QLoRA fine-tuning
├── run.sh                  # ONE command for the final run: config + test file -> predictions.zip
├── configs/                # one YAML = one experiment (change configs, not code)
├── sinmmlu/                # shared library code
│   ├── data.py             #   reads dev/test files (fix field names here if the format differs)
│   ├── prompts.py          #   prompt templates (used by BOTH predict and train)
│   ├── scoring.py          #   logit scoring: picks the most likely "1".."4"
│   ├── modeling.py         #   model loading, determinism, parameter count
│   ├── metrics.py          #   official metric (macro average)
│   └── runinfo.py          #   logs every scored run to results/results.csv
├── tools/
│   ├── count_params.py     # 8B check without downloading weights
│   ├── tokenizer_test.py   # how well a tokenizer handles Sinhala
│   ├── split_dev.py        # dev -> dev_train + dev_heldout
│   └── make_submission.py  # validate + zip for Codabench
├── data/                   # NOT committed (except sample/). See data/README.md
├── results/results.csv     # team experiment log (committed)
├── tests/                  # python -m pytest -q
├── notebooks/kaggle_quickstart.md
└── MANIFEST.md             # fill in for the final submission
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                                        # code checks, no GPU
python tools/count_params.py Qwen/Qwen2.5-7B-Instruct      # 8B check, no GPU
python tools/tokenizer_test.py Qwen/Qwen2.5-7B-Instruct google/gemma-3-4b-it   # no GPU

# GPU (Kaggle): does the whole pipeline run?
python predict.py --config configs/smoke_test.yaml --input data/sample/sample_dev.jsonl --evaluate
```

## Workflow

| When | Command |
|---|---|
| Oct 5: dev set arrives | `python tools/split_dev.py --dev data/dev.jsonl` (check `answer` is 1-based; set `data.answer_base` in configs) |
| Baseline (each model) | `python predict.py --config configs/qwen25_7b_si.yaml --input data/dev_heldout.jsonl --evaluate --who <name>` |
| Prompt experiment | copy a config, change ONE thing, run the same command |
| Fine-tuning | `python train.py --config configs/train_qlora_qwen25_7b.yaml --who <name>` |
| Test phase (Oct 12+) | `bash run.sh configs/<best>.yaml data/test.jsonl` → upload `outputs/<best>/predictions.zip` |

Every `--evaluate` run adds a row to `results/results.csv` (who, config, scores, git commit).
Commit that file so the whole team sees which system is best. It also becomes the
ablation table in the report.

## Why it is built this way

- **Logit scoring, not text generation.** The model's next-token probabilities for
  "1".."4" are compared. Always a valid answer, one forward pass per question, and
  the same output on every run, which the verification phase requires.
- **Configs, not code edits.** A leaderboard submission is reproducible from
  `git commit + config file`. Tag each submission: `git tag sub-1012-a`.
- **One prompt builder.** `train.py` and `predict.py` share `sinmmlu/prompts.py`,
  so the fine-tuned model sees exactly the prompt it was trained on.
- **Held-out split.** Scores are measured only on data the system never saw.
- **`permutations`** (config) scores each question with the options in several
  rotated orders and averages, which reduces a model's bias towards one option
  number. Try 1 vs 4 on dev; it costs N× the time.

## Rules this code helps enforce

- `count_params.py` + the `[model] ... OK / OVER` line → 8B limit (base + LoRA; quantisation doesn't reduce the count)
- `predict.py` refuses few-shot examples from the file being predicted
- `.gitignore` keeps dev/test data out of git; keep the repo **private**
- No retrieval, no internet at inference: the system only uses model weights + the question
