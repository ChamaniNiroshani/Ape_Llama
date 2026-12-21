# Ape_Llama: Sinhala MMLU Shared Task

A system for answering Sinhala multiple-choice exam questions with an open-weight language model of at most 8B parameters. Built for the **SinhalaMMLU Shared Task (ICTer 2026)**.

The final system is **Gemma 4 E4B-it** with a single **LoRA adapter**, scored by comparing next-token logits over the answer labels `1` to `4`. It reached a macro accuracy of **53.0** on the official test set (2,238 questions).

## Results

Scores are from the shared task's Codabench leaderboard. The macro score is the mean of the Easy, Medium and Hard accuracies.

| Stage | System | Easy | Medium | Hard | Macro |
|---|---|---|---|---|---|
| 1 | Gemma 3 4B-it + LoRA (QLoRA fine-tuned) | 39.6 | 34.7 | 37.2 | 37.1 |
| 2 | Gemma 4 E4B-it, zero-shot | 50.6 | 46.8 | 52.6 | 50.0 |
| 3 | Gemma 4 E4B-it + LoRA, 4 option orders (final) | 52.0 | 49.2 | 57.7 | **53.0** |

Model screening showed that a stronger base model mattered more than fine-tuning on weaker models. Stages 1 and 2 were scored on slightly different test releases (2,146 and 2,238 questions), so compare them with care. The full experiment history is in [`results/`](results/).

## Approach

- **Logit scoring instead of text generation.** The model's next-token probabilities for the labels `1` to `4` are compared. Every question gets a valid answer from one forward pass, and the output is deterministic.
- **Parameter-efficient fine-tuning.** LoRA / QLoRA adapters (rank 8 to 16) on the attention and MLP projections. The adapter adds about 17M parameters. The base model plus adapter stays under the 8B limit (about 7.5B counted).
- **Option permutation.** With `inference.permutations: 4`, each question is scored with the options in four rotated orders and the scores are summed. This reduces the model's bias towards particular option positions.
- **One prompt builder.** Training and inference share [`sinmmlu/prompts.py`](sinmmlu/prompts.py), so the fine-tuned model sees exactly the prompt it was trained on.
- **Config-driven experiments.** One YAML file describes one experiment, so a result can be reproduced from a git commit and a config file.

## Repository structure

```text
Ape_Llama/
├── predict.py          # questions -> predictions.jsonl (scores too if gold answers exist)
├── evaluate.py         # predictions vs. gold answers -> Easy / Medium / Hard / Macro
├── train.py            # LoRA / QLoRA fine-tuning
├── train_two_stage.py  # experimental: explanation + answer training
├── run.sh              # one command: config + questions -> predictions.zip
├── configs/            # one YAML per experiment or submission
├── sinmmlu/            # core library
│   ├── data.py         #   dataset readers (file or folder input)
│   ├── prompts.py      #   prompt templates shared by training and inference
│   ├── scoring.py      #   logit scoring and option permutations
│   ├── modeling.py     #   model loading, determinism, parameter counting
│   ├── metrics.py      #   official macro metric
│   └── runinfo.py      #   logs every scored run to results/results.csv
├── tools/              # data building, overlap checks, error analysis, submission packaging
├── notebooks/          # reference Kaggle / Colab notebooks (see notebooks/README.md)
├── tests/              # unit tests (no GPU or model needed)
├── results/            # experiment log and submission history
├── reports/            # error analysis
└── MANIFEST.md         # model, data and compliance details for the final system
```

## Getting started

Requires Python 3.11. A GPU with 16 GB of memory is needed for 4B to 8B models. The unit tests and tools run on a CPU.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch
pip install -r requirements.txt  # bitsandbytes is only needed for 4-bit on a GPU
python -m pytest -q              # unit tests, no GPU required
```

Gemma models are gated on Hugging Face. Accept the licence on the model page, then authenticate:

```bash
hf auth login
```

Smoke test with a small model on the bundled samples:

```bash
python predict.py --config configs/smoke_test.yaml \
  --input data/sample/sample_dev.jsonl --evaluate --limit 3
```

## Usage

**Predict and package a submission** (this is the same command as `bash run.sh <config> <questions>`):

```bash
python predict.py --config configs/sub_run2_bf16_perm4.yaml \
  --input <questions file or folder> --zip
```

The output is `outputs/<config>/predictions.zip`, containing `predictions.jsonl` with the fields `q_no`, `subject`, `category`, `level` and `answer`.

**Evaluate** on a labelled file (adds a row to `results/results.csv`):

```bash
python predict.py --config configs/<config>.yaml --input <labelled file> --evaluate
```

**Fine-tune** an adapter:

```bash
python train.py --config configs/ft_gemma4_e4b_real.yaml
```

Training on 4B-class models was run on Kaggle and Colab GPUs. See the notebooks in [`notebooks/`](notebooks/).

The trained adapter weights are not distributed with this repository. See [`MANIFEST.md`](MANIFEST.md).

## Tools

| Tool | Purpose |
|---|---|
| `tools/count_params.py` | Check the 8B parameter limit without downloading weights |
| `tools/tokenizer_test.py` | Compare how well tokenizers segment Sinhala |
| `tools/merge_dev.py`, `split_dev.py` | Merge the dev data and create train / held-out splits |
| `tools/build_train.py`, `add_olal.py`, `add_v3.py` | Clean, de-duplicate and combine training data |
| `tools/overlap_check.py` | Check for overlap between training and test questions (counts only) |
| `tools/error_analysis.py` | Accuracy per subject and answer-position bias |
| `tools/calibrate.py`, `compare_adapters.py`, `cot_eval.py` | Calibration, adapter comparison and chain-of-thought experiments |
| `tools/make_submission.py` | Validate predictions and build the submission zip |

## Compliance with the shared task rules

- The total of all neural components loaded at inference stays under 8B parameters. See [`MANIFEST.md`](MANIFEST.md) for the count.
- No retrieval, no internet access and no closed APIs at inference time.
- No test questions are used for training, tuning or prompt design. Overlap between training data and the test set was checked, with counts reported in the manifest.
- Predictions are deterministic and reproducible from a git commit and a config file.

## Data

The shared task's dev and test data are **not included** in this repository because redistribution is prohibited. Obtain them from the organisers. Only a few sample rows are in `data/sample/`, and `data/README.md` describes the expected file format.

## License

MIT, see [`LICENSE`](LICENSE).

## Citation

> Pramodya et al., *SinhalaMMLU: A Comprehensive Benchmark for Evaluating Multitask Language Understanding in Sinhala*, EMNLP 2025, pp. 32943-32961.
> https://aclanthology.org/2025.emnlp-main.1673/

## Team

Team **Ape_Llama**, ICTer 2026 SinhalaMMLU Shared Task.
