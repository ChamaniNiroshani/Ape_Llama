# Model manifest (fill in before the Oct 28 final submission)

## Final run

| Field | Value |
|---|---|
| Team | |
| Selected Codabench submission | |
| Git commit / tag | |
| Command | `bash run.sh configs/<final>.yaml data/test.jsonl` |
| Hardware used | e.g. Kaggle 2× T4, CUDA x.y |
| Runtime | |

## Models loaded at inference (8B limit)

Counted with `python tools/count_params.py <base> --adapter <adapter dir>`.

| Component | Source (HF id + revision) | Release date | Parameters |
|---|---|---|---|
| Base model | | (must be before 2026-10-01) | |
| LoRA adapter | | | |
| **Total** | | | **≤ 8,000,000,000** |

## Training data

| Source | Size | Public? | Notes |
|---|---|---|---|
| | | | |

Closed APIs used to generate training data: **No / Yes** (which model, what for)

## Inference

- Prompt template:
- Few-shot: k = , from `data/dev_train.jsonl`
- Decoding: logit scoring over option labels (deterministic), permutations =
- No internet, no retrieval, no human in the loop.

## Citation

Pramodya et al., *SinhalaMMLU: A Comprehensive Benchmark for Evaluating Multitask
Language Understanding in Sinhala*, EMNLP 2025, pp. 32943–32961.
https://aclanthology.org/2025.emnlp-main.1673/
