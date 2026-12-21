# Experiment summary

All scores are accuracy (%). The shared task ranks by macro = (Easy + Medium + Hard) / 3.
The raw log of every scored run is in [`results.csv`](results.csv). The `git_commit` column refers to the
original development history, which is not included in this repository.

## Test-set submissions (Codabench)

| # | System | Easy | Medium | Hard | Macro | Note |
|---|---|---|---|---|---|---|
| 1 | Gemma 3 4B-it + LoRA (r16, 9k training rows) | 39.62 | 34.66 | 37.15 | 37.14 | 2,146 test questions |
| 2 | Gemma 3 4B-it + LoRA, plus O/L and A/L past papers | | | | 37.15 | Extra past-paper data did not help on the test set |
| 3 | Gemma 4 E4B-it, zero-shot | 50.62 | 46.80 | 52.58 | 50.00 | Updated test release, 2,238 questions |
| 4 | Gemma 4 E4B-it + LoRA, 4 option orders (final) | 52.02 | 49.23 | 57.73 | **53.00** | 2,238 test questions |

## How well local evaluation predicts the test score

Local Easy and Medium scores tracked the test scores closely (for example Easy 40.18 local vs. 39.62 test).
Local Hard scores were far too optimistic (66 to 91 local vs. 37 to 58 test) because the Hard questions in the local
held-out sets were much easier than the real ones, so they were not used for decisions.

## Experiments before the test phase

**Base model choice** (zero-shot, 955 local questions)

| Model | Easy | Medium | Hard | Macro |
|---|---|---|---|---|
| Gemma 3 4B-it | 37.12 | 64.00 | 81.50 | 60.87 |
| Qwen3 4B | 30.09 | 56.50 | 65.50 | 50.70 |
| Qwen2.5 7B-Instruct | 23.60 | 39.50 | 63.00 | 42.03 |

**Training data mix** (Gemma 3 4B, QLoRA, 1 epoch)

| Training data | Easy | Medium | Hard | Macro |
|---|---|---|---|---|
| dev split only (1,296) | 40.00 | 66.00 | 81.50 | 62.50 |
| dev + public easy | 38.38 | 79.00 | 88.50 | 68.63 |
| dev + all public (8,999) | 38.20 | 81.00 | 91.00 | 70.07 |

**Training and inference settings** (Easy, 555 held-out questions)

| Setting | Result |
|---|---|
| Learning rate 1e-4 vs. 2e-4 | no difference beyond noise (about 1.5 points between identical runs) |
| LoRA rank 32 vs. 16 | no gain (macro 69.57 vs. 70.07) |
| 4 option orders vs. 1 | 41.44 vs. 40.18 |
| 3-shot prompt | 39.64 |
| Alternative "teacher" prompt | 38.02 |

**Key finding.** Switching the base model from Gemma 3 4B to Gemma 4 E4B gave about +13 macro points, far more than any
fine-tuning or prompt change on the weaker model. Fine-tuning Gemma 4 on real exam questions and textbook explanations added about +3.
