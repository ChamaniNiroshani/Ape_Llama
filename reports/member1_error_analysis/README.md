# Member 1 — Prompt Testing Error Analysis

Date: 2026-10-10

Model: google/gemma-3-4b-it
Adapter: ape-llama-sinmmlu/ft_gemma3_4b_mix_all
Evaluation: dev_heldout.jsonl (555 Easy MCQs)

## Prompt Results

| Config | Easy Accuracy | Difference |
|---|---:|---:|
| Base | 40.18% | — |
| Perm4 | 41.44% | +1.26 pp |
| Fewshot3 | 39.64% | -0.54 pp |
| Teacher | 38.02% | -2.16 pp |

## Error Analysis

- Christianity: 19.4% Base, 22.6% Perm4.
- Dancing: 25.9% Base, 37.0% Perm4.
- Science: 53.8% Base, 61.5% Perm4.
- Sinhala Language and Literature: 33.3% Base, 24.1% Perm4.

Answer position 4 was predicted 160 times by Base
and 139 times by Perm4 (116 correct answers
at that position).

Perm4 showed a more balanced answer distribution.

## Decision

Retain Base. Perm4 improves Easy accuracy by
1.26 percentage points, below the team's
greater-than-2-percentage-point threshold.

## Limitations

These results cover only the Easy held-out dataset.
No Medium or Hard evaluation was performed
for these four prompt configurations.
