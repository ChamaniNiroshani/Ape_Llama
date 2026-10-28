# Model manifest

Status: **Gate 2 (Oct 11)** – filled for the frozen system. Items marked TODO are completed before the Oct 28 code submission.

## Final run

| Field | Value |
|---|---|
| Team | Ape_Llama |
| Selected Codabench submission | #993605 (Gemma 4 zero-shot, 50.0017), the current best; TODO: confirm at the end of the test phase (Oct 12–27) |
| Git commit / tag | tag `gate2` (TODO: update if the final submission changes) |
| Command | `bash run.sh configs/final.yaml <test questions file>` |
| Hardware used | Kaggle 2× NVIDIA T4 (16 GB), notebook `notebooks/kaggle_submit_run.ipynb` |
| Runtime | ~8–9 min for 555 questions (incl. model download) |

## Current best system (Oct 16): Gemma 4 E4B-it, zero-shot

| Field | Value |
|---|---|
| Config | `configs/final_gemma4_zs.yaml` (commit `a4d70ec` for the run) |
| Command | `bash run.sh configs/final_gemma4_zs.yaml <test folder>` |
| Codabench | #993605, test set 2,238 questions: Easy 50.6231 / Medium 46.8047 / Hard 52.5773 / **Macro 50.0017** |
| Hardware / runtime | Kaggle 2× NVIDIA T4, notebook `notebooks/kaggle_submit_run.ipynb`; ~38 min for 2,238 questions (incl. model download) |

| Component | Source (HF id + revision) | Release date | Parameters |
|---|---|---|---|
| Base model | `google/gemma-4-e4b-it` @ TODO pin the commit hash (`model.revision`; the hash is printed in cell 3 of the submit notebook) | April 2, 2026 (before 2026-10-01 ✅; the organisers count the announcement date of the specific checkpoint we load, see clarifications below; TODO confirm the first commit date of `google/gemma-4-e4b-it` on the Hugging Face page and use a `model.revision` from before 2026-10-01) | **7,463,013,376 loaded** (text decoder only, incl. per-layer embeddings ~2.9 B) |
| Adapter | none | | 0 |
| **Total** | | | **≈ 7.46 B ≤ 8,000,000,000 ✅** |

- **Text-only load.** `model.text_only: true` builds `Gemma4ForCausalLM` from the text config only. The vision (0.169 B) and audio (0.309 B) encoders are never instantiated; 1,411 non-text tensors in the checkpoint are ignored. Full checkpoint = 7.996 B (`tools/count_params.py --breakdown`); text-only from the checkpoint = 7.518 B; the loaded model = 7.463 B (tied lm_head, 54 unused KV-shared weights not instantiated). Counted on a Kaggle T4 (smoke test, Oct 16).
- Per-layer embeddings are counted (conservative reading of the organisers' rule: "all neural components loaded and used during inference count; unused vision/audio encoders do not").
- Base loaded in 4-bit (NF4); the count above is the unquantised one, as the rules require.
- No fine-tuning, no adapter, no training data, no closed API. Prompt `si_basic`, 0-shot, logit scoring over "1"–"4", permutations 1, deterministic. No ensemble, no retrieval, no internet.
- Local check (eval_v2): Easy 52.07 / Medium 45.33 (Hard 82.00 is not reliable). The text-only load gave exactly the same scores as the full-model load (Hashini, Kaggle).
- Instruction-tuned ("-it") checkpoint: **confirmed allowed by the organisers** (Oct 17, 2026, see clarifications below; the organisers' workshop baseline also used this checkpoint, Dev 54.24).

## Candidate system (Oct 28): Gemma 4 E4B-it + one LoRA adapter (Run 2), bf16

| Field | Value |
|---|---|
| Config | `configs/sub_run2_bf16_perm4.yaml` (perm 4) and `configs/sub_run2_bf16_perm1.yaml` (perm 1); same model, adapter and prompt, only `inference.permutations` differs |
| Command | `python predict.py --config configs/sub_run2_bf16_perm4.yaml --input <test folder> --zip` (identical to `bash run.sh <config> <test folder>`) |
| Codabench | perm 4 submission, test set 2,238 questions: Easy 52.0249 / Medium 49.2349 / Hard 57.7320 / **Macro 52.9973** (leaderboard row "tharushi03", ID 136; TODO confirm the ID) |
| Local check (eval_v2, 855) | perm 4: Easy 54.77 / Medium 52.00 (Hard 91.33 is not reliable); Hashini's 4-bit run of the same adapter: Easy 54.05 / Medium 52.00 |
| Hardware / runtime | Google Colab Pro, 1x NVIDIA A100, notebook `notebooks/colab_sub_run2.ipynb`; test scoring 285 s for 2,238 questions (perm 4), model download extra |

| Component | Source (HF id + revision) | Release date | Parameters |
|---|---|---|---|
| Base model | `google/gemma-4-e4b-it` @ TODO pin the commit hash | April 2, 2026 | 7.480 B (text-only, loaded; per-layer embeddings counted) |
| LoRA adapter (single) | `ape-llama-sinmmlu/ft_gemma4_e4b_real_plus_exp` @ TODO commit hash (printed in cell 3 of the notebook as "ADAPTER commit") | trained about Oct 25, 2026 (Hashini) | 17,440,768 (0.0174 B; r=8, alpha=8, q/k/v/o/gate/up/down; counted from `adapter_model.safetensors`) |
| **Total** | | | **7.480 B + 0.017 B = about 7.498 B <= 8,000,000,000 OK** |

- One base + one adapter. No ensemble, no router, no retrieval, no soup, no few-shot (k=0), no internet. Text-only load as above.
- Base is loaded in **bf16** (not 4-bit); the adapter is applied unmerged with PEFT. Prompt `si_basic`, logit scoring over "1"-"4".
- `inference.permutations: 4` = the same question is scored 4 times with the four options in different orders and the scores are summed (single model, single adapter; no second model). TODO: organisers' answer whether option permutation at inference is allowed (question sent to Nirasha on Oct 28); if the answer is no or missing, the selected system uses `permutations: 1`.
- Adapter training data (Hashini, run 2): `train_real_plus_explanations_clean.jsonl`, 7,999 rows = real exam questions + textbook explanations; QLoRA, LoRA r=8, alpha=8, all attention + MLP projections, base 4-bit during training. TODO (Hashini): exact source of each part, whether any closed API generated rows (model name, count), and the overlap check against eval_v2 and the test set (counts only).
- Not used in the final system: Hashini's `ft_gemma4_e4b_gold_debiased_11k` and `ft_gemma4_e4b_ultimate_soup` adapters, and the retrieval / few-shot / ensemble code that was removed from the repository (commit 67d78d8, never merged to `main`).
- Adapter access for verification: the adapter repo is under `ape-llama-sinmmlu` on Hugging Face (public: TODO confirm); weights only, no data.

## Models loaded at inference (8B limit): earlier frozen system (Gemma-3 + adapter)

| Component | Source (HF id + revision) | Release date | Parameters |
|---|---|---|---|
| Base model | `google/gemma-3-4b-it` @ `093f9f388b31de276ce2de164bdc2081324b9767` | March 2025 (before 2026-10-01 ✅) | ~4.3 B |
| LoRA adapter | `ape-llama-sinmmlu/ft_gemma3_4b_mix_all` @ `5b7e0b17c1ddbc8b11b57b1fa6bfe36a90e43e54` (files in `adapter/`) | trained Oct 9–10, 2026 | ~9 M (r=16, q/k/v/o) – TODO exact count with `tools/count_params.py` |
| **Total** | | | **≈ 4.3 B ≤ 8,000,000,000 ✅** |

- One base + one adapter. No ensemble, no router, no retrieval.
- The base is loaded in 4-bit (NF4) for speed; the parameter count above is the original (unquantised) count, as the rules require.
- Adapter access for verification: TODO – make the adapter repo public (weights only, no data) or share it with the organisers before Oct 28.

## Training data

| Source | Size (rows) | Public? | Notes |
|---|---|---|---|
| SinhalaMMLU dev split (organisers), our 70 % train part `dev_train` | 1,296 | provided by the task | seed-42 split; the other 30 % (`dev_heldout`, 555) is used only for evaluation |
| Public Sinhala MCQ dataset collected by M2 | 7,703 (after cleaning) | public sources + generated | duplicates, broken rows and anything overlapping dev removed; options shuffled (seed 42) |
| **`train_all.jsonl`** | **8,999** | | the final adapter was trained on this file (1 epoch) |

Closed APIs used to generate training data: **Yes** – part of the public dataset (mainly medium/hard questions) was generated with a closed chat model. TODO (M2): model name(s) + version, number of generated questions, how they were made (prompt / source text).
No test questions were used for training, tuning or prompt design.

**Test overlap check (Oct 12, `tools/overlap_check.py`, normalised exact match, counts only):**
the test set (2,146 questions) was compared with every training file. Same question text AND same options:
`train_all` + `dev_train` (final adapter) = **0**; `train_all_v2` (v2 adapter) = **1** (medium).
40 test questions share only a short generic question text (17–66 characters) with a training item, but with different options, so they are not duplicates.
Nothing in the test set was edited; no test question was read for system design.

## Training setup

- QLoRA: base in 4-bit NF4, LoRA r=16, α=32, dropout 0.05, target q/k/v/o, LR 2e-4, batch 2 × grad-accum 8, 1 epoch, seed 42, options rotated during training.
- Config: `configs/ft_gemma3_4b_mix_all.yaml` (run with `EPOCHS=1` via `notebooks/kaggle_train_run.ipynb`).

## Inference

- Prompt template: `si_basic` (Sinhala instruction, same as training), chat template of the model.
- Few-shot: k = 0
- Decoding: logit scoring over option labels "1"–"4" (deterministic), permutations = 1
- Test input: the official test release is a folder (easy/ medium/ hard/, one JSON array per subject); `run.sh` reads the folder directly. Predictions are keyed by (subject, level, q_no) because q_no restarts per subject file.
- Answers are always "1"–"4" (Codabench Data page: "four options (1-4) and exactly one correct answer"). 57 test items carry 5–10 choices (often empty); only the first four are shown and scored.
- No internet, no retrieval, no human in the loop.
- Reproducibility check: rehearsal on dev_heldout (answers removed) → `run.sh` → predictions.zip → **40.18 %** Easy, identical across three runs.

## Organiser clarifications (parameter limit)

| Date | Question | Answer (organisers) |
|---|---|---|
| Oct 2026 | Do unused vision/audio encoders of a multimodal base count towards 8B? | No – only the parts used at inference count. Gemma-3-4B is used text-only (~3.9 B). |
| Oct 11, 2026 (WhatsApp, Nirasha) | One base (Gemma-3-4B) + several LoRA adapters: is the base counted once or once per adapter? | "The base model is counted only once. Only needs having a base model less than 8B." |
| Oct 17, 2026 (WhatsApp, Nirasha) | Is an official instruction-tuned ("-it") open-weight checkpoint (under 8B) allowed, or only base models? | "Yes it's allowed to use an instruction fine tuned model" |
| Oct 17, 2026 (WhatsApp, Nirasha) | Release date rule (before 1 Oct 2026): the family's announcement date or the upload date of the specific checkpoint? | "The release date means the date of the model released.. not the base model or family announcement date.. just the date that the model that you are going to use was announced" |
| Oct 28, 2026 | TODO (Chamani): is option permutation at inference (scoring the same question with the options reordered, summed, single model + adapter) allowed? | TODO answer + date + screenshot |

Rule text on the shared-task page (checked Oct 16): "The 8B limit applies to all neural components loaded and used during inference. If a multimodal checkpoint includes vision or audio encoders but your system uses only the text component, the unused encoders do not count. Any adapters or additional neural components used during inference must be included in the total." And for adapters: the base counts once if loaded once; every loaded adapter counts, even if not used on every question. Option shuffling is for development experiments; at test time the system must give one final prediction per question, with no selection among repeated runs (our final system uses permutations 1).

Screenshots of these answers are kept by the team lead (Chamani). If a multi-adapter ensemble is used in the final system, the table "Models loaded at inference" will list every adapter.

## Citation

Pramodya et al., *SinhalaMMLU: A Comprehensive Benchmark for Evaluating Multitask
Language Understanding in Sinhala*, EMNLP 2025, pp. 32943–32961.
https://aclanthology.org/2025.emnlp-main.1673/
