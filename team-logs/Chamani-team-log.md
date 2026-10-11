# Team Log – SinhalaMMLU Shared Task - Chamani

Role: Team lead · M4 (pipeline / Kaggle) · Gemma-3-4B fine-tuning

---

## 2026-10-09 · Data, baselines, training setup

### ✅ Task 1: Dev data + train/eval splits
**Status:** ✅ Complete · **Gate:** Gate 1

- `tools/merge_dev.py`: merged the per-subject dev files into one `data/dev.json` (checks counts, levels, duplicate (subject, q_no)).
- `tools/split_dev.py` (seed 42, 30 % held out): `dev_train.jsonl` (1296) / `dev_heldout.jsonl` (555, Easy).
- `tools/build_train.py`: cleaned M2's public data (bad rows, duplicates, overlap with dev removed, options shuffled with seed 42), held out 200 medium + 200 hard as `pub_heldout`.

| File | Rows | Use |
|---|---|---|
| `train_all.jsonl` | 8999 | dev_train + public (easy/medium/hard) |
| `train_easy.jsonl` | 4400 | dev_train + public easy |
| `eval_all.jsonl` | 955 | dev_heldout (555 easy) + pub_heldout (200 medium + 200 hard) |

- Data files live only in the private Kaggle dataset `ape-llama-data` (not GitHub).
- Fix in `sinmmlu/data.py`: some rows store the option *text* as the answer (e.g. answer 24) → matched to the option number.

### ✅ Task 2: Qwen2.5-7B baseline
| Model | Easy | Medium | Hard | Macro |
|---|---|---|---|---|
| Qwen2.5-7B (si_basic) | 23.60 | 39.50 | 63.00 | 42.03 |

- No bug: the model over-picks option "4" and does not follow the "answer with the number" instruction well.
- Noted dev label noise (e.g. Health q14, History q9). Data not edited.

### ✅ Task 3: HF org + training pipeline
- Created HF org **`ape-llama-sinmmlu`** (private adapter repos), invited the team.
- Configs `ft_gemma3_4b_mix_{all,easy,devtrain}.yaml` (QLoRA 4-bit, r16/α32, LR 2e-4).
- `notebooks/kaggle_train_run.ipynb`: background Kaggle run → train → eval → adapter to HF → results row to `results.csv`.
- Launched `mix_devtrain` (me); `mix_all` (M1, 1 epoch) and `mix_easy` (M2) ran overnight.

---

## 2026-10-10 · Decisions, rules, submission pipeline

### ✅ Task 4: Data-mix decision
| Run | Train data | Easy | Medium | Hard |
|---|---|---|---|---|
| Baseline Gemma-3-4B | – | 37.1 | 64.0 | 81.5 |
| mix_devtrain | dev_train | 40.0 | 66.0 | 81.5 |
| mix_easy | public easy | 38.4 | 79.0 | 88.5 |
| **mix_all** | public all | 38.2 | **81.0** | **91.0** |

- Easy differences are inside noise (±2 on 555 questions); M3's two LR runs showed the same setup can move ~1.5 points.
- **Decision:** `train_all` (mix_all). Equal on Easy, best on Medium/Hard (test score is macro over E/M/H).
- LR (M3): 1e-4 ≈ 2e-4 → keep **2e-4**.
- Note: medium/hard eval (pub_heldout) comes from the same source as the public training data → used only as a "no harm" check.

### ✅ Task 5: Rules check (sinhalammlu.ucsc.cmb.ac.lk)
- **≤ 8B total**, every inference component counted; LoRA counts on top of its base; quantisation does not reduce the count → 8B models (Llama-3-8B, SinLlama, Qwen3-8B) are out; Gemma-3-4B + adapter is fine.
- Ensembles: every member counts → asked the organisers whether several adapters on one base count the base once (waiting).
- No training / prompt design on test questions; no retrieval; public data allowed.
- Score = (Easy + Medium + Hard) / 3. Test phase Oct 12–27, 3 submissions per day.
- Organisers re-run the code; only reproduced runs are ranked.

### ✅ Task 6: Submission format check
- Rules: `predictions.zip` → `predictions.jsonl`, fields `q_no, subject, category, level, answer`, **all values strings**.
- Found: `q_no` was written as a number → fixed `prediction_row` (all strings) and `make_submission.py` now rejects non-string values. Test updated.

### ✅ Task 7: Tools for today's experiments
- `ft_gemma3_4b_mix_all_r32.yaml` → M3 (LoRA size, only r 16→32, 1 epoch).
- `pt_mix_all_{base,perm4,fewshot3,teacher}.yaml` + `notebooks/kaggle_eval_run.ipynb` → M1 (prompt tests, eval only).
- `tools/error_analysis.py` → M2 (accuracy per subject + answer-position bias).

M2 result (mix_all, dev_heldout Easy **40.18**): weakest subjects are Sri Lanka–specific (Christianity 19 %, Dancing 26 %, History 33 %, Sinhala lit. 33 %, Eastern music 34 %); Science/Health best (~54 %). Option "4" predicted 160× vs 116× correct → position bias. → M2 collects data for the weak subjects.

### ✅ Task 8: Test-day notebook + rehearsal
- `notebooks/kaggle_submit_run.ipynb` (Kaggle: `ape-llama-submit`): test file → `bash run.sh` (the organisers' command) → `predictions.zip` in Output.
- Fixed: adapter files in an HF sub-folder (also in the eval notebook).
- Rehearsal: dev_heldout with answers removed → zip → scored **40.18 %** = eval run → pipeline works and is deterministic.

### 🔜 Open (Gate 2, Oct 11)
- [ ] M1 prompt tests + M3 r32 results → choose settings (switch only if Easy +2 and Medium/Hard not −2).
- [ ] `configs/final.yaml` + MANIFEST (model revision pin, parameter count, data sources).
- [ ] How the organisers get the adapter (HF repo is private).
- [ ] Add the missing `mix_all` / `mix_easy` rows to `results.csv`.
- [ ] Oct 12: first Codabench submission with `ape-llama-submit`.

---

## 2026-10-11 · Gate 2 – final system frozen 🔒

### ✅ Task 9: Final decisions
| Card | Result | Decision |
|---|---|---|
| Data mix | equal Easy, best Med/Hard | `train_all` |
| LR (M3) | 1e-4 ≈ 2e-4 | 2e-4 |
| LoRA size (M3) | r32: E 38.2 / M 79.0 / H 91.5 vs r16: 38.2 / 81.0 / 91.0 | r16 |
| Prompt (M1) | base 40.18 · perm4 41.44 · fewshot3 39.64 · teacher 38.02 | `si_basic`, perms 1 (perm4 +1.26 < +2 rule) |

- `configs/final.yaml` = Gemma-3-4B-it + `mix_all` adapter + si_basic, perms 1. `configs/final_perm4.yaml` = same with perms 4 (test-phase candidate).
- Final rehearsal with `final.yaml`: **40.18 %** (same as the eval run).
- Pinned: base `093f9f38…`, adapter `5b7e0b17…`. `MANIFEST.md` filled (TODO: exact adapter params, M2's AI-data details, adapter access).

### 🔜 Test phase plan (Oct 12–27, 3 submissions/day)
- Oct 12: #1 `final`, #2 `final_perm4`.
- Next: `mix_all_v2` (M2's new data for the weak subjects) → overlap check → train (M3) → submit if better.
