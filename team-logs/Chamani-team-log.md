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

### ✅ Task 10: v2 data + Codabench format (Oct 11, evening)
- M2's O/L–A/L past papers (3,776 rows) → `tools/add_olal.py`: cleaned, deduplicated, options shuffled → 3,368 rows into `train_all_v2.jsonl` (12,367) + 300 held out as `olal_heldout.jsonl` (150 medium + 150 hard, real exam questions) → `eval_v2.jsonl` (855).
- Trained `ft_gemma3_4b_mix_all_v2` (1 epoch, ~7 h, Kaggle). Training eval on eval_v2: E 39.28 / M 37.33 / H 77.33.
- Codabench Data page shows `"q_no":1` as a number → `prediction_row` writes q_no as int, everything else as string; validator updated. Dev Phase submission accepted.
- Organiser clarification (Nirasha, WhatsApp): with one base + several LoRA adapters, the base is counted once → adapter ensembles are allowed. Added to MANIFEST.
- New configs: `ft_gemma3_4b_mix_all_seed7` (ensemble member), `pt_mix_all_v2_{base,perm4}`, `final_v2`, `final_v2_perm4`.

---

## 2026-10-12 · Test phase, day 1 🚀

### ✅ Task 11: Test set download + checks
- Official test set from HF (`SinhalaMMLU-SharedTask/Sinhala-MMLU-SharedTask-Test-Dataset`): **2,146 questions** (easy 578 / medium 1,105 / hard 463), 39 JSON files in `easy/ medium/ hard/` folders. Kept only in `data/test/` (git-ignored) and a **private** Kaggle dataset `ape-llama-test`.
- **Overlap check** (`tools/overlap_check.py`, counts only, no question printed): same question + same options as training data → `train_all` + `dev_train` (final adapter) = **0**, `train_all_v2` = **1** (medium). 40 test items share only a short generic question text with different options (not duplicates). Recorded in MANIFEST.

### ✅ Task 12: Test-set format fixes (would have crashed the run)
- The test set is a **folder**, not one file → `read_jsonl` reads a folder (all JSON files, sorted).
- The same subject appears in several levels, so `q_no` repeats (320 duplicates on subject + q_no) → prediction key is now **(subject, level, q_no)**; all 2,146 unique.
- 57 test items have 5–10 choices (often empty) and 71 have all-empty choices. Codabench Data page: "four options (1-4)" → only options 1–4 are shown, scored and rotated; answers are always "1"–"4"; validator rejects anything else. (Labels "10"+ would also clash with "1" and crash scoring.) 4-option questions (97 %) are unchanged.
- Commit `f64a4b2`. Asked Nirasha to confirm the 5+ choice questions.

### ✅ Task 13: Submission #1 `final` → **37.14 macro**
| Level | Test (Codabench) | Local estimate | Trust |
|---|---|---|---|
| Easy | **39.62** (229/578) | dev_heldout 40.18 | ✅ |
| Medium | **34.66** (383/1105) | olal_heldout 35.33 | ✅ |
| Hard | **37.15** (172/463) | olal_heldout 66.00 / eval_all 91.0 | ❌ local hard far too easy |
| **Macro** | **37.14** | | |

- Pipeline is correct: test Easy ≈ dev Easy.
- For context, the SinhalaMMLU paper's ≤8B open models score ~22–25 zero-shot (Qwen2.5-32B 36.47).
- **Main weakness: Medium/Hard.** Training on AI-generated medium/hard questions did not transfer to real exam questions → we need more **real O/L–A/L past-paper MCQs**.
- From now on: trust dev_heldout (Easy) and olal_heldout Medium; do not use eval_all / olal Hard for decisions.
- All submissions are logged in `results/submissions.md`.

### ✅ Task 14: eval_v2 comparison (M2 runs, predict.py)
| System | Easy | Medium | Hard* | Macro |
|---|---|---|---|---|
| final | 40.18 | 35.33 | 66.00 | 47.17 |
| v2 | 39.28 | 36.67 | 76.67 | 50.87 |
| v2 perm4 | 39.28 | 34.67 | 78.00 | 50.65 |
\* not reliable.
- v2 vs final: Easy −0.9, Medium +1.3 (2 questions of 150) → passes the rule; the test (1,105 medium) decides → submission #2 `final_v2`.

### ✅ Task 15: Team changes today
- Tharushi was away in the morning → M2 (Hashini) ran both eval runs. Tharushi trains `seed7` in the afternoon (training notebook re-shared, `EPOCHS = 1`).
- Kumodi's Kaggle GPU hours are used up until Saturday (Oct 17) → collects real past-paper MCQs (Medium/Hard) + writes the training-experiments part of the report; Colab eval notebook (`notebooks/colab_eval_run.ipynb`) for short eval runs (r32 adapter on eval_v2).
- Fixed the eval notebook's results-push cell (quote error in f-string).
- Kaggle hours left before reset: Chamani ~19 h, Tharushi ~7.5 h (after seed7), Hashini ~20 h.

### 🔜 Open
- [ ] #2 `final_v2` and #3 `final_perm4` → fill `results/submissions.md`.
- [ ] Oct 13: ensemble code (final + seed7 + v2), eval on Colab/Kaggle → submit if better.
- [ ] Oct 13: continue training v2 for a 2nd epoch (~7 h, LR 1e-4) → eval Oct 14.
- [ ] Oct 13–19: real past papers (Hashini + Kumodi) → Oct 20–22 `v3-all` (all data incl. held-out files).
- [ ] MANIFEST: M2's AI-data details, `requirements.lock.txt`, adapter access, param count.
