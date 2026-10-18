# SinhalaMMLU Shared Task – Member 1 Experiment Record

**Member:** Tharushi  
**Role:** Model Evaluation, Kaggle Fine-Tuning, Prompt Experimentation, Seed Variability Testing  
**Project:** Ape_Llama  
**Period:** 9–17 October 2026

## 2026-10-09 – Baseline Model Evaluation

### Task 1: Qwen2.5 7B Smoke Test

**Configuration:** `qwen_smoke`  
**Model:** `Qwen/Qwen2.5-7B-Instruct`  
**Dataset:** `data/sample/sample_dev.jsonl`  
**Questions:** 9  
**Prompt:** `si_basic`

**Results:**
- Easy: 33.33%
- Medium: 66.67%
- Hard: 66.67%
- Macro: 55.56%

**Recorded time:** 04:48  
**Git revision:** `6b79abf`

Completed an initial small-sample baseline evaluation to check the multiple-choice inference workflow. Because the evaluation contained only nine questions, the results were not considered sufficient for final model selection.

### Task 2: Gemma 3 4B Baseline

**Configuration:** `gemma3_4b_si`  
**Model:** `google/gemma-3-4b-it`  
**Dataset:** `eval_all.jsonl`  
**Questions:** 955  
**Prompt:** `si_basic`

**Results:**
- Easy: 37.12%
- Medium: 64.00%
- Hard: 81.50%
- Macro: 60.87%

**Recorded time:** 05:07  
**Git revision:** `5a6e31b`

Evaluated Gemma 3 4B as a zero-shot model and compared its results with the other candidate models.

### ✅ Task 3: Qwen3 4B Baseline

**Status:** Complete  
**Configuration:** `qwen3_4b_si`  
**Model:** `Qwen/Qwen3-4B`  
**Dataset:** `eval_all.jsonl`  
**Questions:** 955

**Results:**
- Easy: 30.09%
- Medium: 56.50%
- Hard: 65.50%
- Macro: 50.70%

**Recorded time:** 05:39  
**Git revision:** `5a6e31b`

Conducted the Qwen3 4B zero-shot evaluation and recorded the results under `member1`.

**Outcome:** Gemma 3 4B achieved a higher macro score than Qwen3 4B on the same evaluation dataset, supporting its selection for fine-tuning.

---

## 2026-10-10 – Gemma 3 Fine-Tuning

### ✅ Task 4: Combined Dataset Training

**Status:** Complete  
**Configuration:** `ft_gemma3_4b_mix_all`  
**Model:** `google/gemma-3-4b-it`  
**Training questions:** 8,999  
**Training method:** 4-bit QLoRA  
**Epochs:** 1  
**Dataset for evaluation:** `eval_all.jsonl` (955 questions)

**Results:**

| Level | Accuracy |
|---|---:|
| Easy | 38.20% |
| Medium | 81.00% |
| Hard | 91.00% |
| Macro | 70.07% |

**Recorded time:** Approximately 04:00  
**Git revision:** `2fd3438`

Trained Gemma 3 4B using the team's combined dataset and evaluated the resulting adapter.

The automatic results push from the notebook failed. The evaluation record was later added manually using the Kaggle output.

**Outcome:** The combined-data adapter improved the recorded evaluation macro score from 60.87% to 70.07% compared with the Gemma 3 zero-shot baseline on `eval_all`.

---

## 2026-10-10 – Prompt Experiments

### ✅ Task 5: Gemma 3 Prompt Optimization

**Status:** Complete  
**Model:** `google/gemma-3-4b-it`  
**Adapter:** `ft_gemma3_4b_mix_all`  
**Dataset:** `dev_heldout.jsonl`  
**Questions:** 555 Easy  
**Evaluation method:** Multiple-choice scoring

Tested four prompt configurations.

| Config | Modification | Accuracy |
|---|---|---:|
| `pt_mix_all_base` | Original `si_basic` prompt | 40.18% |
| `pt_mix_all_perm4` | Four option permutations | 41.44% |
| `pt_mix_all_fewshot3` | Three few-shot examples | 39.64% |
| `pt_mix_all_teacher` | `si_teacher` template | 38.02% |

**Evaluation times:**
- Baseline: 18:12
- Permutation ×4: 18:31
- Few-shot ×3: 18:47
- Teacher-style: 18:54

**Recorded Git revision:** `d69c965-dirty`

**Findings:**
- Permutation averaging achieved the highest Easy accuracy.
- It improved accuracy by 1.26 percentage points over the baseline.
- Few-shot prompting decreased accuracy by 0.54 points.
- The teacher-style prompt decreased accuracy by 2.16 points.

**Decision:** Retain the original `si_basic` prompt with one permutation as the primary configuration because the best improvement did not exceed the team's +2 percentage-point selection threshold.

**Outcome:** Completed the four prompt experiments and contributed to the Gate 2 prompt-selection decision.

---

## 2026-10-12 – Gemma 3 Seed Variability Experiment

### ✅ Task 6: Seed 7 Fine-Tuning

**Status:** Complete  
**Configuration:** `ft_gemma3_4b_mix_all_seed7`  
**Model:** `google/gemma-3-4b-it`  
**Dataset for evaluation:** `eval_v2.jsonl`  
**Questions:** 855  
**Prompt:** `si_basic`

**Results:**

| Level | Accuracy |
|---|---:|
| Easy | 38.92% |
| Medium | 29.33% |
| Hard | 61.33% |
| Macro | 43.20% |

**Recorded time:** 11:44  
**Git revision:** `9206a6c-dirty`

Trained an alternative Gemma 3 QLoRA adapter using random seed 7 and evaluated it on the updated `eval_v2` dataset.

The new evaluation set included real examination questions for Medium and Hard, providing a different assessment from the earlier `eval_all` dataset.

**Outcome:** Produced an alternative seed-based adapter and contributed additional evidence about evaluation variability and generalization.

---

## 2026-10-17 – Gemma 4 Fine-Tuning

### ✅ Task 7: Gemma 4 E4B Run D – Seed Noise Testing

**Status:** Complete  
**Configuration:** `ft_gemma4_e4b_v3_seed7`  
**Model:** `google/gemma-4-e4b-it`  
**Training dataset:** `train_g4_v3.jsonl`  
**Training questions:** 10,701  
**Evaluation dataset:** `eval_v2.jsonl`  
**Evaluation questions:** 855  
**Prompt:** `si_basic`

**Training settings:**

| Setting | Value |
|---|---|
| Seed | 7 |
| Epochs | 1 |
| Learning rate | 1e-4 |
| Batch size | 1 |
| Gradient accumulation | 16 |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| GPUs | T4 × 2 |
| Training steps | 335 |
| Training duration | 7h 09m |
| End-to-end runtime | Approximately 7h 25m |
| Training loss | 1.578 |

**Evaluation results:**

| Level | Accuracy |
|---|---:|
| Easy | 52.07% |
| Medium | 43.33% |
| Hard | 86.67% |
| Macro | 60.69% |

**Recorded time:** 13:49  
**Source-code revision:** `38aba5e`  
**Results-push commit:** `b45c81d`

**Hugging Face adapter:**  
`ape-llama-sinmmlu/ft_gemma4_e4b_v3_seed7`

Completed Gemma 4 E4B training with the same intended configuration as Run A except for the random seed.

Successfully saved the adapter, evaluated it, uploaded it to Hugging Face, and pushed the results to GitHub.

### Seed comparison

| Model | Easy | Medium | Hard | Macro |
|---|---:|---:|---:|---:|
| Zero-shot Gemma 4 | 52.07% | 45.33% | 82.00% | 59.80% |
| Run A – Hashini | 52.79% | 45.33% | 88.67% | 62.26% |
| Run D – Tharushi | 52.07% | 43.33% | 86.67% | 60.69% |

**Findings:**
- Changing the seed produced different evaluation results.
- Run D scored 1.57 percentage points lower in macro accuracy than Run A.
- Run D's Easy/Medium average was 47.70%.
- This did not satisfy the team's minimum 50.7% Easy/Medium threshold.
- The result demonstrated that small accuracy improvements may be sensitive to random-seed variation.

**Outcome:** Completed the Gemma 4 Run D seed-noise experiment and contributed its results to the model-selection decision.

---

## Final Contribution Summary

**Completed evaluations:** Qwen3 baseline, Gemma 3 baseline participation, Gemma 3 prompt comparisons, and Gemma 4 seed testing.

**Completed fine-tuning runs:**
1. `ft_gemma3_4b_mix_all`
2. `ft_gemma3_4b_mix_all_seed7`
3. `ft_gemma4_e4b_v3_seed7`

**Completed prompt experiments:**
1. `pt_mix_all_base`
2. `pt_mix_all_perm4`
3. `pt_mix_all_fewshot3`
4. `pt_mix_all_teacher`

**Technical contributions:**
- Kaggle notebook setup and execution
- QLoRA model fine-tuning
- Multiple-choice evaluation
- Prompt configuration experimentation
- Training-loss and GPU monitoring
- Troubleshooting notebook and credential issues
- Random-seed variability analysis
- Hugging Face adapter upload
- GitHub experiment-result recording
- Supporting model-selection decisions through evaluation data

**Final outcome:** Contributed reproducible Kaggle-based experiments and comparative evaluation evidence to support the SinhalaMMLU shared-task team's model-selection and submission strategy.