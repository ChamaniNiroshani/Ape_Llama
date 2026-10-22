# MMLU Shared Task Experiment Log

## Section 5: Qwen2.5-7B QLoRA Feasibility Test

- **Model:** `Qwen/Qwen2.5-7B-Instruct`
- **GPU:** 2 × NVIDIA Tesla T4 (16 GB VRAM each)
- **Dataset:** `dev_train.jsonl` (1,296 records)
- **Quantization:** 4-bit QLoRA
- **LoRA rank:** 16
- **Batch size:** 2
- **Gradient accumulation:** 8
- **Test:** 20 training steps
- **Result:** PASS
- **Runtime:** 455.4 seconds (7 minutes 35 seconds)
- **Average step time:** 22.77 seconds
- **Training loss:** 2.235
- **Trainable adapter parameters:** 10,092,544
- **Estimated full training time:** Approximately 62 minutes, excluding setup and model download.
- **Peak GPU memory:** Not recorded.

### Conclusion

The 20-step feasibility test completed without an out-of-memory (OOM) error. This confirmed that QLoRA training was feasible in the tested environment. Full training and model-quality evaluation were subsequently performed as documented below.

---

## Section 6: QLoRA Configuration Smoke Tests

All tests used `data/dev_train.jsonl` (1,296 training questions) and `--max-steps 5`.

### Smoke Test Results

| Model | Learning Rate | Steps | Runtime | Training Loss | Result |
|---|---:|---:|---:|---:|---|
| Qwen2.5-7B-Instruct | 1e-4 | 5/5 | 100.3 s | 5.300 | PASS |
| Qwen2.5-7B-Instruct | 2e-4 | 5/5 | 110.0 s | 4.722 | PASS |
| Qwen3-4B | 1e-4 | 5/5 | 67.23 s | 3.860 | PASS |
| Qwen3-4B | 2e-4 | 5/5 | 68.64 s | 3.856 | PASS |

### Observations

- All four smoke tests completed and saved their LoRA adapters.
- No OOM errors occurred.
- PyTorch checkpoint and CUDA stream warnings appeared but did not stop training.
- These short tests established basic training feasibility only; they did not establish model quality or the best learning rate.
- Gemma 3-4B access was initially blocked while Hugging Face approval was pending. This issue was subsequently resolved sufficiently to run the Gemma experiment documented in Section 8.

### Conclusion

The four smoke tests passed. Qwen2.5-7B and Qwen3-4B could both be trained for the initial five-step test under the tested configurations. Full-training results were required before making model-selection decisions.

---

## Section 7: Qwen2.5-7B-Instruct QLoRA Fine-Tuning

**Date:** 9 October 2026  
**Contributor:** Kumodhi

### Objective

Fine-tune Qwen2.5-7B-Instruct using QLoRA and compare learning rates of `1e-4` and `2e-4` on a held-out development dataset.

### Experimental Setup

- **Base model:** `Qwen/Qwen2.5-7B-Instruct`
- **Fine-tuning method:** QLoRA with 4-bit quantization
- **Training dataset:** `dev_train.jsonl` (1,296 questions)
- **Epochs:** 2
- **Batch size:** 2
- **Gradient accumulation steps:** 8
- **LoRA rank:** 16
- **LoRA alpha:** 32
- **LoRA dropout:** 0.05
- **Evaluation dataset:** `dev_heldout.jsonl` (555 questions)
- **Evaluation protocol:** The held-out dataset was used for evaluation, not training.

### Training Results

| Configuration | Learning Rate | Steps Completed | Training Loss | Status |
|---|---:|---:|---:|---|
| Qwen2.5-7B QLoRA | 1e-4 | 162/162 | 1.558 | Completed |
| Qwen2.5-7B QLoRA | 2e-4 | 162/162 | 1.490 | Completed |

Both training runs completed successfully, and both adapter directories were confirmed to exist.

### Held-Out Evaluation Results

| Configuration | Questions | Easy Accuracy | Reported Macro Accuracy |
|---|---:|---:|---:|
| Qwen2.5-7B QLoRA, LR 1e-4 | 555 | 32.07% | 32.07% |
| Qwen2.5-7B QLoRA, LR 2e-4 | 555 | 34.23% | 34.23% |

The LR `2e-4` configuration achieved 34.23%, an improvement of 2.16 percentage points over LR `1e-4`.

**Metric clarification:** These are the recorded results for `dev_heldout.jsonl`. They should not be directly compared with results calculated over `eval_all.jsonl`, which contains questions from different difficulty levels. The evaluation script and metric definitions should be checked before interpreting the reported macro accuracy.

### Saved Artifacts

- `outputs/full_ft_qwen25_7b_qlora_lr1em4/adapter`
- `outputs/full_ft_qwen25_7b_qlora_lr2em4/adapter`
- `configs/full_ft_qwen25_7b_qlora_lr1em4.yaml`
- `configs/full_ft_qwen25_7b_qlora_lr2em4.yaml`
- `configs/eval_full_qwen25_7b_lr1em4.yaml`
- `configs/eval_full_qwen25_7b_lr2em4.yaml`
- `results/results.csv`

### Issues and Follow-up

- The two Qwen2.5-7B training runs and their held-out evaluations are completed.
- The LR `2e-4` result was better on the reported held-out accuracy.
- The prediction-output paths should be checked to confirm that the two evaluation runs did not overwrite each other's predictions.
- The LR `2e-4` configuration-name mismatch previously identified in `results/results.csv` needs confirmation that it has been corrected.
- The planned full Qwen3-4B fine-tuning experiments still need to be verified. Earlier status checks found the expected adapter directories missing.
- Remaining experiments should be evaluated using consistent datasets and metric definitions.
- Adapter-sharing procedures should be confirmed with the team. Adapter weights should not be committed to Git if excluded by `.gitignore`.

### Conclusion

Both Qwen2.5-7B QLoRA training runs completed all 162 steps. The LR `2e-4` run achieved the higher reported held-out easy accuracy of 34.23%. The two configurations have been trained and evaluated, but further experiments and consistent cross-model evaluation are needed before selecting a final model.

---

## Section 8: Gemma 3-4B LoRA Rank 32 Experiment

**Date:** 10 October 2026  
**Contributor:** Kumodhi (M3)  
**Status:** Training, evaluation, Hugging Face upload, and GitHub results push completed.

### Objective

Evaluate `google/gemma-3-4b-it` using LoRA rank 32 with the `ft_gemma3_4b_mix_all_r32` configuration for the Sinhala MMLU shared task.

### Experimental Setup

- **Base model:** `google/gemma-3-4b-it`
- **Configuration:** `ft_gemma3_4b_mix_all_r32`
- **Fine-tuning method:** LoRA
- **LoRA rank:** 32
- **Training epochs:** 1
- **Training dataset:** `train_all.jsonl`, 8,999 questions
- **Evaluation dataset:** `data/eval_all.jsonl`, 955 questions
- **Prompt template:** `si_basic`
- **Few-shot examples:** 0
- **Permutations:** 1
- **Training loss:** 0.7363
- **Approximate training duration:** 4 hours 25 minutes

### Evaluation Results

| Metric | Questions | Accuracy |
|---|---:|---:|
| Easy accuracy | 555 | 38.20% |
| Medium accuracy | 200 | 79.00% |
| Hard accuracy | 200 | 91.50% |
| Macro accuracy | Three difficulty groups | 69.57% |
| Overall accuracy | 955 | 57.91% |

### Result Interpretation

The experiment achieved 69.57% macro accuracy and 57.91% overall accuracy on `eval_all.jsonl`.

The team specified that the rank-32 configuration should be selected only if its Easy accuracy improved by more than two percentage points over the `mix_all` baseline of 38.20%.

- **Baseline Easy accuracy:** 38.20%
- **Required Easy accuracy:** Greater than 40.20%
- **Observed Easy accuracy:** 38.20%
- **Improvement:** 0.00 percentage points
- **Selection rule:** Not satisfied

Therefore, this experiment did not meet the team's stated Easy-accuracy threshold for selecting the rank-32 configuration. The final model choice should follow the team's comparison and decision.

### Hugging Face Artifact

The trained adapter was uploaded successfully to:

[Hugging Face: KumodhiRajapura/ft_gemma3_4b_mix_all_r32](https://huggingface.co/KumodhiRajapura/ft_gemma3_4b_mix_all_r32)

### Results Tracking

The experiment result was added to `results/results.csv` with the following recorded values:

- Contributor: `member3`
- Configuration: `ft_gemma3_4b_mix_all_r32`
- Base model: `google/gemma-3-4b-it`
- Adapter path: `outputs/ft_gemma3_4b_mix_all_r32/adapter`
- Prompt template: `si_basic`
- Evaluation file: `data/eval_all.jsonl`
- Evaluation questions: 955
- Easy: 38.20%
- Medium: 79.00%
- Hard: 91.50%
- Macro: 69.57%

### GitHub Update and Conflict Resolution

The result was committed and pushed to the shared GitHub repository:

- **Repository:** [ChamaniNiroshani/Ape_Llama](https://github.com/ChamaniNiroshani/Ape_Llama)
- **Results file:** [results/results.csv](https://github.com/ChamaniNiroshani/Ape_Llama/blob/main/results/results.csv)
- **Commit:** `bcc7557`
- **Commit message:** `Add Gemma 3 4B LoRA evaluation results`
- **Push status:** Successful

During the update, the local branch was behind the remote branch, and a conflict occurred in `results/results.csv`. The conflict was resolved by preserving the latest remote results and adding the new experiment result. The changes were rebased on the updated `main` branch and pushed without force-pushing.

The local training configuration changes were stashed separately rather than included in the results commit. The stash was retained for possible later use.

### Follow-up Tasks

- [ ] Share the evaluation table screenshot with the team.
- [ ] Confirm that the notebook's final `uploaded` and `pushed` outputs have been shared if requested.
- [ ] Confirm that the Kaggle session has been stopped.
- [ ] Restore the stashed configuration changes only if they are still needed.
- [ ] Continue remaining planned experiments and compare their results consistently.

### Conclusion

The Gemma 3-4B LoRA rank-32 experiment completed successfully. The adapter was uploaded to Hugging Face, and the evaluation result was committed and pushed to GitHub. Although the model achieved 69.57% macro accuracy, its Easy accuracy did not exceed the team's required threshold of 40.20%.

---

## Section 9: Overall Progress and Outstanding Work

### Completed Work

- [x] Tested Qwen2.5-7B QLoRA feasibility for 20 training steps without an OOM error.
- [x] Completed four QLoRA smoke tests across Qwen2.5-7B and Qwen3-4B with two learning rates.
- [x] Completed Qwen2.5-7B QLoRA training with LR `1e-4` for 162 steps.
- [x] Completed Qwen2.5-7B QLoRA training with LR `2e-4` for 162 steps.
- [x] Evaluated both Qwen2.5-7B adapters on 555 held-out questions.
- [x] Completed the Gemma 3-4B LoRA rank-32 training and evaluation run.
- [x] Uploaded the Gemma adapter to Hugging Face.
- [x] Added the Gemma result to `results/results.csv`.
- [x] Resolved the Git remote-update conflict while preserving existing team results.
- [x] Pushed the Gemma results commit to GitHub.

### Outstanding Work

- [ ] Verify that the Qwen2.5-7B evaluation runs used separate prediction files.
- [ ] Verify and, if necessary, correct the LR `2e-4` configuration-name mismatch in `results/results.csv`.
- [ ] Verify the status of the planned full Qwen3-4B experiments and their adapter artifacts.
- [ ] Continue any remaining planned experiments.
- [ ] Compare final candidates on consistent evaluation datasets and metric definitions.
- [ ] Confirm the team's final model-selection decision.
- [ ] Share any required screenshots or notebook completion confirmations.
- [ ] Confirm that no unnecessary Kaggle sessions remain active.
- [ ] Confirm whether the stashed training configuration changes are still needed.
- [ ] Confirm the team's preferred adapter-sharing process.

### Overall Conclusion

The work progressed from initial QLoRA feasibility checks to completed Qwen2.5-7B fine-tuning and a Gemma 3-4B rank-32 experiment. Both Qwen learning-rate configurations completed training and held-out evaluation. The Gemma adapter was successfully uploaded, and its evaluation results were pushed to the shared repository.

The experiments show that training can be completed with the tested configurations, but the best final model cannot be selected from training loss alone. Final selection requires consistent evaluation, verification of outstanding experiment artifacts, and application of the team's agreed selection criteria.

---

## Section 10: Additional LR `2e-4` Run — 100-Step Resource-Limited Run

**Contributor:** Kumodhi

### Run Note

A separate run using learning rate `2e-4` was intentionally configured with `max_steps=100` because the available GPU resources and compute budget were limited. The run was capped at 100 steps to keep the experiment manageable. This was a deliberate configuration choice; it should not be described as an out-of-memory error or an unexpected runtime failure unless the logs provide evidence for that.

### Comparability

This 100-step run is **not directly comparable** to the 292-step run because the runs used different numbers of training steps. Any comparison of training loss or model quality should account for the difference in training duration and should use the same evaluation dataset, evaluation procedure, and metrics.

**Evidence note:** This explanation is based on the contributor's report about why `max_steps=100` was selected. Keep the run configuration or notebook output showing `max_steps=100` with the experiment logs when available.
