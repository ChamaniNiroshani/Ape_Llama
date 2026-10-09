## Section 5: Qwen2.5-7B QLoRA Test

- Model: Qwen/Qwen2.5-7B-Instruct
- GPU: 2 x NVIDIA Tesla T4 (16 GB VRAM each)
- Dataset: dev_train.jsonl (1,296 records)
- Quantization: 4-bit QLoRA
- LoRA rank: 16
- Batch size: 2
- Gradient accumulation: 8
- Test: 20 training steps
- Result: PASS; all 20 steps completed without an out-of-memory error.
- Runtime: 455.4 seconds (7 minutes 35 seconds)
- Average step time: 22.77 seconds
- Training loss: 2.235
- Trainable adapter parameters: 10,092,544
- Estimated full training time: approximately 62 minutes, excluding setup and model download.
- Peak GPU memory: Not recorded.
- Conclusion: The 20-step QLoRA feasibility test completed successfully. Full training and model-quality evaluation are pending.


## Section 6: QLoRA Configuration Smoke Tests

All tests used `data/dev_train.jsonl` (1,296 training questions)
and `--max-steps 5`.

| Model | Learning Rate | Steps | Runtime | Training Loss | Result |
|---|---:|---:|---:|---:|---|
| Qwen2.5-7B-Instruct | 1e-4 | 5/5 | 100.3 s | 5.300 | PASS |
| Qwen2.5-7B-Instruct | 2e-4 | 5/5 | 110.0 s | 4.722 | PASS |
| Qwen3-4B | 1e-4 | 5/5 | 67.23 s | 3.860 | PASS |
| Qwen3-4B | 2e-4 | 5/5 | 68.64 s | 3.856 | PASS |

- All four smoke tests completed and saved their LoRA adapters.
- No out-of-memory errors occurred in these tests.
- PyTorch checkpoint and CUDA stream warnings appeared but did not stop training.
- These short tests confirm basic training feasibility only; they do not establish model quality or the best learning rate.
- Gemma 3-4B tests remain blocked because Hugging Face access is awaiting approval.
- Full training and evaluation are pending.
## Qwen2.5-7B-Instruct QLoRA Fine-Tuning

**Date:** 9 October 2026  
**Contributor:** Kumodhi

### Objective
Fine-tune Qwen2.5-7B-Instruct using QLoRA and compare two learning rates on the held-out development dataset.

### Experimental Setup
- Base model: `Qwen/Qwen2.5-7B-Instruct`
- Fine-tuning method: QLoRA with 4-bit quantization
- Training dataset: `dev_train.jsonl` (1,296 questions)
- Epochs: 2
- Batch size: 2
- Gradient accumulation steps: 8
- LoRA rank: 16
- LoRA alpha: 32
- LoRA dropout: 0.05
- Evaluation dataset: `dev_heldout.jsonl` (555 questions)
- The held-out dataset was used for evaluation only, not training.

### Training Results

| Configuration | Learning Rate | Steps Completed | Training Loss | Status |
|---|---:|---:|---:|---|
| Qwen2.5-7B QLoRA | 1e-4 | 162/162 | 1.558 | Completed |
| Qwen2.5-7B QLoRA | 2e-4 | 162/162 | 1.490 | Completed |

Both training runs completed successfully, and both adapter directories exist.

### Held-Out Evaluation Results

| Configuration | Questions | Easy Accuracy | Macro Accuracy |
|---|---:|---:|---:|
| Qwen2.5-7B QLoRA, LR 1e-4 | 555 | 32.07% | 32.07% |
| Qwen2.5-7B QLoRA, LR 2e-4 | 555 | 34.23% | 34.23% |

The LR 2e-4 configuration performed better by 2.16 percentage points on the held-out evaluation.

**Important:** These results represent easy-question accuracy on `dev_heldout.jsonl`. They should not be directly compared with overall macro scores from `eval_all.jsonl`, which contains questions of different difficulty levels.

### Saved Artifacts
- `outputs/full_ft_qwen25_7b_qlora_lr1em4/adapter`
- `outputs/full_ft_qwen25_7b_qlora_lr2em4/adapter`
- `configs/full_ft_qwen25_7b_qlora_lr1em4.yaml`
- `configs/full_ft_qwen25_7b_qlora_lr2em4.yaml`
- `configs/eval_full_qwen25_7b_lr1em4.yaml`
- `configs/eval_full_qwen25_7b_lr2em4.yaml`
- `results/results.csv`

### Pending Tasks
- [x] Complete Qwen2.5-7B QLoRA training with LR 1e-4.
- [x] Complete Qwen2.5-7B QLoRA training with LR 2e-4.
- [x] Evaluate both adapters on 555 held-out questions.
- [x] Record evaluation metrics in `results/results.csv`.
- [ ] Check whether the two evaluation runs overwrote the same prediction file; save each run separately if needed.
- [ ] Correct the LR 2e-4 configuration-name mismatch in `results/results.csv`.
- [ ] Run and evaluate the planned Qwen3-4B fine-tuning experiments. Adapter directories were missing during the latest status check.
- [ ] Complete remaining planned experiments and compare models on consistent evaluation data.
- [ ] Confirm the team's adapter-sharing procedure. Do not commit adapter weights to Git if they are excluded by `.gitignore`.

### Conclusion
Both Qwen2.5-7B QLoRA training runs completed successfully. Among the two tested learning rates, LR 2e-4 achieved the higher held-out easy accuracy of 34.23%. Further experiments and consistent cross-model evaluation are needed before selecting the final model.
