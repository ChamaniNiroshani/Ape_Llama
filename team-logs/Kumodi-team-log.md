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
