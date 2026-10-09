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
