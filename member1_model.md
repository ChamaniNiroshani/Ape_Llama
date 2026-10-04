# Member 1 — Model Candidates

| Model | Params | Release date | Licence | Paper score | 8B OK? |
|---|---|---|---|---|---|
| Qwen/Qwen2.5-7B-Instruct | 7.616B | Sept 2024 | Apache 2.0 | 27.23% (Qwen2.5-7B-chat) | ✅ OK |
| Qwen/Qwen3-4B | 4.022B | Apr 2025 | Apache 2.0 | not in paper | ✅ OK |
| google/gemma-3-4b-it | 4.300B | Mar 12, 2025 | Gemma Licence (gated) | not in paper | ✅ OK |
| meta-llama/Llama-3.2-3B-Instruct | 3.213B | Sept 25, 2024 | Llama 3.2 Community (gated) | 22.14% (LLaMA-3.2-3B-chat) | ✅ OK |

## Notes

- All four pass the ≤8B rule and pre-Oct 2026 cutoff.
- Qwen models = Apache 2.0, no gating.
- Paper baseline for our class: Qwen2.5-7B-chat 27.23%, Llama-3.2-3B-chat 22.14%.
- Recommend Qwen2.5-7B-Instruct as first baseline (config `configs/qwen25_7b_si.yaml` exists).
- Laptop smoke test passed.