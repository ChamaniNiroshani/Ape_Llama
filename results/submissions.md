# Codabench test-phase submissions

One row per submission (max 3 per day, Oct 12–27). Scores are from Codabench (Logs -> Scoring output).
The leaderboard ranks by macro = (E + M + H) / 3. The last submission on Oct 27 must be our best system.

Test set: 2,146 questions (easy 578 / medium 1,105 / hard 463).

| Date | # | Config | Adapter (HF) | Kaggle version | Commit | Easy | Medium | Hard | **Macro** | On leaderboard | Note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-10-12 | 1 | `final` | `ft_gemma3_4b_mix_all` | test #1 final | f64a4b2 | 39.62 (229/578) | 34.66 (383/1105) | 37.15 (172/463) | **37.14** | yes | Gate 2 system. Codabench id 979689 |
| 2026-10-12 | 2 | `final_v2` | `ft_gemma3_4b_mix_all_v2` |  |  |  |  |  |  |  | + O/L–A/L past papers |
| 2026-10-12 | 3 | `final_perm4` | `ft_gemma3_4b_mix_all` |  |  |  |  |  |  |  | 4 option orders averaged |

## Local eval (eval_v2, predict.py) vs test

How well our local eval predicts the test score (same system = `final`):

| Level | Local (eval_v2) | Test | Trust |
|---|---|---|---|
| Easy | 40.18 (dev_heldout 555) | 39.62 | good |
| Medium | 35.33 (olal_heldout 150) | 34.66 | good (small set: 1 question = 0.67) |
| Hard | 66.00 (olal_heldout 150) | 37.15 | **not reliable** (local hard is much easier than test hard) |

Local eval_v2 (predict.py), Oct 12:

| System | Easy | Medium | Hard | Macro | Run by |
|---|---|---|---|---|---|
| final (mix_all) | 40.18 | 35.33 | 66.00 | 47.17 | Hashini |
| v2 | 39.28 | 36.67 | 76.67 | 50.87 | Hashini |
| v2 perm4 | 39.28 | 34.67 | 78.00 | 50.65 | Hashini |

## Experiment history before the test phase (Oct 9–11)

Full rows: `results/results.csv`. Note: eval_all Medium/Hard are mostly AI-generated questions and turned out much easier than the real test (eval_all Hard ~91 vs test Hard 37), so compare those columns only with each other.

**1. Base model choice (zero-shot, eval_all 955)**

| Model | Run by | Easy | Medium | Hard | Macro | Decision |
|---|---|---|---|---|---|---|
| Gemma-3-4B-it | Chamani | 37.12 | 64.00 | 81.50 | **60.87** | chosen |
| Qwen3-4B | Tharushi | 30.09 | 56.50 | 65.50 | 50.70 | |
| Qwen2.5-7B-Instruct | Chamani | 23.60 | 39.50 | 63.00 | 42.03 | |
| Qwen2.5-7B QLoRA (fine-tuned, dev_heldout Easy) | Kumodi | 34.23 | – | – | – | below fine-tuned Gemma (40.18) |

**2. Training data mix (Gemma QLoRA, 1 epoch, eval_all)**

| Adapter | Training data | Run by | Easy | Medium | Hard | Macro | Decision |
|---|---|---|---|---|---|---|---|
| mix_devtrain | dev_train only (1,296) | Chamani | 40.00 | 66.00 | 81.50 | 62.50 | |
| mix_easy | dev_train + public easy | Hashini | 38.38 | 79.00 | 88.50 | 68.63 | |
| **mix_all** | dev_train + all public (8,999) | Tharushi | 38.20 | 81.00 | 91.00 | **70.07** | chosen (final) |

**3. Training settings**

| Test | Run by | Result | Decision |
|---|---|---|---|
| Learning rate (1e-4 vs 2e-4) | Kumodi | 1e-4 ≈ 2e-4 (same setup can move ~1.5) | keep LR 2e-4 |
| LoRA rank r32 vs r16 | Kumodi | r32 macro 69.57 vs r16 70.07 | keep r16 |

**4. Prompt / inference (mix_all adapter, dev_heldout Easy 555, predict.py)**

| Setting | Run by | Easy | Decision |
|---|---|---|---|
| si_basic, 0-shot (base) | Tharushi / Hashini | 40.18 | final (rehearsal identical 3 times) |
| perm4 (4 option orders) | Tharushi | 41.44 | +1.26 < +2 rule; tested on test as submission |
| few-shot 3 | Tharushi | 39.64 | no |
| si_teacher prompt | Tharushi | 38.02 | no |

**5. v2 data (Oct 11): + O/L–A/L past papers (12,367 rows)**: training eval on eval_v2 = 39.28 / 37.33 / 77.33 (Chamani). Compared with final on eval_v2 in the table above.
