# data/

Nothing in this folder is committed except `sample/`. The shared task's dev and test data may not be redistributed,
so obtain them from the organisers and place them here.

| File | Description |
|---|---|
| `dev.jsonl` | official dev set (with answers) |
| `dev_train.jsonl`, `dev_heldout.jsonl` | train / held-out split of the dev set (`python tools/split_dev.py --dev data/dev.jsonl`) |
| `test/` | the official test questions (no answers), organised as `easy/`, `medium/`, `hard/` folders |
| `sample/` | a few made-up questions for testing the code |

Rules followed in this project:
- Use the training split for few-shot examples and fine-tuning, and the held-out split only for measuring scores.
- Never publish the test set, and never use test questions to design prompts or training data.

Expected format (one JSON object per line). `sinmmlu/data.py` also accepts `choices`, `label` and `option1..4`.

```json
{"id": "dev_0001", "level": "easy", "question": "...", "options": ["...", "...", "...", "..."], "answer": "2"}
```
