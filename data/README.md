# data/

Nothing in this folder is committed except `sample/` (see `.gitignore`).

| File | What | Where it comes from |
|---|---|---|
| `dev.jsonl` | official dev set (with answers) | Oct 5 launch workshop |
| `dev_train.jsonl` / `dev_heldout.jsonl` | our split of the dev set | `python tools/split_dev.py --dev data/dev.jsonl` |
| `train.jsonl` | our fine-tuning data (+ dev_train) | collected by the data member |
| `test.jsonl` | hidden test set (no answers) | Oct 12, test phase |
| `sample/` | 9 made-up questions for testing the code | written by us |

Rules:
- Use `dev_train` for few-shot and training, `dev_heldout` ONLY for measuring scores.
- Never put the test set anywhere public (GitHub, Drive links, Kaggle public datasets).
- Never look at test questions to design prompts or training data.

Expected format (one JSON object per line). `data.py` also accepts `choices`,
`label`, `option1..4` and similar names - adjust it if the official format differs.

```json
{"id": "dev_0001", "level": "easy", "question": "...", "options": ["...", "...", "...", "..."], "answer": "2"}
```
