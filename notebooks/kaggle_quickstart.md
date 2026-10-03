# Kaggle quick start

Write code on your laptop, push to GitHub, and **run** it on a Kaggle GPU.
Create a new Kaggle notebook and paste each block into its own cell.

**Settings (right panel):** Accelerator → GPU T4 x2 · Internet → On (needed to
download models; inference itself uses no internet).

**Secrets (Add-ons → Secrets):** add `GITHUB_TOKEN` (a GitHub personal access
token with repo read access) and `HF_TOKEN` (Hugging Face read token).

**Data:** upload `dev.jsonl` / `test.jsonl` as a **private** Kaggle dataset, then
"Add Input". It appears under `/kaggle/input/<dataset-name>/`.

### Cell 1: get the code

```python
from kaggle_secrets import UserSecretsClient
s = UserSecretsClient()
import os
os.environ["HF_TOKEN"] = s.get_secret("HF_TOKEN")
gh = s.get_secret("GITHUB_TOKEN")
!git clone https://{gh}@github.com/<team>/Ape_Llama.git
%cd Ape_Llama
!pip install -q -r requirements.txt
```

### Cell 2: bring in the data

```python
!mkdir -p data && cp /kaggle/input/<dataset-name>/*.jsonl data/
!python tools/split_dev.py --dev data/dev.jsonl
```

### Cell 3: check the pipeline (tiny model, ~2 min)

```python
!python predict.py --config configs/smoke_test.yaml --input data/sample/sample_dev.jsonl --evaluate
```

### Cell 4: a real baseline

```python
!python predict.py --config configs/qwen25_7b_si.yaml --input data/dev_heldout.jsonl --evaluate --who <your-name>
```

### Cell 5: save the results log back to GitHub

```python
!git config user.email "<you>@example.com" && git config user.name "<your-name>"
!git pull --rebase && git add results/results.csv && git commit -m "baseline: qwen25_7b_si" && git push
```

Kaggle deletes everything when the session ends: push results and upload
adapters (to the team Hugging Face org) before closing.
