# Ape_Llama · Sinhala MMLU Shared Task (ICTer 2026)

Sinhala බහුවරණ ප්‍රශ්න වලට ≤ 8B open-weight model එකකින් පිළිතුරු දෙන system එක.

> **අලුතින් එන අය මෙතනින් පටන් ගන්න.** පහළ තියෙන **Team guide** එකේ
> පියවර 1 සිට 7 දක්වා පිළිවෙළට කරන්න, ඊට පස්සේ තමන්ගේ member කොටස කරන්න.
> Error එකක් ආවොත් **"පොදු errors"** කොටස බලන්න. ඒකෙන් විසඳුනේ නැත්නම්
> error එක සම්පූර්ණයෙන්ම copy කරලා team group එකට දාන්න.

---

# Team guide (පියවරෙන් පියවර)

## A. හැමෝම කළ යුතු setup එක (එක වරයි, පැය 1ක් විතර)

### පියවර 1: Software install කරන්න

| Software | Download | සටහන |
|---|---|---|
| **Python 3.11** | python.org/downloads | Install කරද්දී පළවෙනි screen එකේ **"Add python.exe to PATH"** tick කරන්න. මේක අමතක වුණොත් `python` command එක වැඩ කරන්නේ නැහැ |
| **Git** | git-scm.com | Default settings වලින්ම install කරන්න |
| **VS Code** | code.visualstudio.com | Code කියවන්න සහ edit කරන්න. Install කළාට පස්සේ "Python" extension එකත් දාන්න |

Install වුණාද බලන්න **PowerShell** එකක් open කරලා (Start → "PowerShell"):

```powershell
python --version     # Python 3.11.x කියලා පෙන්නන්න ඕනේ
git --version        # git version 2.x කියලා පෙන්නන්න ඕනේ
```

### පියවර 2: Accounts හදන්න

1. **GitHub** (github.com): account එකක් හදලා username එක Chamani ට යවන්න. එයා repo එකට invite කරයි. Invite email එකේ **Accept** click කරන්න.
2. **Hugging Face** (huggingface.co): account එකක් හදන්න. ඊට පස්සේ:
   - Settings → **Access Tokens** → **Create new token** → Type: **Read** → token එක copy කරලා ආරක්ෂිත තැනක තියාගන්න. මේක කාටවත් දෙන්න හෝ GitHub එකට දාන්න එපා.
   - [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it) page එකට ගිහින් **"Agree and access repository"** click කරන්න.
3. **Kaggle** (kaggle.com): account එකක් හදලා Settings → **Phone verification** කරන්න. Verify කළාම විතරයි GPU ලැබෙන්නේ.

### පියවර 3: Repo එක ඔයාගේ computer එකට ගන්න (clone)

PowerShell එකේ, project තියාගන්න ඕන folder එකට ගිහින්:

```powershell
cd D:\                                   # ඕනම folder එකක්
git clone https://github.com/<team-username>/Ape_Llama.git
cd Ape_Llama
```

(`<team-username>` වෙනුවට repo එක හදපු කෙනාගේ GitHub username එක දාන්න.)

### පියවර 4: Python environment එක හදලා libraries install කරන්න

`Ape_Llama` folder එක ඇතුළේ ඉඳන්:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

දැන් line එකේ මුලට `(.venv)` කියලා පේන්න ඕනේ. ඊට පස්සේ:

```powershell
pip install torch
pip install -r requirements.txt
```

මේකට විනාඩි 5–10ක් යනවා. `bitsandbytes` error එකක් ආවොත් ඒක ගණන් ගන්න එපා. ඒක ඕනේ Kaggle එකේ විතරයි.

**වැදගත්:** අලුත් PowerShell window එකක් open කරන හැම වෙලාවකම, වැඩ පටන් ගන්න කලින් `.venv\Scripts\activate` ආයේ run කරන්න.

### පියවර 5: Code එක වැඩද බලන්න

```powershell
python -m pytest -q
```

අන්තිමට **`9 passed`** කියලා පේනවා නම් හරි.

### පියවර 6: Hugging Face එකට login වෙන්න

```powershell
hf auth login
```

පියවර 2 දී copy කරගත්ත token එක paste කරලා Enter කරන්න. (Paste කරද්දී කිසිම දෙයක් screen එකේ පේන්නේ නැහැ, ඒක සාමාන්‍යයි.) "Add token as git credential?" කියලා ඇහුවොත් **n** දෙන්න.

Model ගොඩක් ලොකු නිසා C drive එක පිරෙන්න පුළුවන්. ඒ නිසා model cache එක D drive එකට දාන්න:

```powershell
setx HF_HOME "D:\hf_cache"
```

(මේක එක වරයි. ඊට පස්සේ PowerShell එක වහලා ආයේ open කරන්න.)

### පියවර 7: Laptop එකේ පුංචි test එකක්

```powershell
python predict.py --config configs/smoke_test.yaml --input data/sample/sample_dev.jsonl --evaluate --limit 3
```

පළවෙනි වතාවේ 0.5B model එක (~1GB) download වෙනවා. ඊට පස්සේ `[model] ... OK` සහ `MACRO ...%` කියලා පේනවා නම් **setup එක සම්පූර්ණයි** ✅. ලකුණු ගණන ගැන හිතන්න එපා, මේකෙන් බලන්නේ code එක run වෙනවාද කියලා විතරයි. GPU නැති laptop එකක මේකට විනාඩි කිහිපයක් යන්න පුළුවන්.

---

## B. එක් එක් member ගේ වැඩ (ඔක්. 4 meeting එකට කලින්)

ලොකු models (4B–7B) laptop එකේ run කරන්න බැහැ. ඒවා run කරන්නේ **Kaggle** එකේ. Kaggle notebook එකක් හදන විදිය `notebooks/kaggle_quickstart.md` එකේ තියෙනවා.

### Member 1: Models (laptop එකේම කරන්න පුළුවන්)

1. Models වල parameter ගණන බලන්න (download වෙන්නේ නැහැ, තත්පර කිහිපයයි):
   ```powershell
   python tools/count_params.py Qwen/Qwen2.5-7B-Instruct Qwen/Qwen3-4B google/gemma-3-4b-it meta-llama/Llama-3.2-3B-Instruct
   ```
   `OK` කියලා පේන ඒවා විතරයි අපිට පාවිච්චි කරන්න පුළුවන්. (Llama වලටත් Gemma වගේම HF page එකේ licence එක accept කරන්න ඕනේ.)
2. එක් එක් model එකේ Hugging Face page එකෙන් **release date** එක (2026 ඔක්. 1 ට කලින්ද) සහ licence එක බලන්න.
3. [SinhalaMMLU paper](https://aclanthology.org/2025.emnlp-main.1673/) එකේ results table එක බලලා, සිංහලට හොඳම ලකුණු ගත්ත models මොනවාද කියලා සටහන් කරන්න.
4. **Meeting එකට:** මේ වගේ table එකක් ගේන්න:

   | Model | Params | Release date | Licence | Paper එකේ ලකුණු | 8B OK? |
   |---|---|---|---|---|---|

### Member 2: Data (laptop එකේම කරන්න පුළුවන්)

1. Tokenizers සිංහල කොච්චර හොඳට කඩනවාද බලන්න:
   ```powershell
   python tools/tokenizer_test.py Qwen/Qwen2.5-7B-Instruct Qwen/Qwen3-4B google/gemma-3-4b-it --show
   ```
   **tokens/word අඩු** model එක සිංහලට හොඳ විය හැකියි.
2. Training වලට පාවිච්චි කරන්න පුළුවන් **public** සිංහල data හොයන්න: Hugging Face datasets ("Sinhala" හෝ "si" කියලා search කරන්න), සිංහල Wikipedia, O/L සහ A/L past papers, MCQ collections.
3. **Meeting එකට:** මේ වගේ table එකක් ගේන්න:

   | Source | Link | Size | Format | ඇත්තටම public ද? | MCQ ද / text ද? |
   |---|---|---|---|---|---|

### Member 3: Fine-tuning (Kaggle)

1. `train.py` සහ `configs/train_qlora_qwen25_7b.yaml` files දෙක VS Code එකෙන් කියවලා comments තේරුම් ගන්න.
2. Kaggle notebook එකක් හදලා (`notebooks/kaggle_quickstart.md` එකේ Cell 1 විතරක් run කරන්න), පුංචි training test එක run කරන්න:
   ```python
   !python train.py --config configs/smoke_train.yaml
   ```
   `[save] adapter -> ...` සහ `MACRO ...%` පේනවා නම් training වැඩ.
3. Kaggle එකේ දකුණු පැත්තේ GPU memory කොච්චර ගියාද බලන්න.
4. **Meeting එකට:** Training වැඩ කළාද, කොච්චර වෙලා ගියාද, GPU memory කීයද, errors මොනවාද.

### Member 4: Pipeline + Kaggle setup (DevOps)

1. `notebooks/kaggle_quickstart.md` එකේ Cell 1–3 run කරලා smoke test එක Kaggle GPU එකේ වැඩද බලන්න.
2. ලොකු model එක sample data එක්ක run කරන්න:
   ```python
   !python predict.py --config configs/qwen25_7b_si.yaml --input data/sample/sample_dev.jsonl --evaluate
   ```
   Download එකයි run එකයි කොච්චර වෙලා ගියාද සටහන් කරන්න.
3. Shared task registration එක සහ corresponding member ගේ Codabench account එක සම්පූර්ණද කියලා බලන්න.
4. **Meeting එකට:** 7B model එක Kaggle එකේ run වෙනවාද, කොච්චර වෙලා යනවාද, team එකට ඕන කරන Kaggle notebook එක share කරන්න.

---

## C. දිනපතා වැඩ කරන විදිය (Git)

**වැඩ පටන් ගන්න කලින්**, අනිත් අයගේ අලුත් වෙනස්කම් ගන්න:

```powershell
git pull
```

**Experiment එකක් ඉවර කළාට පස්සේ**, ඔයාගේ ලකුණු team එකට share කරන්න:

```powershell
git add results/results.csv
git commit -m "baseline: qwen25_7b_si (ඔයාගේ නම)"
git push
```

**කවදාවත් කරන්න එපා:**
- `data/dev.jsonl`, `data/test.jsonl` වගේ competition files GitHub එකට දාන එක (`.gitignore` එකෙන් මේක වළක්වනවා, ඒත් ඒක මකන්න එපා)
- Hugging Face token එක code එකේ ලියන එක
- `git push --force`

---

## D. පොදු errors සහ විසඳුම්

| Error එක | හේතුව | විසඳුම |
|---|---|---|
| `'python' is not recognized` | Python install කරද්දී PATH tick කළේ නැහැ | Python uninstall කරලා ආයේ install කරන්න, "Add to PATH" tick කරලා |
| `No module named 'transformers'` (හෝ වෙනත් module) | `.venv` activate කරලා නැහැ | `.venv\Scripts\activate` run කරන්න |
| `running scripts is disabled on this system` | Windows security setting | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` run කරලා `Y` දෙන්න |
| `401` / `GatedRepoError` / `Access to model ... is restricted` | Token නැහැ, නැත්නම් licence accept කරලා නැහැ | පියවර 2 සහ 6 ආයේ කරන්න |
| `CUDA out of memory` | GPU memory මදි | Config එකේ `batch_size` අඩු කරන්න (4 → 2 → 1) |
| Kaggle එකේ GPU option එක නැහැ | Phone verify කරලා නැහැ | Kaggle Settings → Phone verification |
| `git push` → `rejected` | අනිත් කෙනෙක් කලින් push කරලා | `git pull --rebase` කරලා ආයේ `git push` |
| `No space left on device` | Disk එක පිරිලා | `HF_HOME` D drive එකට දාන්න (පියවර 6) |

මේකෙන් විසඳුනේ නැත්නම්, error එකේ **සම්පූර්ණ text එකම** copy කරලා team group එකට දාන්න. Screenshot එකකට වඩා text එක හොඳයි.

---

# Technical reference

## Repo structure

```text
Ape_Llama/
├── predict.py              # questions -> predictions.jsonl (+ scores if gold exists)
├── evaluate.py             # predictions vs gold -> Easy/Medium/Hard/Macro
├── train.py                # LoRA / QLoRA fine-tuning
├── run.sh                  # ONE command for the final run: config + test file -> predictions.zip
├── configs/                # one YAML = one experiment (change configs, not code)
├── sinmmlu/                # shared library code
│   ├── data.py             #   reads dev/test files (fix field names here if the format differs)
│   ├── prompts.py          #   prompt templates (used by BOTH predict and train)
│   ├── scoring.py          #   logit scoring: picks the most likely "1".."4"
│   ├── modeling.py         #   model loading, determinism, parameter count
│   ├── metrics.py          #   official metric (macro average)
│   └── runinfo.py          #   logs every scored run to results/results.csv
├── tools/
│   ├── count_params.py     # 8B check without downloading weights
│   ├── tokenizer_test.py   # how well a tokenizer handles Sinhala
│   ├── split_dev.py        # dev -> dev_train + dev_heldout
│   └── make_submission.py  # validate + zip for Codabench
├── data/                   # NOT committed (except sample/). See data/README.md
├── results/results.csv     # team experiment log (committed)
├── tests/                  # python -m pytest -q
├── notebooks/kaggle_quickstart.md
└── MANIFEST.md             # fill in for the final submission
```

## Setup

Models are **not installed separately**: the first `predict.py` run downloads
the model in the config (`model.name_or_path`) from Hugging Face and caches it.

1. **Hugging Face token (once):** huggingface.co → Settings → Access Tokens →
   new token, type *Read*.
2. **Gated models** (Gemma, Llama): open the model page and click
   *Agree and access*. Qwen models are not gated.
3. **Where to run:** a laptop without a GPU can run the tools, the tests and the
   0.5B smoke test (slow on CPU). Real 4B–7B models need a 16GB GPU, so use Kaggle
   (`notebooks/kaggle_quickstart.md`). A 7B model is a ~15GB download.

**Windows (PowerShell, in this folder):**

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch
pip install -r requirements.txt   # if bitsandbytes fails on Windows, skip it: only needed for 4-bit on GPU
hf auth login                     # paste your token
$env:HF_HOME="D:\hf_cache"        # optional: keep the model cache off drive C:
```

`run.sh` needs bash. On Windows use `python predict.py ... --zip` directly
(same command run.sh runs).

**Kaggle:** add `HF_TOKEN` under Add-ons → Secrets; Cell 1 of the quick-start
guide loads it, so no login is needed. Kaggle clears the cache when the session
ends, so models download again in each new session.

**Did it work?** The output shows the model size and the 8B check, then the scores:

```text
[model] Qwen/Qwen2.5-7B-Instruct : 7,615,616,512 params (7.616B) -> OK
MACRO    ...%
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                                        # code checks, no GPU
python tools/count_params.py Qwen/Qwen2.5-7B-Instruct      # 8B check, no GPU
python tools/tokenizer_test.py Qwen/Qwen2.5-7B-Instruct google/gemma-3-4b-it   # no GPU

# GPU (Kaggle): does the whole pipeline run?
python predict.py --config configs/smoke_test.yaml --input data/sample/sample_dev.jsonl --evaluate
```

## Workflow

| When | Command |
|---|---|
| Oct 5: dev set arrives | `python tools/split_dev.py --dev data/dev.jsonl` (check `answer` is 1-based; set `data.answer_base` in configs) |
| Baseline (each model) | `python predict.py --config configs/qwen25_7b_si.yaml --input data/dev_heldout.jsonl --evaluate --who <name>` |
| Prompt experiment | copy a config, change ONE thing, run the same command |
| Fine-tuning | `python train.py --config configs/train_qlora_qwen25_7b.yaml --who <name>` |
| Test phase (Oct 12+) | `bash run.sh configs/<best>.yaml data/test.jsonl` → upload `outputs/<best>/predictions.zip` |

Every `--evaluate` run adds a row to `results/results.csv` (who, config, scores, git commit).
Commit that file so the whole team sees which system is best. It also becomes the
ablation table in the report.

## Why it is built this way

- **Logit scoring, not text generation.** The model's next-token probabilities for
  "1".."4" are compared. Always a valid answer, one forward pass per question, and
  the same output on every run, which the verification phase requires.
- **Configs, not code edits.** A leaderboard submission is reproducible from
  `git commit + config file`. Tag each submission: `git tag sub-1012-a`.
- **One prompt builder.** `train.py` and `predict.py` share `sinmmlu/prompts.py`,
  so the fine-tuned model sees exactly the prompt it was trained on.
- **Held-out split.** Scores are measured only on data the system never saw.
- **`permutations`** (config) scores each question with the options in several
  rotated orders and averages, which reduces a model's bias towards one option
  number. Try 1 vs 4 on dev; it costs N× the time.

## Rules this code helps enforce

- `count_params.py` + the `[model] ... OK / OVER` line → 8B limit (base + LoRA; quantisation doesn't reduce the count)
- `predict.py` refuses few-shot examples from the file being predicted
- `.gitignore` keeps dev/test data out of git; keep the repo **private**
- No retrieval, no internet at inference: the system only uses model weights + the question
