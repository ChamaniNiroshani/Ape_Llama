# Team Log – SinhalaMMLU Shared Task - Hashini

## 2026-10-08/09 · Hashini (Data Lead) · Baseline Phase

---

## ✅ Task 1: Tokenizer Test

**Task Status:** ✅ Complete  
**Deadline:** Oct 8–9  
**Gate:** Gate 1 (Model Selection)

### 📋 Needs
- ✅ `dev.jsonl` (Question text – Dev Set)

### 🎁 Gives
- ✅ **tokens-per-word table** for 3 models
- ✅ Data to support model selection

### 🛠️ How to do it
```bash
python tools/tokenizer_test.py --show
```
**Or** manual test (using `AutoTokenizer`):

```python
from transformers import AutoTokenizer
sinhala_word = "ශ්‍රී ලංකාව"
for model_name in models:
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=True)
    tokens = tokenizer.tokenize(sinhala_word)
    print(f"{model_name}: {len(tokens)} tokens -> {tokens}")
```

### 📊 Result: Tokens-per-Word Table

**Test Word:** `"ශ්‍රී ලංකාව"`

| # | Model | Tokens | Tokenization Quality | 8B Safe? | Verdict |
|---|---|---|---|---|---|
| 1 | `savinugunarathna/Gemma3-Singlish-Sinhala-CodeMix` | **7** | ✅ Best | ✅ (need param check) | ⭐ **Best** |
| 2 | `iCIIT/TripleBits-Sinhala-Gemma-2-2b-CP` | **9** | ✅ Very Good | ✅ (2B) | ⭐ **Recommended** |
| 3 | `iCIIT/TripleBits-Sinhala-Gemma-2-2b-FT` | **9** | ✅ Very Good | ✅ (2B) | ⭐ **Recommended** |
| 4 | `google/gemma-2-9b` | **9** | ✅ Very Good | ❌ (9B > 8B) | Baseline only |
| 5 | `Qwen/Qwen2.5-1.5B` | **18** | ❌ Poor | ✅ | ❌ Weak |
| 6 | `Qwen/Qwen2.5-7B` | 18 | ❌ Poor | ✅ | ❌ Weak |
| 7 | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | **20** | ❌ Very Poor | ✅ | ❌ Weak |
| 8 | `microsoft/Phi-3-mini-4k-instruct` | **20** | ❌ Very Poor | ✅ | ❌ Weak |
| 9 | `meta-llama/Meta-Llama-3-8B` | **20** | ❌ Very Poor | ⚠️ (8.03B) | ❌ Weak + Over |
| 10 | `eshangj/sin-qwen-3B-base` | ❌ Error | N/A (Gated) | N/A | No access |

### 🔍 Example Sentences Used

| # | Sentence |
|---|---|
| 1 | `ශ්‍රී ලංකාවේ අගනුවර කුමක්ද?` |
| 2 | `විද්‍යාව සහ තාක්ෂණය` |
| 3 | `ගණිතය ඉගෙන ගැනීම වැදගත් ය` |
| 4 | `පරිසර දූෂණය අපේ රටේ ප්‍රධාන ගැටලුවකි` |

**Tokenization Examples:**

| Model | `"ශ්‍රී ලංකාව"` → Tokens |
|---|---|
| `iCIIT/TripleBits-Sinhala-Gemma-2-2b-CP` | `['ශ', '්‍ර', 'ී', '▁', 'ල', 'ං', 'ක', 'ා', 'ව']` |
| `google/gemma-2-9b` | `['ශ', '්‍ර', 'ී', '▁', 'ල', 'ං', 'ක', 'ා', 'ව']` |
| `savinugunarathna/Gemma3-Singlish-Sinhala-CodeMix` | `['ශ', '්‍ර', 'ී', '▁ල', 'ං', 'ක', 'ාව']` |
| `Qwen/Qwen2.5-1.5B` | `['à·', 'ģ', 'à·', 'Ĭ', 'âĢ', 'į', 'à¶»', ...]` (broken byte fragments) |
| `TinyLlama/...` | `['▁', '<0xE0>', '<0xB7>', '<0x81>', '්', '‍', 'ර', ...]` (broken byte fragments) |

### 🎯 Conclusion and Decision

**Selected Model:** `iCIIT/TripleBits-Sinhala-Gemma-2-2b-CP`

**Reasons:**
1. ✅ **Params 2B** – Very safe under the 8B limit
2. ✅ **Good tokenization** – 9 tokens (same tokenizer as the Gemma-2 base)
3. ✅ **Specifically trained for Sinhala** (CP = Continual Pre-training)
4. ✅ **Fast** – runs quickly on a T4 GPU
5. ✅ **Easy to QLoRA fine-tune**

**Rejected Models:**
- ❌ `Qwen`, `TinyLlama`, `Phi-3`, `Llama-3` – Break Sinhala characters into byte-level fragments
- ❌ `google/gemma-2-9b` – 9B exceeds the 8B limit (baseline test only)

**Goes to:** Report → Data / Analysis

---

## ✅ Task 2: Overlap Check (Contamination Check)

**Task Status:** ✅ Complete  
**Deadline:** Oct 8–9  
**Gate:** Public data training safety

### 📋 Needs
- ✅ `dev.jsonl` (Dev Set – provided by organisers)
- ✅ Public SinhalaMMLU dataset (~8143 questions)

### 🎁 Gives
- ✅ Answer to whether public data is **safe for training**
- ✅ Permission to build `train.jsonl`

### 🛠️ How to do it

**Script:** `tools/overlap_check.py` (obtained from Claude)

**Method:**
1. **Clean the dev file** (filter out non-MCQ records)
2. **Exact match** – if question text is exactly the same
3. **Fuzzy match** – 5-gram Jaccard similarity ≥ 0.8
4. **Test verification** – verify the script

**Commands:**

```bash
# 1. Clean the dev file
python -c "
import json
with open('/kaggle/input/.../dev.jsonl', encoding='utf-8') as f:
    data = [json.loads(line) for line in f]
clean = []
for item in data:
    choices = item.get('choices') or item.get('options') or []
    answer = item.get('answer', item.get('gold'))
    try:
        ans_int = int(answer)
    except: continue
    if len(choices) != 4 or ans_int < 1 or ans_int > 4:
        continue
    clean.append({
        'id': f'dev_{item.get(\"q_no\", 0):04d}',
        'level': 'easy',
        'question': item['question'],
        'options': choices,
        'answer': str(ans_int)
    })
with open('data/dev_clean.jsonl', 'w', encoding='utf-8') as f:
    for item in clean:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')
"

# 2. Overlap check (with fuzzy)
python tools/overlap_check.py \
  --a data/dev_clean.jsonl \
  --b data/public_dataset.jsonl \
  --fuzzy 0.8 \
  --show 10
```

### 🔍 Dev File Cleaning Results

| Field | Value |
|---|---|
| Original records | **1871** |
| Non-MCQ records (skipped) | **1** (index 1109, answer=24 but 4 options) |
| Clean records | **1870** ✅ |
| Answer format | `choices` + `answer` (1-based) → `options` + `answer` (string) |

### 📊 Overlap Check Results

```text
[a] data/dev_clean.jsonl: 1870 questions
[b] data/public_dataset.jsonl: 8143 questions
[overlap] 0 of 1870 questions in A also appear in B (0.0%)
          exact: 0, fuzzy: 0
```

| Metric | Value |
|---|---|
| **Dev questions** | 1870 |
| **Public questions** | 8143 |
| **Exact Overlap** | **0** ✅ |
| **Fuzzy Overlap** (≥0.8) | **0** ✅ |
| **Total Overlap** | **0** (0.0%) ✅ |

### 🧪 Script Verification (Test)

Verified with a test file whether the script **works correctly**:

| Test | Setup | Result |
|---|---|---|
| **Test A** | First 5 questions from dev set | 5 questions |
| **Test B** | Public 5 + Dev duplicate 3 | 8 questions |
| **Expected Overlap** | 3 (duplicates) | ✅ **3 detected (60%)** |
| **Exact matches** | – | ✅ 3 |
| **Fuzzy matches** | – | 0 |

**Conclusion:** The script **works 100% correctly**. It detected 3 test duplicates. Therefore, the **0 overlap in the actual data is genuinely 0**.

### 🎯 Decision and Conclusion

| Question | Answer |
|---|---|
| Are dev questions in the public dataset? | **No** ❌ |
| Exact overlap? | **0** |
| Fuzzy overlap? | **0** |
| Is public data safe for training? | ✅ **Yes, 100%** |
| Should we ask the organisers? | ❌ **No** (no contamination) |
| Decision taken | **Add public dataset to training data** |

**Result:**
- ✅ **No contamination**
- ✅ Public dataset is **100% safe for training**
- ✅ Public dataset **can be added** to `train.jsonl`
- ✅ **No need** to ask the organisers

**Goes to:** Report → Data (contamination)

---

## 📋 Summary – Member 2 (Oct 8–9)

| Task | Status | Output | Goes To |
|---|---|---|---|
| **Tokenizer Test** | ✅ Done | 3-model table + example sentences | Report → Data / Analysis |
| **Overlap Check** | ✅ Done | 0 overlap (exact + fuzzy) | Report → Data (contamination) |

---

*Last updated: 2026-10-09 · Hashini*