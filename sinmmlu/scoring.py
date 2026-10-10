"""Logit scoring: pick the option whose label ("1".."4") the model rates
most likely as its next token.

Why not let the model generate text?
  * always returns a valid answer (no parsing of free text)
  * deterministic: same scores every run, which the verification phase needs
  * one forward pass per question: much faster than generation

Multi-token label support:
  Some tokenizers (e.g. Gemma with Sinhala adapters) tokenize option labels
  like "1","2","3","4" as multiple tokens, or share the same first token.
  We compute the full conditional log-probability of every token in each label
  continuation and sum them (log-space).  This works for both single-token
  labels (Qwen-style) and multi-token/prefix-shared labels (Gemma-style).

Correctness invariant (causal LM):
  A causal LM produces logits[pos] that predict the token at position pos+1,
  conditioned on all preceding tokens (0..pos).

  For a full sequence [prompt_tokens..., continuation_tokens...]:
    logits[pos] predicts token at position pos+1.
    Therefore: continuation token at index j in the continuation
    is predicted by logits at position (prompt_len - 1 + j).

  Example: prompt=[10,20], continuation=[99,201]
    full_ids = [10, 20, 99, 201]
    logits[1] predicts token 99 (at index 2) → log P(99 | prompt)     = log_softmax(logits[1])[99]
    logits[2] predicts token 201 (at index 3) → log P(201 | prompt, 99) = log_softmax(logits[2])[201]
    Total: log_softmax(logits[1])[99] + log_softmax(logits[2])[201]
"""

from __future__ import annotations

import torch

from .prompts import build_messages, option_labels, render_prompt, select_fewshot


def _label_tokens(tokenizer, prompt: str, label: str) -> list[int]:
    """Token IDs that encode `label` when it follows `prompt`.

    Returns the *continuation* token IDs — everything after the prompt tokens
    in tokenizer(prompt + label).  Computed from the full string so
    tokenizers that merge characters across the boundary are handled
    correctly.
    """
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(prompt + label, add_special_tokens=False)["input_ids"]
    k = 0
    while k < len(p_ids) and k < len(f_ids) and p_ids[k] == f_ids[k]:
        k += 1
    if k < len(p_ids) or k >= len(f_ids):
        # Boundary merged into the prompt's last token: fall back to the
        # label tokenised alone.
        return tokenizer(label, add_special_tokens=False)["input_ids"]
    return f_ids[k:]


def _rotations(n: int, count: int) -> list[int]:
    count = max(1, min(count, n))
    return [round(i * n / count) % n for i in range(count)]


class Scorer:
    def __init__(self, model, tokenizer, cfg: dict, fewshot_pool: list[dict] | None = None):
        self.model = model
        self.tok = tokenizer
        self.cfg = cfg
        self.pool = fewshot_pool or []
        # Cache: (prompt_tail, prefix, n) -> label_seqs
        # label_seqs[i] = list of token IDs for option label i (the continuation)
        self._cache: dict[tuple, list[list[int]]] = {}
        self.device = next(model.parameters()).device

    def _label_sequences(self, prompt: str, prefix: str, n: int) -> list[list[int]]:
        key = (prompt[-64:], prefix, n)
        if key not in self._cache:
            self._cache[key] = [
                _label_tokens(self.tok, prompt, prefix + l) for l in option_labels(n)
            ]
        return self._cache[key]

    def _build(self, record: dict, shift: int) -> tuple[str, list[list[int]]]:
        p = self.cfg["prompt"]
        n = len(record["options"])
        options = record["options"][shift:] + record["options"][:shift]
        fewshot = select_fewshot(record, self.pool, p["fewshot_k"])
        msgs = build_messages(record, p["template"], fewshot, options)
        text, prefix = render_prompt(self.tok, msgs, p["use_chat_template"], p["chat_template_kwargs"])
        return text, self._label_sequences(text, prefix, n)

    @torch.no_grad()
    def _logprobs(self, batch_jobs: list[dict]) -> list[torch.Tensor]:
        """Compute per-option log-probabilities for a batch.

        Causal-shift-correct algorithm:
          For each (prompt, continuation) pair:
            1. Tokenize the prompt → prompt_ids (length = prompt_len)
            2. Reserve max_length for [prompt | continuation] so continuations are never truncated:
               allowed_prompt_len = max_length - max_cont_len
               Left-truncate prompt_ids to allowed_prompt_len if needed.
            3. Build full_ids = prompt_ids + continuation_ids   (integer lists, no decode/re-encode)
            4. Run model ONCE on [prompt | continuation] with right-padding.
            5. Extract logits at position (allowed_prompt_len - 1 + j) for continuation token j.
               All items share the same extraction offset because right-padding aligns
               all sequences by their end.
            6. Sum across all continuation tokens.

        Truncation:
          If prompt + max_cont_len > max_length → RuntimeError.
          If prompt itself is longer than allowed_prompt_len → left-truncate prompt
          (keep the tail, drop the head).  The answer portion of the prompt is
          always at the end, so this is safe.

        Returns: list of 1-D tensors (one per job), each shape (n_options,).
        """
        max_len = self.cfg["inference"]["max_length"]

        # ── Collect all continuation sequences ──
        all_cont_seqs: list[list[int]] = []
        for job in batch_jobs:
            for cont_seq in job["label_seqs"]:
                all_cont_seqs.append(cont_seq)

        max_cont_len = max((len(c) for c in all_cont_seqs), default=0)

        # ── Reserve continuation space: prompt may use at most (max_len - max_cont_len) tokens ──
        allowed_prompt_len = max_len - max_cont_len
        if allowed_prompt_len < 1:
            raise RuntimeError(
                f"max_length={max_len} is too short for the longest continuation "
                f"({max_cont_len} tokens); need at least {max_cont_len + 1}"
            )

        # ── Build padded batch (integers only — no decode/re-encode) ──
        pad_id = self.tok.pad_token_id
        if pad_id is None:
            pad_id = 0

        n_items = len(all_cont_seqs)
        padded_len = allowed_prompt_len + max_cont_len

        input_ids = torch.full((n_items, padded_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((n_items, padded_len), dtype=torch.long)

        all_eff_prompt_lens: list[int] = []
        flat_idx = 0
        for job in batch_jobs:
            prompt_ids = self.tok(job["prompt_text"], add_special_tokens=False)["input_ids"]
            orig_prompt_len = len(prompt_ids)
            eff_prompt_len = min(orig_prompt_len, allowed_prompt_len)
            # Left-truncate: keep the last eff_prompt_len tokens (question + answer tail)
            truncated_prompt_ids = prompt_ids[-eff_prompt_len:] if eff_prompt_len > 0 else []

            for cont_seq in job["label_seqs"]:
                full_ids = truncated_prompt_ids + cont_seq
                seq_len = len(full_ids)
                input_ids[flat_idx, :seq_len] = torch.tensor(full_ids, dtype=torch.long)
                attention_mask[flat_idx, :seq_len] = 1
                all_eff_prompt_lens.append(eff_prompt_len)
                flat_idx += 1

        enc = {
            "input_ids": input_ids.to(self.device),
            "attention_mask": attention_mask.to(self.device),
        }
        all_logits = self.model(**enc).logits.float()  # (batch, padded_seq, vocab)

        # ── Extract log-probabilities ──
        # Causal invariant: logits[pos] predicts the token at position pos+1.
        #
        # Real tokens occupy the LEFT portion of each padded row:
        #   [prompt_0 ... prompt_{L-1} | continuation_0 ... continuation_{K-1} | PAD ... PAD]
        #   position 0                         position L-1                position L
        #
        # For continuation token j (0-indexed) at effective prompt length L:
        #   logits at position (L - 1 + j) predicts continuation token j.
        #
        #   Example: eff_prompt_len=2, continuation=[99,201], padded_len≥4
        #     full_ids = [10, 20, 99, 201]
        #     logits[1] predicts token at index 2 = 99  → log P(99 | prompt)
        #     logits[2] predicts token at index 3 = 201  → log P(201 | prompt, 99)
        #
        flat_scores: list[torch.Tensor] = []
        for item_idx, (logits, cont_seq) in enumerate(zip(all_logits, all_cont_seqs)):
            eff_prompt_len = all_eff_prompt_lens[item_idx]
            total_lp = torch.tensor(0.0)
            for j, tid in enumerate(cont_seq):
                pos = eff_prompt_len - 1 + j
                lp_j = torch.log_softmax(logits[pos], dim=-1)[tid].cpu()
                total_lp = total_lp + lp_j
            flat_scores.append(total_lp)

        # ── Group by job ──
        results: list[torch.Tensor] = []
        offset = 0
        for job in batch_jobs:
            n_opt = len(job["label_seqs"])
            results.append(torch.stack(flat_scores[offset : offset + n_opt]))
            offset += n_opt

        return results

    def score(self, records: list[dict], progress: bool = True) -> list[list[float]]:
        """Return per-option log-probabilities for every record (original order)."""
        n_perm = self.cfg["inference"]["permutations"]
        bs = self.cfg["inference"]["batch_size"]

        # Collect all scoring jobs (one per (record, shift) pair)
        all_jobs: list[dict] = []
        job_record_index: list[int] = []
        job_shift: list[int] = []

        for i, r in enumerate(records):
            for shift in _rotations(len(r["options"]), n_perm):
                text, seqs = self._build(r, shift)
                all_jobs.append({"prompt_text": text, "label_seqs": seqs})
                job_record_index.append(i)
                job_shift.append(shift)

        totals = [torch.zeros(len(r["options"])) for r in records]
        counts = [0] * len(records)

        iterator = list(range(0, len(all_jobs), bs))
        if progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(iterator, desc="scoring", unit="batch")
            except ImportError:
                pass

        for start in iterator:
            batch_jobs = all_jobs[start : start + bs]
            batch_lps = self._logprobs(batch_jobs)

            for job_lp, ji, shift in zip(
                batch_lps,
                job_record_index[start : start + bs],
                job_shift[start : start + bs],
            ):
                n = len(job_lp)
                original = torch.empty(n)
                for j in range(n):
                    original[(j + shift) % n] = job_lp[j]
                totals[ji] += original
                counts[ji] += 1

        return [(t / c).tolist() for t, c in zip(totals, counts)]

    def predict(self, records: list[dict], progress: bool = True) -> list[int]:
        """0-based predicted option index for every record."""
        scores = self.score(records, progress)
        return [max(range(len(s)), key=lambda j: s[j]) for s in scores]
