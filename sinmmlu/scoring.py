"""Logit scoring: pick the option whose label ("1".."4") the model rates
most likely as its next token.

Why not let the model generate text?
  * always returns a valid answer (no parsing of free text)
  * deterministic: same scores every run, which the verification phase needs
  * one forward pass per question: much faster than generation

Multi-token label support:
  Some tokenizers (e.g. Gemma with Sinhala adapters) tokenize option labels
  like "1","2","3","4" as multiple tokens, or share the same first token.
  Rather than assuming each label maps to a single next-token id, we compute
  the full conditional log-probability of every token in each label
  continuation and sum them (log-space).  This works for both single-token
  labels (Qwen-style) and multi-token/prefix-shared labels (Gemma-style).
"""

from __future__ import annotations

import torch

from .prompts import build_messages, option_labels, render_prompt, select_fewshot


def _label_tokens(tokenizer, prompt: str, label: str) -> list[int]:
    """Token IDs that encode `label` when written right after `prompt`.

    Returns the *continuation* token IDs — everything after the prompt tokens.
    Computed from the full string so tokenizers that merge characters across
    the boundary (or add a leading-space marker) are handled correctly.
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
        self._label_cache: dict[tuple, list[list[int]]] = {}
        self.device = next(model.parameters()).device

    def _label_sequences(self, prompt: str, prefix: str, n: int) -> list[list[int]]:
        """Token-ID sequences for each of the n option labels.

        Returns a list of label_sequences, where each label_sequence is a
        list of one or more token IDs representing that option label.
        """
        key = (prompt[-64:], prefix, n)
        if key not in self._label_cache:
            self._label_cache[key] = [
                _label_tokens(self.tok, prompt, prefix + l) for l in option_labels(n)
            ]
        return self._label_cache[key]

    def _build(self, record: dict, shift: int) -> tuple[str, list[list[int]]]:
        p = self.cfg["prompt"]
        n = len(record["options"])
        options = record["options"][shift:] + record["options"][:shift]
        fewshot = select_fewshot(record, self.pool, p["fewshot_k"])
        msgs = build_messages(record, p["template"], fewshot, options)
        text, prefix = render_prompt(self.tok, msgs, p["use_chat_template"], p["chat_template_kwargs"])
        return text, self._label_sequences(text, prefix, n)

    @torch.no_grad()
    def _logprobs(self, prompts: list[str], label_seqs: list[list[list[int]]]) -> list[torch.Tensor]:
        """Compute log-probabilities for each option label.

        For each prompt and its list of label sequences, returns a 1-D tensor
        of per-option log-probs of shape (n_options,).

        Multi-token labels: sum log P(token_i | prompt, token_1..token_{i-1})
        Single-token labels: log P(token | prompt)  [original behaviour, preserved]

        Batching: all prompts in the batch share the same tokenization length
        (model max_length truncation applies per-sample).  Within a batch entry,
        all continuation tokens are extracted from their respective positions
        in that sample's token sequence.
        """
        max_len = self.cfg["inference"]["max_length"]
        enc = self.tok(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,  # chat templates already add BOS
        ).to(self.device)

        # shape: (batch, seq_len, vocab)
        all_logits = self.model(**enc).logits.float()
        # seq_lens: (batch,)
        seq_lens = enc["attention_mask"].sum(dim=1)

        out: list[torch.Tensor] = []
        for bi, (logits, seq_len, seqs) in enumerate(zip(all_logits, seq_lens, label_seqs)):
            option_lps = []
            for label_ids in seqs:
                # logits[pos] has shape (vocab,); log_softmax returns (vocab,)
                if len(label_ids) == 1:
                    # Single-token label: score at the last real position
                    pos = seq_len - 1
                    lp = torch.log_softmax(logits[pos], dim=-1)[label_ids[0]].cpu()
                    option_lps.append(lp)
                else:
                    # Multi-token label: sum log-probs across all continuation tokens
                    total_lp = torch.tensor(0.0)
                    for li, tid in enumerate(label_ids):
                        # token i in the continuation is at position: (seq_len - n_cont_tokens) + i
                        pos = seq_len - len(label_ids) + li
                        if pos < 0:
                            # Continuation longer than truncated seq_len — skip missing tokens
                            continue
                        lp_i = torch.log_softmax(logits[pos], dim=-1)[tid].cpu()
                        total_lp = total_lp + lp_i
                    option_lps.append(total_lp)
            out.append(torch.stack(option_lps))
        return out

    def score(self, records: list[dict], progress: bool = True) -> list[list[float]]:
        """Return per-option log-probabilities for every record (original order)."""
        n_perm = self.cfg["inference"]["permutations"]
        bs = self.cfg["inference"]["batch_size"]

        jobs: list[tuple] = []  # (record index, shift, prompt, label sequences)
        for i, r in enumerate(records):
            for shift in _rotations(len(r["options"]), n_perm):
                text, seqs = self._build(r, shift)
                jobs.append((i, shift, text, seqs))

        totals = [torch.zeros(len(r["options"])) for r in records]
        counts = [0] * len(records)

        iterator = range(0, len(jobs), bs)
        if progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(iterator, desc="scoring", unit="batch")
            except ImportError:
                pass
        for start in iterator:
            batch = jobs[start : start + bs]
            lps = self._logprobs([j[2] for j in batch], [j[3] for j in batch])
            for (i, shift, _, _), lp in zip(batch, lps):
                n = len(lp)
                original = torch.empty(n)
                for j in range(n):
                    original[(j + shift) % n] = lp[j]
                totals[i] += original
                counts[i] += 1
        return [(t / c).tolist() for t, c in zip(totals, counts)]

    def predict(self, records: list[dict], progress: bool = True) -> list[int]:
        """0-based predicted option index for every record."""
        scores = self.score(records, progress)
        return [max(range(len(s)), key=lambda j: s[j]) for s in scores]
