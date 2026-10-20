"""Logit scoring: pick the option whose label ("1".."4") the model rates
most likely as its next token.

Why not let the model generate text?
  * always returns a valid answer (no parsing of free text)
  * deterministic: same scores every run, which the verification phase needs
  * one forward pass per question: much faster than generation
"""

from __future__ import annotations

import torch

from .prompts import build_messages, option_labels, render_prompt, select_fewshot


def label_token_id(tokenizer, prompt: str, label: str) -> int:
    """Token id that starts `label` when it is written right after `prompt`.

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
        return tokenizer(label, add_special_tokens=False)["input_ids"][-1]
    return f_ids[k]


# Codabench Data page: "Each question has four options (1-4) and exactly one correct
# answer." A few test items carry extra (often empty) choices, so only options 1-4 are
# shown, scored and rotated, so the answer is always "1".."4" (also avoids the "1"/"10" token clash).
MAX_SCORED = 4


def _rotations(n: int, count: int) -> list[int]:
    count = max(1, min(count, n))
    return [round(i * n / count) % n for i in range(count)]


class Scorer:
    def __init__(self, model, tokenizer, cfg: dict, fewshot_pool: list[dict] | None = None):
        self.model = model
        self.tok = tokenizer
        self.cfg = cfg
        self.pool = fewshot_pool or []
        self._label_cache: dict[tuple, list[int]] = {}
        self.device = next(model.parameters()).device

    def _label_ids(self, prompt: str, prefix: str, n: int) -> list[int]:
        # Labels depend only on the end of the prompt, so cache by its tail.
        key = (prompt[-64:], prefix, n)
        if key not in self._label_cache:
            ids = [label_token_id(self.tok, prompt, prefix + l) for l in option_labels(n)]
            if len(set(ids)) != n:
                raise RuntimeError(
                    f"option labels map to non-unique tokens {ids}; "
                    "use a different prompt ending or label style"
                )
            self._label_cache[key] = ids
        return self._label_cache[key]

    def _build(self, record: dict, shift: int) -> tuple[str, list[int]]:
        p = self.cfg["prompt"]
        opts = record["options"][:MAX_SCORED]
        n = len(opts)
        options = opts[shift:] + opts[:shift]
        fewshot = select_fewshot(record, self.pool, p["fewshot_k"])
        msgs = build_messages(record, p["template"], fewshot, options)
        text, prefix = render_prompt(self.tok, msgs, p["use_chat_template"], p["chat_template_kwargs"])
        return text, self._label_ids(text, prefix, n)

    @torch.no_grad()
    def _logprobs(self, prompts: list[str], label_ids: list[list[int]]) -> list[torch.Tensor]:
        enc = self.tok(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.cfg["inference"]["max_length"],
            add_special_tokens=False,  # chat templates already add BOS
        ).to(self.device)
        logits = self.model(**enc).logits[:, -1, :].float()
        out = []
        for row, ids in zip(logits, label_ids):
            out.append(torch.log_softmax(row[ids], dim=-1).cpu())
        return out

    def score(self, records: list[dict], progress: bool = True) -> list[list[float]]:
        """Return per-option log-probabilities for every record (original order)."""
        n_perm = self.cfg["inference"]["permutations"]
        bs = self.cfg["inference"]["batch_size"]

        jobs = []  # (record index, shift, prompt, label ids)
        for i, r in enumerate(records):
            for shift in _rotations(min(len(r["options"]), MAX_SCORED), n_perm):
                text, ids = self._build(r, shift)
                jobs.append((i, shift, text, ids))

        totals = [torch.zeros(min(len(r["options"]), MAX_SCORED)) for r in records]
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
                # position j in the rotated list = original option (j+shift) % n
                original = torch.empty(n)
                for j in range(n):
                    original[(j + shift) % n] = lp[j]
                totals[i] += original
                counts[i] += 1
        return [(t / c).tolist() for t, c in zip(totals, counts)]

    def predict(self, records: list[dict], progress: bool = True) -> list[int]:
        """0-based predicted option index for every record."""
        scores = self.score(records, progress)
        bias = self.cfg["inference"].get("option_bias")
        if bias:
            scores = [[v + bias[j] for j, v in enumerate(s)] for s in scores]
        return [max(range(len(s)), key=lambda j: s[j]) for s in scores]
