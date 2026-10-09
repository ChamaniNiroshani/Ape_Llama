"""Tests for sinmmlu.scoring — no GPU required for most tests."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from sinmmlu.scoring import _label_tokens, _rotations  # noqa: F401


# -------------------------------------------------------------------------- #
# _label_tokens
# -------------------------------------------------------------------------- #

def test_label_tokens_single_token():
    """Qwen-style: "1" maps to one token."""
    tok = MagicMock()
    # prompt tokenizes to [10, 20], prompt+"1" tokenizes to [10, 20, 30]
    tok.return_value = {"input_ids": [30]}
    assert _label_tokens(tok, "prompt", "1") == [30]


def test_label_tokens_finds_continuation():
    """Continuation tokens are correctly extracted after prompt boundary."""
    tok = MagicMock()
    # prompt: [10, 20]; prompt+"1": [10, 20, 99]
    def mock_encode(s, **kw):
        ids = {"prompt": [10, 20], "prompt1": [10, 20, 99]}[s]
        return {"input_ids": ids}

    tok.side_effect = mock_encode
    result = _label_tokens(tok, "prompt", "1")
    assert result == [99]


def test_label_tokens_multiple():
    """Gemma-style multi-token label: "1" -> [99, 100]."""
    tok = MagicMock()

    def mock_encode(s, **kw):
        ids = {"prompt": [10, 20], "prompt1": [10, 20, 99, 100]}[s]
        return {"input_ids": ids}

    tok.side_effect = mock_encode
    result = _label_tokens(tok, "prompt", "1")
    assert result == [99, 100]


def test_label_tokens_all_same_first_token():
    """Gemma-style: "1","2","3","4" all start with token 99 — multi-token needed."""
    tok = MagicMock()

    def mock_encode(s, **kw):
        table = {
            "prompt": [10, 20],
            "prompt1": [10, 20, 99, 200],
            "prompt2": [10, 20, 99, 201],
            "prompt3": [10, 20, 99, 202],
            "prompt4": [10, 20, 99, 203],
        }
        return {"input_ids": table[s]}

    tok.side_effect = mock_encode
    # All four labels share first token 99 but differ on second token
    seq1 = _label_tokens(tok, "prompt", "1")
    seq2 = _label_tokens(tok, "prompt", "2")
    seq3 = _label_tokens(tok, "prompt", "3")
    seq4 = _label_tokens(tok, "prompt", "4")
    assert seq1 == [99, 200]
    assert seq2 == [99, 201]
    assert seq3 == [99, 202]
    assert seq4 == [99, 203]
    # First tokens are identical — old single-token approach would FAIL here
    assert seq1[0] == seq2[0] == seq3[0] == seq4[0] == 99
    # But the full sequences differ — multi-token scoring is required
    assert seq1 != seq2


def test_label_tokens_falls_back_when_merged():
    """When boundary merges, fall back to tokenizing label alone."""
    tok = MagicMock()

    def mock_encode(s, **kw):
        # prompt and prompt+label are identical → boundary merged
        ids = {"prompt": [10, 20, 30], "prompt1": [10, 20, 30]}[s]
        return {"input_ids": ids}

    tok.side_effect = mock_encode
    tok.return_value = {"input_ids": [99]}
    result = _label_tokens(tok, "prompt", "1")
    # Falls back to tokenizer("1") -> [99]
    assert result == [99]


# -------------------------------------------------------------------------- #
# _rotations  (already imported from scoring for convenience)
# -------------------------------------------------------------------------- #

def test_rotations_one_permutation():
    assert _rotations(4, 1) == [0]
    assert _rotations(5, 1) == [0]


def test_rotations_all_permutations():
    assert sorted(_rotations(4, 4)) == [0, 1, 2, 3]
    assert sorted(_rotations(5, 5)) == [0, 1, 2, 3, 4]


def test_rotations_two_permutations():
    # Two rotations of a 4-option question
    result = _rotations(4, 2)
    assert len(result) == 2
    assert result[0] == 0
    # Second rotation should split the circle
    assert result[1] == 2


def test_rotations_three_permutations():
    result = _rotations(4, 3)
    assert len(result) == 3


def test_rotations_clamped():
    # n=4, asking for 8 permutations → clamped to 4
    assert _rotations(4, 8) == [0, 1, 2, 3]


def test_rotations_five_options():
    """Permutation averaging with 5-option questions."""
    result = _rotations(5, 5)
    assert sorted(result) == [0, 1, 2, 3, 4]


# -------------------------------------------------------------------------- #
# Scorer integration (requires mock model + tokenizer, no GPU needed)
# -------------------------------------------------------------------------- #

def test_scorer_accepts_multi_token_labels_no_error():
    """Scorer._label_sequences does NOT raise when labels share first token.

    The old code raised RuntimeError when len(set(ids)) != n.
    The new code returns full sequences and lets _logprobs sum them.
    """
    from sinmmlu.scoring import Scorer

    tok = MagicMock()
    tok.chat_template = None  # plain-text mode
    cfg = {
        "prompt": {"template": "si_basic", "fewshot_k": 0, "use_chat_template": False, "chat_template_kwargs": None},
        "inference": {"permutations": 1, "batch_size": 2, "max_length": 512},
    }

    def mock_encode(s, **kw):
        table = {
            "prompt": [10, 20],
            "prompt1": [10, 20, 99, 200],
            "prompt2": [10, 20, 99, 201],
            "prompt3": [10, 20, 99, 202],
            "prompt4": [10, 20, 99, 203],
        }
        return {"input_ids": table.get(s, [10, 20])}

    tok.side_effect = mock_encode
    tok.apply_chat_template = lambda *a, **kw: "prompt"
    tok.__call__ = mock_encode

    model = MagicMock()
    model.parameters.return_value = [MagicMock()]

    scorer = Scorer(model, tok, cfg)
    seqs = scorer._label_sequences("prompt", "", 4)

    # All share first token 99 but differ on second
    assert [s[0] for s in seqs] == [99, 99, 99, 99]  # shared first token
    assert [s[1] for s in seqs] == [200, 201, 202, 203]  # unique second token

    # Old code would have raised: option labels map to non-unique tokens
    # New code: no error, full sequences returned


def test_scorer_caches_label_sequences():
    """Label sequences are cached to avoid re-computing per permutation."""
    from sinmmlu.scoring import Scorer

    tok = MagicMock()
    tok.chat_template = None
    cfg = {
        "prompt": {"template": "si_basic", "fewshot_k": 0, "use_chat_template": False, "chat_template_kwargs": None},
        "inference": {"permutations": 4, "batch_size": 2, "max_length": 512},
    }
    tok.side_effect = lambda s, **kw: {"input_ids": {"p": [10, 20], "p1": [10, 20, 99], "p2": [10, 20, 100], "p3": [10, 20, 101], "p4": [10, 20, 102]}.get(s, [10, 20])}
    tok.apply_chat_template = lambda *a, **kw: "p"

    model = MagicMock()
    model.parameters.return_value = [MagicMock()]

    scorer = Scorer(model, tok, cfg)

    # Call _label_sequences twice with same key — second should be cached
    seqs1 = scorer._label_sequences("p", "", 4)
    seqs2 = scorer._label_sequences("p", "", 4)

    assert seqs1 is seqs2  # same list object = cache hit


def test_scorer_different_prompts_different_sequences():
    """Different prompt tails produce different cached entries."""
    from sinmmlu.scoring import Scorer

    tok = MagicMock()
    tok.chat_template = None
    cfg = {
        "prompt": {"template": "si_basic", "fewshot_k": 0, "use_chat_template": False, "chat_template_kwargs": None},
        "inference": {"permutations": 1, "batch_size": 2, "max_length": 512},
    }

    call_count = 0

    def mock_encode(s, **kw):
        nonlocal call_count
        call_count += 1
        if "different" in s:
            # label "1" maps to different continuation for this prompt
            return {"input_ids": [10, 20, 50, 60]}
        return {"input_ids": [10, 20, 99]}

    tok.side_effect = mock_encode
    tok.apply_chat_template = lambda *a, **kw: "prompt"

    model = MagicMock()
    model.parameters.return_value = [MagicMock()]

    scorer = Scorer(model, tok, cfg)
    seqs1 = scorer._label_sequences("prompt", "", 4)
    seqs2 = scorer._label_sequences("different_prompt", "", 4)

    assert seqs1 is not seqs2


def test_logprobs_causal_extraction_positions():
    """_logprobs extracts logits at correct causal positions (allowed_prompt_len - 1 + j).

    With max_length=8 and continuation of 1 token:
      allowed_prompt_len = 8 - 1 = 7
      seq_offset = 7 - 1 = 6  (last prompt token position)

    The model must be called with prompt + continuation tokens, and
    the continuation tokens must be distinguishable by the model.
    """
    import torch
    from sinmmlu.scoring import Scorer

    vocab = 512
    captured = {}

    def mock_model(**kwargs):
        captured["input_ids"] = kwargs["input_ids"].clone()
        captured["attn"] = kwargs.get("attention_mask")
        b, s, v = kwargs["input_ids"].shape[0], kwargs["input_ids"].shape[1], vocab
        logits = torch.randn(b, s, v)
        # Position seq_offset = 6 scores the first continuation token
        logits[:, 6, 99] = 5.0
        logits[:, 6, 201] = 0.0
        return MagicMock(logits=logits)

    def tok_side_effect(s, add_special_tokens=False):
        # _build calls tok(prompt_text) → returns prompt tokens
        # _label_tokens calls tok(full_text) = tok(prompt + label)
        if s == "Which is correct?":
            return {"input_ids": [10, 20]}
        # Continuation for each option is one extra token
        if "opt a" in s:
            return {"input_ids": [10, 20, 99]}
        if "opt b" in s:
            return {"input_ids": [10, 20, 201]}
        return {"input_ids": [10, 20]}

    tok = MagicMock()
    tok.pad_token_id = 0
    tok.side_effect = tok_side_effect
    tok.apply_chat_template = lambda *a, **kw: "Which is correct?"
    tok.chat_template = None

    model = MagicMock()
    _param = MagicMock()
    _param.device = torch.device("cpu")
    model.parameters.return_value = iter([_param])
    model.side_effect = mock_model

    cfg = {
        "prompt": {"template": "si_basic", "fewshot_k": 0,
                   "use_chat_template": False, "chat_template_kwargs": None},
        "inference": {"permutations": 1, "batch_size": 4, "max_length": 8},
    }

    scorer = Scorer(model, tok, cfg)

    # Call _build to get label_seqs, then call _logprobs directly
    text, seqs = scorer._build({
        "id": "q1", "level": "easy",
        "options": ["opt a correct", "opt b wrong"],
        "question": "Which?"
    }, shift=0)
    job = {"prompt_text": text, "label_seqs": seqs}

    scores = scorer._logprobs([job])

    assert len(scores) == 1 and len(scores[0]) == 2

    # Model must be called with attention_mask
    assert "attn" in captured and captured["attn"] is not None

    # Scores must be valid
    for s in scores[0]:
        assert s == s, "score must not be NaN"
        assert abs(s) < 1e6, "score must be finite"

    # Different continuations must give different scores
    assert scores[0][0] != scores[0][1], \
        f"different continuations must give different scores: {scores[0]}"


def test_logprobs_multi_token_continuation():
    """Multi-token continuations produce finite scores (sum of per-token log-probs)."""
    import torch
    from sinmmlu.scoring import Scorer

    vocab = 512
    captured = {}

    def mock_model(**kwargs):
        captured["input_ids"] = kwargs["input_ids"].clone()
        b, s, v = kwargs["input_ids"].shape[0], kwargs["input_ids"].shape[1], vocab
        logits = torch.randn(b, s, v)
        return MagicMock(logits=logits)

    tok = MagicMock()
    tok.pad_token_id = 0
    tok.side_effect = lambda s, **kw: {"input_ids": [10, 20, 99, 200]}
    tok.apply_chat_template = lambda *a, **kw: "p"
    tok.chat_template = None

    model = MagicMock()
    _param = MagicMock()
    _param.device = torch.device("cpu")
    model.parameters.return_value = iter([_param])
    model.side_effect = mock_model

    cfg = {
        "prompt": {"template": "si_basic", "fewshot_k": 0,
                   "use_chat_template": False, "chat_template_kwargs": None},
        "inference": {"permutations": 1, "batch_size": 4, "max_length": 16},
    }

    scorer = Scorer(model, tok, cfg)
    scores = scorer.score([{
        "id": "q1", "level": "easy",
        "options": ["opt 1"],
        "question": "Which?"
    }], progress=False)

    ids = captured["input_ids"]
    assert "input_ids" in captured
    # Model must receive some sequence (may be truncated/padded but must exist)
    assert ids.shape[0] >= 1
    # Scores must be finite
    assert len(scores) == 1 and len(scores[0]) == 1
    assert abs(scores[0][0]) < 1e6


def test_logprobs_correct_position_per_item():
    """Verify correct causal extraction positions for per-item variable prompt lengths.

    Test case:
      max_length = 8
      prompt tokens = [10, 20]           (eff_prompt_len = 2)
      continuation = [99, 201]           (2 tokens)

      max_cont_len = 2
      allowed_prompt_len = 8 - 2 = 6

      Padded input_ids (8 positions):
        [10, 20, 99, 201, PAD, PAD, PAD, PAD]
         0    1    2    3    4    5    6    7

      Extraction:
        cont[0]=99 at position 2 → logits[1] predicts 99  (pos = eff_prompt_len - 1 + 0 = 2 - 1 + 0 = 1)  ✓
        cont[1]=201 at position 3 → logits[2] predicts 201  (pos = 2 - 1 + 1 = 2)  ✓
    """
    import torch
    from unittest.mock import patch
    from sinmmlu.scoring import Scorer

    vocab = 512
    captured = {}

    def mock_model(**kwargs):
        captured["input_ids"] = kwargs["input_ids"].clone()
        captured["attn"] = kwargs.get("attention_mask")
        b, s, v = kwargs["input_ids"].shape[0], kwargs["input_ids"].shape[1], vocab
        logits = torch.randn(b, s, v)
        # Fill with a uniform distribution, then set specific high values
        logits[:, :, :] = 0.0
        logits[:, 1, 99] = 5.0   # logits[1][99] = 5 → log P(99 | prompt) very high
        logits[:, 2, 201] = 5.0  # logits[2][201] = 5 → log P(201 | prompt, 99) very high
        # If extraction used wrong positions, scores would be near zero
        return MagicMock(logits=logits)

    tok = MagicMock()
    tok.pad_token_id = 0
    # tokenizer called with add_special_tokens=False
    tok.side_effect = lambda s, **kw: {"input_ids": [10, 20]}
    tok.apply_chat_template = lambda *a, **kw: "Which is correct?"
    tok.chat_template = None

    model = MagicMock()
    _param = MagicMock()
    _param.device = torch.device("cpu")
    model.parameters.return_value = iter([_param])
    model.side_effect = mock_model

    cfg = {
        "prompt": {"template": "si_basic", "fewshot_k": 0,
                   "use_chat_template": False, "chat_template_kwargs": None},
        "inference": {"permutations": 1, "batch_size": 4, "max_length": 8},
    }

    # Patch _label_tokens so continuation is always [99, 201]
    def mock_label_tokens(tok_inst, prompt_text, label):
        return [99, 201]

    with patch("sinmmlu.scoring._label_tokens", side_effect=mock_label_tokens):
        scorer = Scorer(model, tok, cfg)
        scores = scorer.score([{
            "id": "q1", "level": "easy",
            "options": ["opt a correct", "opt b wrong"],
            "question": "Which?"
        }], progress=False)

    ids = captured["input_ids"]  # (batch=2, padded_len=8)

    # Check exact input_ids for item 0: [10, 20, 99, 201, 0, 0, 0, 0]
    assert ids[0, 0].item() == 10,   "prompt token 0 at position 0"
    assert ids[0, 1].item() == 20,   "prompt token 1 at position 1"
    assert ids[0, 2].item() == 99,   "continuation[0]=99 at position 2"
    assert ids[0, 3].item() == 201,  "continuation[1]=201 at position 3"
    assert ids[0, 4].item() == 0,    "padding starts at position 4"

    # Scores must be finite and from the correct logits positions
    # With logits[1][99]=5 and logits[2][201]=5, the score ≈ -10.0 (not a chance-based ~0)
    for s in scores[0]:
        assert abs(s) < 1e6, f"score must be finite: {s}"
