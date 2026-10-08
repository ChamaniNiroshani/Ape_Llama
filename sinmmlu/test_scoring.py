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
