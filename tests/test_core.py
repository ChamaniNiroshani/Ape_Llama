"""Fast checks that need no model or GPU.   Run:  python -m pytest -q"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sinmmlu.data import load_questions  # noqa: E402
from sinmmlu.metrics import accuracy_by_level  # noqa: E402
from sinmmlu.prompts import build_messages, select_fewshot  # noqa: E402
from sinmmlu.scoring import _rotations  # noqa: E402
from tools.make_submission import validate  # noqa: E402

SAMPLE = ROOT / "data" / "sample" / "sample_dev.jsonl"


def _write(tmp_path, rows):
    p = tmp_path / "q.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return p


def test_sample_loads_one_based():
    recs = load_questions(SAMPLE)
    assert len(recs) == 9
    assert recs[0]["gold"] == 1  # "2" in the file -> 0-based index 1
    assert {r["level"] for r in recs} == {"easy", "medium", "hard"}


def test_zero_based_auto_detected(tmp_path):
    p = _write(tmp_path, [
        {"id": "a", "level": "Easy", "question": "q", "choices": ["w", "x", "y", "z"], "label": 0},
        {"id": "b", "level": "Hard", "question": "q", "choices": ["w", "x", "y", "z"], "label": 3},
    ])
    recs = load_questions(p)
    assert [r["gold"] for r in recs] == [0, 3]
    assert recs[0]["level"] == "easy" and recs[0]["level_raw"] == "Easy"


def test_letter_answers_and_option_columns(tmp_path):
    p = _write(tmp_path, [{"id": "a", "question": "q", "option1": "w", "option2": "x", "option3": "y", "option4": "z", "answer": "C"}])
    assert load_questions(p)[0]["gold"] == 2


def test_test_file_has_no_gold(tmp_path):
    p = _write(tmp_path, [{"id": "t", "level": "easy", "question": "q", "options": ["a", "b"]}])
    assert load_questions(p)[0]["gold"] is None


def test_macro_is_mean_of_levels():
    res = accuracy_by_level(["easy"] * 4 + ["hard"], [0, 0, 0, 0, 1], [0, 0, 0, 0, 0])
    assert res["acc"] == {"easy": 1.0, "hard": 0.0}
    assert res["macro"] == 0.5  # not 0.8: levels weigh equally


def test_prompt_contains_numbered_options():
    rec = load_questions(SAMPLE)[0]
    msgs = build_messages(rec, "si_basic")
    assert "1. කොළඹ" in msgs[-1]["content"] and "4. ගාල්ල" in msgs[-1]["content"]


def test_fewshot_never_includes_the_question_itself():
    recs = load_questions(SAMPLE)
    shots = select_fewshot(recs[0], recs, 3)
    assert recs[0]["id"] not in {s["id"] for s in shots}
    assert shots[0]["level"] == recs[0]["level"]


def test_rotations_cover_positions():
    assert _rotations(4, 1) == [0]
    assert _rotations(4, 4) == [0, 1, 2, 3]
    assert _rotations(4, 2) == [0, 2]


def test_submission_validation():
    good = [{"id": "t1", "level": "easy", "answer": "2"}]
    assert validate(good, [{"id": "t1"}]) == []
    assert validate([{"id": "t1", "level": "easy", "answer": 2}])  # int, not string
    assert validate(good, [{"id": "t1"}, {"id": "t2"}])  # missing t2
