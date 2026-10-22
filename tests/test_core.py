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


def test_official_dev_format_json_array(tmp_path):
    # official dev file: one JSON array, difficulty inside metadata, 1-based answers, q_no as id
    rows = [
        {"q_no": 1, "subject": "Buddhism", "category": "humanities", "question": "q1",
         "choices": ["a", "b", "c", "d"], "answer": 1, "metadata": {"difficulty": "easy", "grade": 6}},
        {"q_no": 2, "subject": "Buddhism", "category": "humanities", "question": "q2",
         "choices": ["a", "b", "c", "d"], "answer": 4, "metadata": {"difficulty": "hard", "grade": 11}},
    ]
    p = tmp_path / "dev.json"
    p.write_text(json.dumps(rows, ensure_ascii=False, indent=4), encoding="utf-8")
    recs = load_questions(p)
    assert [r["id"] for r in recs] == ["1", "2"]
    assert [r["level"] for r in recs] == ["easy", "hard"]
    assert [r["gold"] for r in recs] == [0, 3]
    assert recs[0]["subject"] == "Buddhism"


def test_split_dev_on_official_format(tmp_path):
    from tools.split_dev import main as split_main
    rows = [{"q_no": i, "subject": "S", "question": f"q{i}", "choices": ["a", "b", "c", "d"],
             "answer": 1 + i % 4, "metadata": {"difficulty": ["easy", "medium", "hard"][i % 3]}} for i in range(1, 31)]
    p = tmp_path / "dev.json"
    p.write_text(json.dumps(rows), encoding="utf-8")
    split_main(["--dev", str(p)])
    tr = load_questions(tmp_path / "dev_train.jsonl")
    ho = load_questions(tmp_path / "dev_heldout.jsonl")
    assert len(tr) + len(ho) == 30 and len(ho) == 9
    assert not ({r["id"] for r in tr} & {r["id"] for r in ho})
    assert {r["level"] for r in ho} == {"easy", "medium", "hard"}


def test_prediction_line_matches_official_format(tmp_path):
    from sinmmlu.data import prediction_row
    rows = [{"q_no": 1, "subject": "Arts", "category": "humanities", "question": "q",
             "choices": ["a", "b", "c", "d"], "answer": 2, "metadata": {"difficulty": "easy"}}]
    p = tmp_path / "test.json"
    p.write_text(json.dumps(rows), encoding="utf-8")
    rec = load_questions(p)[0]
    line = prediction_row(rec, "2")
    assert json.dumps(line, separators=(",", ":")) == \
        '{"q_no":1,"subject":"Arts","category":"humanities","level":"easy","answer":"2"}'  # Codabench format
    assert validate([line], [rec]) == []
    # same q_no in a different subject is a different question, not a duplicate
    other = dict(line, subject="Music")
    assert validate([line, other]) == []


def test_strict_overlap_audit(tmp_path):
    from tools.test_overlap_strict import check_overlap
    ref = tmp_path / "ref.jsonl"
    ref_rows = [
        {"id": "1", "question": "ශ්‍රී ලංකාවේ අගනුවර කුමක්ද?", "choices": ["කොළඹ", "නුවර", "ගාල්ල", "යාපනය"], "answer": 1},
        {"id": "2", "question": "පහත ප්‍රකාශය සත්‍යද?", "choices": ["ඔව්", "නැහැ", "දන්නේ නෑ", "කිසිවක් නොවේ"], "answer": 1},
    ]
    ref.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ref_rows), encoding="utf-8")

    # 1. Candidate with strict duplicate (same question and choices)
    cand_dup = tmp_path / "cand_dup.jsonl"
    cand_rows_dup = [
        {"id": "c1", "question": " ශ්‍රී ලංකාවේ අගනුවර කුමක්ද? ", "choices": ["කොළඹ", "නුවර", "ගාල්ල", "යාපනය"], "answer": 1,
         "explanation": "exp", "subject": "Civics", "level": "easy", "source": "test"},
    ]
    cand_dup.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cand_rows_dup), encoding="utf-8")
    assert check_overlap(cand_dup, ref) == 1  # strict duplicate caught!

    # 2. Candidate with same question but totally different choices (stem match, not strict duplicate)
    cand_stem = tmp_path / "cand_stem.jsonl"
    cand_rows_stem = [
        {"id": "c2", "question": "පහත ප්‍රකාශය සත්‍යද?", "choices": ["සත්‍ය වේ", "අසත්‍ය වේ", "පැහැදිලි නැත", "අදාළ නැත"], "answer": 1,
         "explanation": "exp", "subject": "Logic", "level": "easy", "source": "test"},
    ]
    cand_stem.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cand_rows_stem), encoding="utf-8")
    clean_out = tmp_path / "clean.jsonl"
    assert check_overlap(cand_stem, ref, write_clean=clean_out) == 0  # passes!
    assert clean_out.exists()
