"""Prompt templates.

The SAME functions build prompts for inference (predict.py) and fine-tuning
(train.py). If training and inference prompts differ, fine-tuning gains
mostly disappear, so never build prompts anywhere else.

To add a prompt experiment: add an entry to TEMPLATES, then point a config's
prompt.template at it. Few-shot examples must come from the dev TRAIN split,
never from the test set (rule 04).
"""

from __future__ import annotations

TEMPLATES = {
    # Sinhala instruction
    "si_basic": {
        "system": None,
        "instruction": "පහත බහුවරණ ප්‍රශ්නයට නිවැරදි පිළිතුරේ අංකය පමණක් ලබා දෙන්න.",
        "question_label": "ප්‍රශ්නය",
        "answer_label": "පිළිතුර",
    },
    # English instruction, Sinhala question (some models follow English
    # instructions better)
    "en_basic": {
        "system": None,
        "instruction": (
            "Answer the following multiple-choice question written in Sinhala. "
            "Reply with the number of the correct option only."
        ),
        "question_label": "Question",
        "answer_label": "Answer",
    },
    # Sinhala instruction + teacher role in the system prompt
    "si_teacher": {
        "system": "ඔබ ශ්‍රී ලංකාවේ පාසල් විෂයයන් පිළිබඳ ගැඹුරු දැනුමක් ඇති ගුරුවරයෙකි.",
        "instruction": "පහත බහුවරණ ප්‍රශ්නයට නිවැරදි පිළිතුරේ අංකය පමණක් ලබා දෙන්න.",
        "question_label": "ප්‍රශ්නය",
        "answer_label": "පිළිතුර",
    },
}


def option_labels(n: int) -> list[str]:
    return [str(i) for i in range(1, n + 1)]


def format_question(record: dict, template: dict, options: list[str] | None = None) -> str:
    opts = record["options"] if options is None else options
    lines = [f"{template['question_label']}: {record['question']}"]
    lines += [f"{label}. {text}" for label, text in zip(option_labels(len(opts)), opts)]
    return "\n".join(lines)


def build_messages(
    record: dict,
    template_name: str,
    fewshot: list[dict] | None = None,
    options: list[str] | None = None,
) -> list[dict]:
    """Chat messages for one question. Few-shot examples become earlier
    user/assistant turns, so the model sees exactly how to answer."""
    if template_name not in TEMPLATES:
        raise KeyError(f"unknown prompt template {template_name!r}; options: {list(TEMPLATES)}")
    t = TEMPLATES[template_name]
    messages = []
    if t["system"]:
        messages.append({"role": "system", "content": t["system"]})
    for i, ex in enumerate(fewshot or []):
        content = format_question(ex, t)
        if i == 0:
            content = f"{t['instruction']}\n\n{content}"
        messages.append({"role": "user", "content": content})
        messages.append({"role": "assistant", "content": str(ex["gold"] + 1)})
    content = format_question(record, t, options)
    if not fewshot:
        content = f"{t['instruction']}\n\n{content}"
    messages.append({"role": "user", "content": content})
    return messages


def render_prompt(
    tokenizer, messages: list[dict], use_chat_template="auto", chat_template_kwargs: dict | None = None
) -> tuple[str, str]:
    """Return (prompt_text, label_prefix).

    The answer label is scored right after prompt_text: for chat models the
    answer is the assistant's first token ("2"); for base models the prompt
    ends with "Answer:" and the label is " 2".
    """
    has_template = getattr(tokenizer, "chat_template", None) is not None
    use_chat = has_template if use_chat_template == "auto" else bool(use_chat_template)

    if use_chat:
        msgs = messages
        if msgs[0]["role"] == "system" and not _supports_system(tokenizer):
            msgs = [{"role": "user", "content": f"{msgs[0]['content']}\n\n{msgs[1]['content']}"}] + msgs[2:]
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, **(chat_template_kwargs or {})
        )
        return text, ""

    # Plain-text fallback for base (non-chat) models
    answer_label = _answer_label(messages)
    parts = []
    for m in messages:
        if m["role"] == "assistant":
            parts[-1] += f"\n{answer_label}: {m['content']}"
        else:
            parts.append(m["content"])
    text = "\n\n".join(parts) + f"\n{answer_label}:"
    return text, " "


def _answer_label(messages: list[dict]) -> str:
    for t in TEMPLATES.values():
        if any(t["question_label"] + ":" in m["content"] for m in messages):
            return t["answer_label"]
    return "Answer"


def _supports_system(tokenizer) -> bool:
    try:
        tokenizer.apply_chat_template(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return True
    except Exception:
        return False


def select_fewshot(record: dict, pool: list[dict], k: int) -> list[dict]:
    """Deterministic few-shot choice: same difficulty level first, in file
    order, never the question itself."""
    if k <= 0 or not pool:
        return []
    same = [p for p in pool if p["level"] == record["level"] and p["id"] != record["id"]]
    other = [p for p in pool if p["level"] != record["level"] and p["id"] != record["id"]]
    return (same + other)[:k]
