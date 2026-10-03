"""The official metric: accuracy per difficulty level and their macro average."""

from __future__ import annotations

LEVELS = ("easy", "medium", "hard")


def accuracy_by_level(levels: list[str], preds: list[int], golds: list[int]) -> dict:
    hit: dict[str, int] = {}
    tot: dict[str, int] = {}
    for level, p, g in zip(levels, preds, golds):
        tot[level] = tot.get(level, 0) + 1
        hit[level] = hit.get(level, 0) + int(p == g)
    acc = {lv: hit[lv] / tot[lv] for lv in tot}
    present = [lv for lv in LEVELS if lv in acc] or list(acc)
    return {
        "acc": acc,
        "count": tot,
        # Macro = (E + M + H) / 3: each level weighs the same, however many
        # questions it has. Hard accuracy counts for a full third.
        "macro": sum(acc[lv] for lv in present) / len(present) if present else 0.0,
        "overall": sum(hit.values()) / max(1, sum(tot.values())),
    }


def format_report(result: dict) -> str:
    lines = [f"{'level':<8} {'n':>6} {'acc':>8}"]
    for lv in list(LEVELS) + sorted(set(result["acc"]) - set(LEVELS)):
        if lv in result["acc"]:
            lines.append(f"{lv:<8} {result['count'][lv]:>6} {result['acc'][lv] * 100:>7.2f}%")
    lines.append(f"{'MACRO':<8} {'':>6} {result['macro'] * 100:>7.2f}%")
    lines.append(f"{'overall':<8} {sum(result['count'].values()):>6} {result['overall'] * 100:>7.2f}%")
    return "\n".join(lines)
