"""Check the held-out MSV question bank against everything used in training (feat-016).

  uv run python -m data_engine.msv.check_bank

Fails (exit 1) when a bank skeleton (a) duplicates a training template or paraphrase after normalization, or
(b) shares too much wording with one (word-set Jaccard >= JACCARD_MAX on content words), or (c) breaks the
context rules (disease/malignancy terms, acronyms, grader-directed text) or drops its placeholders.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

from data_engine.guard import has_grader_directed_text
from data_engine.registry.qa import MALIGNANCY
from data_engine.tasks import templates as T

BANK = Path(__file__).resolve().parent / "question_bank.yaml"
PARA = Path(__file__).resolve().parents[1] / "tasks" / "stems_paraphrased.json"
JACCARD_MAX = 0.75
STOP = {"the", "a", "an", "this", "of", "in", "is", "what", "which", "to", "by", "its", "for", "and", "or", "image",
        "picture", "you", "here", "shown", "most", "be", "it", "do", "does", "that", "with", "as", "on", "each", "every"}
NEEDS = {"classification": {"{context}", "{opt}"}, "grounded": {"{context}", "{opt}", "{region}"},
         "detection": {"{context}", "{target}"}, "metadata": {"{fields}"},
         "counting": {"{context}", "{objects}"}}     # bank v1 (decision D3, docs/overhaul_plan_2026-12-19.md)


def norm(s: str) -> str:
    s = re.sub(r"\{[a-z_]+\}", " ", s.lower())
    return re.sub(r"[^a-z ]+", " ", s).split().__str__()


def words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", re.sub(r"\{[a-z_]+\}", " ", s.lower())) if w not in STOP}


def training_texts() -> list[str]:
    out = []
    for name in ("CLASSIFICATION_STEMS", "GROUNDED_STEMS", "DETECTION_STEMS", "COUNTING_STEMS", "METADATA_INTRO"):
        out += getattr(T, name)
    if PARA.exists():
        for v in json.loads(PARA.read_text())["banks"].values():
            out += v
    return out


def check(bank: dict) -> list[str]:
    train = training_texts()
    train_norm = {norm(t) for t in train}
    train_words = [words(t) for t in train]
    problems = []
    for task in NEEDS:
        for s in bank.get(task, []):
            ph = set(re.findall(r"\{[a-z_]+\}", s))
            if not NEEDS[task] <= ph:
                problems.append(f"{task}: missing placeholders {sorted(NEEDS[task] - ph)}: {s}")
            if norm(s) in train_norm:
                problems.append(f"{task}: duplicates a training template: {s}")
            w = words(s)
            if w:
                best = max((len(w & t) / len(w | t) for t in train_words if t), default=0.0)
                if best >= JACCARD_MAX:
                    problems.append(f"{task}: too close to a training template (Jaccard {best:.2f}): {s}")
            text_words = re.findall(r"[A-Za-z]+", re.sub(r"\{[a-z_]+\}", " ", s))
            if {x.lower() for x in text_words} & MALIGNANCY or any(len(x) >= 2 and x.isupper() for x in text_words):
                problems.append(f"{task}: disease term or acronym: {s}")
            if has_grader_directed_text(s):
                problems.append(f"{task}: grader-directed text: {s}")
    return problems


def main() -> int:
    bank = yaml.safe_load(BANK.read_text())
    problems = check(bank)
    for p in problems:
        print(p)
    n = sum(len(bank.get(k, [])) for k in NEEDS)
    print(f"question bank ({bank.get('status')}): {n} skeletons, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
