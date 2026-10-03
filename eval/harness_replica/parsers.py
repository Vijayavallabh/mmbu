"""Answer extraction mirroring both published contracts.

- Dev card: parse the committed answer from <answer>...</answer>; if tags are missing, score the raw reply.
- Challenge PDF: malformed/unparsable JSON receives no credit (strict mode returns None).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_NUM = r"-?\d+(?:\.\d+)?"
_BOX_RE = re.compile(rf"\[\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*\]")


@dataclass
class Extraction:
    answer: str | None
    ok: bool            # the container was well formed
    mode: str           # "tags", "raw_fallback", "json", "json_failed", "empty"


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text)


def extract_tags(text: str, raw_fallback: bool = True) -> Extraction:
    """Last <answer>...</answer> wins (organizers don't strip thinking; a final tag is the committed one)."""
    if text is None or not text.strip():
        return Extraction(None, False, "empty")
    found = _ANSWER_RE.findall(text)
    if found:
        return Extraction(found[-1].strip(), True, "tags")
    if raw_fallback:
        return Extraction(text.strip(), False, "raw_fallback")
    return Extraction(None, False, "empty")


def extract_json(text: str, answer_keys=("answer", "final_answer"), strict: bool = True) -> Extraction:
    """Strict: the whole reply must be one JSON object (no fences, no surrounding text)."""
    if text is None or not text.strip():
        return Extraction(None, False, "empty")
    candidate = text.strip()
    if not strict:
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate)
        m = re.search(r"\{.*\}", candidate, re.DOTALL)
        candidate = m.group(0) if m else candidate
    try:
        obj = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return Extraction(None, False, "json_failed")
    if not isinstance(obj, dict):
        return Extraction(None, False, "json_failed")
    for k in answer_keys:
        if k in obj:
            v = obj[k]
            if isinstance(v, (list, dict)):
                v = json.dumps(v)
            return Extraction(str(v).strip(), True, "json")
    return Extraction(None, False, "json_failed")


def parse_boxes(answer: str | None) -> list[tuple[float, float, float, float]]:
    """Parse '[x, y, w, h]' or '[[x1, y1, w1, h1], [...]]' -> list of boxes. Invalid/negative sizes dropped."""
    if not answer:
        return []
    boxes = []
    for m in _BOX_RE.finditer(answer):
        x, y, w, h = (float(v) for v in m.groups())
        if w > 0 and h > 0:
            boxes.append((x, y, w, h))
    return boxes


def parse_int(answer: str | None) -> int | None:
    if not answer:
        return None
    m = re.fullmatch(r"\s*(-?\d+)\s*", answer)
    return int(m.group(1)) if m else None
