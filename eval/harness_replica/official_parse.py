"""Official output parsing, re-implemented from the MMBU Challenge Submission Guide ("Output parsing"; organizer code is
never run or copied). The same rules apply to every team:

1. `<think>` blocks are removed before extraction. Interpretation (not spelled out in the Guide): a closing `</think>`
   with no opening tag closes a block the chat template opened in the prompt (Qwen3.5 thinking mode), so everything up
   to it is removed; an opening `<think>` that is never closed removes everything after it (the reply ended inside the
   thinking, so nothing is left to score). When the rendered prompt itself ends inside an open `<think>` (a
   thinking-default template), callers pass opened_think=True and the reply is read as starting inside that block.
2. Code fences are removed: the ``` markers (with an optional language tag such as ```json) go, their content stays.
3. JSON objects are found left to right with a JSON decoder (braces inside strings are handled; an object nested in
   another belongs to its parent). If the reply contains more than one JSON object, the LAST one is scored.
4. There is no fallback to the raw reply: missing, refused, malformed or unparsable output scores 0 for that example
   in that pass only.
5. Pass 1: the answer is the value of the answer key in the last object. The official Pass-1 prompt text is not
   published (the challenge brief says only "a JSON object containing a final answer and a rationale"; the Guide calls
   the scored value "the answer"), so the key is whatever our replica's Pass-1 prompt asks for
   (`prompts.PASS1_CONTAINER`, key "final_answer"). Only that key counts; an object answering under another key is a
   failure ("other_answer_key"), reported separately so the key ambiguity is visible.
6. Pass 2: `predicted_metadata` of the last object, which must be a JSON object; keys may use spaces or underscores
   ("body part" or "body_part"; no other key normalisation, case included); a field answered "unknown" scores 0; a
   requested field that is missing or empty scores 0. A flat object without `predicted_metadata` scores 0 in every
   field.
7. Detection: the answer must be [x, y, width, height] in original-image pixel coordinates (several boxes as a list of
   such lists, as the dev-card protocol allows; a string holding exactly that JSON is accepted too); no coordinate
   conversion; correct at IoU >= 0.5 computed in code (max IoU over predicted x ground-truth boxes, scoring.max_iou).
8. Only the answer (Pass 1) and the metadata values (Pass 2) are judged; rationales are never scored.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

PASS2_FIELDS = ("modality", "submodality", "specimen", "body part", "stain", "medical domain")   # brief order

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"```[A-Za-z0-9_+\-]*")
_TAG_ANSWER = re.compile(r"<answer>.*?</answer>", re.DOTALL | re.IGNORECASE)
_REFUSAL = re.compile(r"\b(i(?:'m| am)? (?:sorry|unable|cannot|can't|can not)|i do not|i don't|as an ai|cannot (?:determine|"
                      r"provide|answer|assist|help)|unable to (?:determine|provide|answer))\b", re.IGNORECASE)


@dataclass
class Cleaned:
    text: str
    think: str            # "none" | "block" | "orphan_close" | "unclosed"


def clean(raw: str | None, opened_think: bool = False) -> Cleaned:
    """Rules 1-2: remove think blocks, then code-fence markers. opened_think: the rendered prompt itself ends inside an
    open `<think>` (a thinking-default chat template), so the reply starts inside that block."""
    text = ("<think>" if opened_think else "") + (raw or "")
    think = "none"
    if _THINK_BLOCK.search(text):
        text = _THINK_BLOCK.sub("", text)
        think = "block"
    if "</think>" in text:                       # closing tag of a block opened by the chat template in the prompt
        text = text.rsplit("</think>", 1)[1]
        think = "orphan_close"
    if "<think>" in text:                        # opened, never closed: the reply ended inside the thinking
        text = text.split("<think>", 1)[0]
        think = "unclosed"
    return Cleaned(_FENCE.sub("", text), think)


def json_objects(text: str) -> list[dict]:
    """Top-level JSON objects in reading order (rule 3). A '{' that does not start a valid object is skipped, so an
    object nested inside a malformed outer object can still be found."""
    dec = json.JSONDecoder()
    out, i = [], text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except (json.JSONDecodeError, ValueError, RecursionError):
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            out.append(obj)
            i = text.find("{", end)
        else:
            i = text.find("{", i + 1)
    return out


def last_object(raw: str | None, opened_think: bool = False) -> tuple[dict | None, Cleaned, int]:
    c = clean(raw, opened_think)
    objs = json_objects(c.text)
    return (objs[-1] if objs else None), c, len(objs)


def _no_object_category(raw: str | None, c: Cleaned) -> str:
    if not (raw or "").strip():
        return "empty_reply"
    if c.think == "unclosed":
        return "unclosed_think"
    if not c.text.strip():
        return "empty_after_think"
    try:
        json.loads(c.text.strip())
        return "no_json_object:non_object_json"        # e.g. a bare [x, y, w, h] or a bare string
    except (json.JSONDecodeError, ValueError, RecursionError):
        pass
    if _TAG_ANSWER.search(c.text):
        return "no_json_object:answer_tags"
    if "{" in c.text:
        return "no_json_object:malformed_json"
    if _REFUSAL.search(c.text):
        return "no_json_object:refusal"
    return "no_json_object:plain_text"


# --- Pass 1 ---------------------------------------------------------------------------------------------------------
@dataclass
class Pass1:
    status: str                          # "ok" or a failure category
    value: Any = None                    # the answer as decoded JSON (str, number, list ...)
    text: str | None = None              # the answer as it goes to the judge
    n_objects: int = 0
    think: str = "none"

    @property
    def ok(self) -> bool:
        return self.status == "ok"


KNOWN_ANSWER_KEYS = ("final_answer", "answer", "Final Answer", "final answer", "Answer")


def answer_text(value: Any) -> str | None:
    """The judged answer string: strings as they are (stripped); lists of strings joined with ', '; numbers and boxes as
    compact JSON. Interpretation: the official serialisation of non-string answers is not published."""
    if value is None or isinstance(value, bool) or isinstance(value, dict):
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return str(int(value)) if float(value).is_integer() else str(value)
    if isinstance(value, list):
        if not value:
            return None
        if all(isinstance(v, str) for v in value):
            parts = [v.strip() for v in value if v.strip()]
            return ", ".join(parts) or None
        return json.dumps(value)
    return None


def parse_pass1(raw: str | None, answer_key: str = "final_answer", opened_think: bool = False) -> Pass1:
    obj, c, n = last_object(raw, opened_think)
    if obj is None:
        return Pass1(_no_object_category(raw, c), n_objects=n, think=c.think)
    if answer_key not in obj:
        other = any(k in obj for k in KNOWN_ANSWER_KEYS if k != answer_key)
        status = "other_answer_key" if other else (
            "flat_metadata_object" if {k.replace("_", " ") for k in obj} & set(PASS2_FIELDS) else "missing_answer_key")
        return Pass1(status, n_objects=n, think=c.think)
    value = obj[answer_key]
    text = answer_text(value)
    if text is None:
        return Pass1("empty_answer", value=value, n_objects=n, think=c.think)
    return Pass1("ok", value=value, text=text, n_objects=n, think=c.think)


# --- detection --------------------------------------------------------------------------------------------------------
def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def boxes_from_answer(value: Any) -> tuple[list[tuple[float, float, float, float]], str]:
    """(boxes, status). [x, y, w, h] or [[x, y, w, h], ...] as JSON numbers; a string holding exactly such JSON is
    decoded first. Boxes with width or height <= 0 are dropped; anything else in the answer makes it invalid."""
    status = "ok"
    if isinstance(value, str):
        try:
            value = json.loads(value.strip())
            status = "ok:string_encoded"
        except (json.JSONDecodeError, ValueError):
            return [], "invalid_box"
    if isinstance(value, list) and len(value) == 4 and all(_num(v) for v in value):
        value = [value]
    if not (isinstance(value, list) and value and all(isinstance(b, list) and len(b) == 4 and all(_num(v) for v in b)
                                                      for b in value)):
        return [], "invalid_box"
    boxes = [tuple(float(v) for v in b) for b in value if b[2] > 0 and b[3] > 0]
    return (boxes, status) if boxes else ([], "invalid_box")


# --- Pass 2 ---------------------------------------------------------------------------------------------------------
@dataclass
class Pass2:
    status: str                                       # "ok" or a failure category for the whole reply
    values: dict[str, str | None] = field(default_factory=dict)    # requested field -> value (None: no credit)
    field_status: dict[str, str] = field(default_factory=dict)     # requested field -> ok | missing | unknown | empty ...
    n_objects: int = 0
    think: str = "none"

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def norm_key(k: str) -> str:
    """Rule 6: spaces and underscores are interchangeable; nothing else is normalised."""
    return re.sub(r"[ _]+", " ", k.strip())


def field_value(v: Any) -> tuple[str | None, str]:
    if v is None:
        return None, "empty"
    if isinstance(v, list):
        parts = [str(x).strip() for x in v if isinstance(x, (str, int, float)) and str(x).strip()]
        v = ", ".join(parts)
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        v = str(v)
    if not isinstance(v, str):
        return None, "invalid_value"
    s = v.strip()
    if not s:
        return None, "empty"
    if re.sub(r"[^a-z]", "", s.lower()) == "unknown":
        return None, "unknown"
    return s, "ok"


def parse_pass2(raw: str | None, fields: list[str] | tuple[str, ...], opened_think: bool = False) -> Pass2:
    """fields: the requested metadata fields (space or underscore form)."""
    req = {norm_key(f): f for f in fields}
    obj, c, n = last_object(raw, opened_think)
    empty = {f: None for f in fields}
    if obj is None:
        cat = _no_object_category(raw, c)
        return Pass2(cat, dict(empty), {f: cat for f in fields}, n, c.think)
    pm = obj.get("predicted_metadata")
    if pm is None:
        flat = bool({norm_key(k).lower() for k in obj} & {norm_key(f).lower() for f in fields})
        cat = "flat_metadata_object" if flat else "missing_predicted_metadata"
        return Pass2(cat, dict(empty), {f: cat for f in fields}, n, c.think)
    if not isinstance(pm, dict):
        return Pass2("predicted_metadata_not_object", dict(empty), {f: "predicted_metadata_not_object" for f in fields},
                     n, c.think)
    got = {}
    for k, v in pm.items():
        if isinstance(k, str):
            got.setdefault(norm_key(k), v)
    lower = {k.lower(): k for k in got}
    values, fstat = {}, {}
    for kk, f in req.items():
        if kk in got:
            values[f], fstat[f] = field_value(got[kk])
        else:
            values[f] = None
            fstat[f] = "key_case_mismatch" if kk.lower() in lower else "missing"
    return Pass2("ok", values, fstat, n, c.think)
