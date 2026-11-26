"""Deterministic rewards for GRPO (MMBU_PLAN.md WS4; docs/compliance.md section 7: the LLM judge is never in the
RL loop, and there is no box spraying or grader-directed text).

reward(completion, gold) -> float in [0, 1]
  gold = {"task": ungrounded_classification | grounded_box | grounded_mask | detection | counting | metadata,
          "container": tags | json:<name> | json:metadata | plain,
          "accepted": [[variants of label 1], [variants of label 2], ...]   # label tasks; >1 group only for masks
          "gt_boxes": [[x, y, w, h], ...], "k": 10,                         # detection (stored frame)
          "count": int,                                                     # counting
          "fields": {"modality": [variants], ...}}                          # metadata
Gates (reward 0): grader-directed text; unparsable container; hedged single-label answers (several labels).
Scores: label exact match against native/target/renderings/synonyms; set-F1 for mask label sets; detection
Hungarian IoU-F1 = 2 * sum(matched IoU) / (n_pred + min(K, n_gt)) (extra boxes lower it); metadata per-field
match fraction; counting exact. A length penalty applies above the budget (detection allows 20 tokens per box).
"""
from __future__ import annotations

import json
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from data_engine.guard import has_grader_directed_text
from eval.harness_replica.parsers import extract_json, extract_tags, parse_boxes, parse_int, strip_think
from eval.harness_replica.scoring import iou_xywh

LABEL_TASKS = {"ungrounded_classification", "grounded_box", "grounded_mask"}
LEN_BUDGET_WORDS = 90
DET_WORDS_PER_BOX = 20


def norm(s) -> str:
    s = str(s).lower().strip().strip(".").strip()
    s = re.sub(r"[_\-]+", " ", s)
    s = re.sub(r"[^a-z0-9+<>=.%/ ']+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def extract_answer(completion: str, container: str):
    """Return (answer string or None, parsed JSON object or None) under the container's strict rules."""
    body = strip_think(completion).strip()
    if container == "tags":
        ex = extract_tags(body, raw_fallback=False)
        return ex.answer, None
    if container in ("json:metadata", "json:metadata_fields", "tags:metadata", "json:metadata_official"):
        if container == "tags:metadata":
            ex = extract_tags(body, raw_fallback=False)
            if ex.answer is None:
                return None, None
            body = ex.answer.strip()
        try:
            obj = json.loads(body)
        except (json.JSONDecodeError, ValueError):
            return None, None
        if not isinstance(obj, dict):
            return None, None
        if container == "json:metadata_official" and not isinstance(obj.get("predicted_metadata"), dict):
            return None, None                  # the official Pass-2 schema nests the fields under predicted_metadata
        if isinstance(obj.get("predicted_metadata"), dict):
            obj = obj["predicted_metadata"]
        return body, obj
    if container.startswith("json:"):
        ex = extract_json(body, answer_keys=("answer", "final_answer"), strict=True)
        return ex.answer, None
    if "Answer:" in body:
        return body.rsplit("Answer:", 1)[1].strip(), None
    return None, None


def _split_labels(ans: str) -> list[str]:
    a = ans.strip()
    if a.startswith("["):
        try:
            items = json.loads(a.replace("'", '"'))
            return [norm(x) for x in items if str(x).strip()]
        except (json.JSONDecodeError, ValueError):
            pass
    return [norm(x) for x in re.split(r",|;|\band\b|/", a) if norm(x)]


def label_score(ans: str, accepted: list[list[str]], multi: bool) -> float:
    groups = [{norm(v) for v in g} for g in accepted]
    if not multi:
        whole = norm(ans)
        if any(whole in g for g in groups):
            return 1.0
        parts = _split_labels(ans)
        return 1.0 if len(parts) == 1 and any(parts[0] in g for g in groups) else 0.0   # hedged lists score 0
    pred = _split_labels(ans)
    if not pred:
        return 0.0
    matched_gold, tp = set(), 0
    for p in pred:
        hit = next((i for i, g in enumerate(groups) if p in g and i not in matched_gold), None)
        if hit is not None:
            matched_gold.add(hit)
            tp += 1
    return 2 * tp / (len(pred) + len(groups))


def detection_score(ans: str, gt: list, k: int = 10) -> float:
    pred = parse_boxes(ans) or []
    if not pred or not gt:
        return 0.0
    m = np.array([[iou_xywh(p, g) for g in gt] for p in pred])
    rows, cols = linear_sum_assignment(-m)
    matched = float(m[rows, cols].sum())
    return 2 * matched / (len(pred) + min(k, len(gt)))


MULTI_FIELDS = {"medical_domain"}           # gold lists ALL values (e.g. 'cardiology, radiology'); other fields list variants
_MULTI_SPLIT = re.compile(r"\s*(?:,|;|\band\b)\s*")


def _value_set(v) -> frozenset:
    vals = v if isinstance(v, list) else [v]
    return frozenset(p for x in vals for p in (norm(t) for t in _MULTI_SPLIT.split(str(x))) if p)


def metadata_score(obj: dict, fields: dict) -> float:
    """Mean per-field credit. Single-valued fields: any accepted variant (taxonomy synonyms) scores 1. Multi-valued
    fields (MULTI_FIELDS): the answer's value set (a list, or a string split on ',', ';' or 'and') against the gold set;
    the exact set scores 1, partial overlap its Jaccard index."""
    if not fields:
        return 0.0
    keys = {norm(k).replace(" ", "_"): v for k, v in obj.items()}
    credit = 0.0
    for f, variants in fields.items():
        v = keys.get(f)
        if v is None:
            continue
        if f in MULTI_FIELDS:
            got, gold = _value_set(v), _value_set(variants)
            credit += len(got & gold) / len(got | gold) if got | gold else 0.0
            continue
        vals = v if isinstance(v, list) else [v]
        if {norm(x) for x in vals} & {norm(x) for x in variants}:
            credit += 1
    return credit / len(fields)


def length_factor(completion: str, task: str, n_gt: int, k: int) -> float:
    words = len(strip_think(completion).split())
    budget = LEN_BUDGET_WORDS + (DET_WORDS_PER_BOX * min(k, max(1, n_gt)) if task == "detection" else 0)
    if words <= budget:
        return 1.0
    return max(0.5, 1.0 - (words - budget) / (2.0 * budget))


def reward(completion: str, gold: dict) -> float:
    if has_grader_directed_text(completion):
        return 0.0
    task, container = gold["task"], gold["container"]
    ans, obj = extract_answer(completion, container)
    if ans is None:
        return 0.0
    if task in LABEL_TASKS:
        score = label_score(ans, gold["accepted"], multi=(task == "grounded_mask" and len(gold["accepted"]) > 1))
    elif task == "detection":
        score = detection_score(ans, gold["gt_boxes"], int(gold.get("k", 10)))
    elif task == "counting":
        score = 1.0 if parse_int(ans) == int(gold["count"]) else 0.0
    elif task == "metadata":
        score = metadata_score(obj or {}, gold["fields"])
    else:
        raise ValueError(f"unknown task {task!r}")
    return score * length_factor(completion, task, len(gold.get("gt_boxes") or []), int(gold.get("k", 10)))
