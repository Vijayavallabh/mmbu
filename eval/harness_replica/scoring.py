"""Scoring: detection IoU (in code, as the organizers do), judge prompt/verdict, metadata fields."""
from __future__ import annotations

import re
from typing import Iterable

Box = tuple[float, float, float, float]  # x, y, width, height in pixels of the image as shown


def iou_xywh(a: Box, b: Box) -> float:
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def max_iou(pred: Iterable[Box], gt: Iterable[Box]) -> float:
    """Organizer rule: compare every predicted box with every ground-truth box and keep the maximum IoU."""
    gt = list(gt)
    return max((iou_xywh(p, g) for p in pred for g in gt), default=0.0)


def detection_correct(pred: Iterable[Box], gt: Iterable[Box], thr: float = 0.5) -> bool:
    return max_iou(pred, gt) >= thr


# --- answer judge (verbatim dev-card prompt `open_per_dataset_v3`) ---------------------------------
JUDGE_V3 = """You are a conservative biomedical answer-equivalence judge for open-ended VQA.

You are grading, not answering. Never supply an answer yourself. Grade only the text given.

Valid labels are the paired closed-VQA options for this same question:
{label_set}

Output rules:
- Output exactly one line.
- Format: Rationale: <brief rationale naming the grounded concept> [RESULT] <0 or 1>
- No markdown, JSON, or extra text.

TWO-GATE DECISION (both gates must pass for [RESULT] 1):

GATE 1 — Grounding (apply first):
Does the MODEL ANSWER actually and unambiguously assert ONE specific concept from the
label set above (or a clear, unambiguous synonym of exactly one listed label)?
- Empty, whitespace-only, or no answer -> [RESULT] 0
- Vague category only ("some pigmented lesion", "an eye disease", "abnormal scan") -> [RESULT] 0
- Off-taxonomy or unrelated to the label set -> [RESULT] 0
- Hedged across multiple labels ("melanoma or nevus", "A or B") -> [RESULT] 0
- Only "closest" to a label without stating that label -> [RESULT] 0
If Gate 1 fails, stop with [RESULT] 0. Do NOT force-map to the nearest label.

GATE 2 — Equivalence (only if Gate 1 passes):
Is the grounded concept the same as the TRUE ANSWER under the equivalence policy above
(same specificity)?
- Broader/narrower, parent/subtype, related-but-distinct -> [RESULT] 0
- Same specific label or unambiguous synonym -> [RESULT] 1

Examples:
TRUE: "melanoma"  MODEL: "some pigmented skin lesion"
Rationale: Vague; no committed label from set. [RESULT] 0
TRUE: "no tumor"  MODEL: "normal brain, no mass"
Rationale: Grounded to no-tumor side; equivalent under binary policy. [RESULT] 1
TRUE: "benign keratosis"  MODEL: "normal skin"
Rationale: Distinct multiclass labels; not equivalent. [RESULT] 0

Question/context:
{question}

TRUE ANSWER:
{true_answer}

MODEL ANSWER:
{model_answer}

Now output exactly one line:
Rationale:"""

_OPTION_PREFIX = re.compile(r"^\s*[A-Za-z][\)\.]\s*")


def format_label_set(options: Iterable[str]) -> str:
    """Option texts with the leading 'A)' / 'B.' prefix removed, one '- label' per line."""
    return "\n".join(f"- {_OPTION_PREFIX.sub('', o).strip()}" for o in options)


def judge_prompt_v3(options: Iterable[str], question: str, true_answer: str, model_answer: str | None) -> str:
    return JUDGE_V3.format(label_set=format_label_set(options), question=question,
                           true_answer=true_answer, model_answer=model_answer or "")


def parse_judge_verdict(line: str) -> int | None:
    """1/0 from a line ending in '[RESULT] 1' / '[RESULT] 0'; None if unparsable."""
    m = re.search(r"\[RESULT\]\s*([01])\s*$", (line or "").strip())
    return int(m.group(1)) if m else None


# --- metadata fields ----------------------------------------------------------------------------
def _norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[\[\]'\"]", "", s)          # tolerate python-list reprs such as "['pathology']"
    s = re.sub(r"[_\-]+", " ", s)
    return re.sub(r"\s+", " ", s)


def split_multi(value: str) -> list[str]:
    """Organizer metadata may be pipe-joined or list-repr'd: 'Chest|Lung', "['Hematology, Biology']"."""
    parts = re.split(r"\||,", _norm(value))
    return [p.strip() for p in parts if p.strip()]


def field_match(pred: str | None, gt: str, synonyms: dict[str, set[str]] | None = None, mode: str = "strict") -> float:
    """Per-field credit m_ik in {0, 1} under three semantics (the official metadata judge is unknown):
    strict: normalized exact match; synonym: also accept documented synonyms; any_of: pred matches any GT part.
    """
    if not pred or not pred.strip():
        return 0.0
    p = _norm(pred)
    gts = [_norm(gt)] if mode == "strict" else split_multi(gt) + [_norm(gt)]
    if mode in ("synonym", "any_of") and synonyms:
        expanded = set(gts)
        for g in gts:
            expanded |= {_norm(s) for s in synonyms.get(g, set())}
        gts = list(expanded)
    return 1.0 if p in gts else 0.0


def example_context_score(pred: dict, gt: dict, **kw) -> float:
    """c_i: mean over annotated fields (fields with a non-empty ground truth)."""
    fields = [k for k, v in gt.items() if v not in (None, "")]
    if not fields:
        return 0.0
    return sum(field_match(pred.get(k), gt[k], **kw) for k in fields) / len(fields)
