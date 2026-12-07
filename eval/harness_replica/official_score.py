"""Scoring on top of the official parser (official_parse): Pass-1 correctness and Pass-2 field credit.

Pass 1 (answer score a_i): detection by IoU >= 0.5 in code (max IoU over predicted x ground-truth boxes); every other
task by the judge (local replica of the official judge, verbatim dev-card v3 prompt; scoring.judge_prompt_v3), with a
normalized exact match (or a documented synonym, where the item lists them) counted as correct without a judge call, as
eval.pilot_report does. The judge sees only the extracted answer, never the rationale. Mask-grounded items follow the
same rule: the organizers judge them as a single label per item (reply of 2026-12-04), so an answer listing several
labels is never an exact match (it used to be when it equalled the gold label set).

Pass 2 (field credit m_ik): the official metadata judge is an LLM whose prompt is not published; this is the
deterministic proxy used for MSV and dev (eval.metadata_eval, eval.strict_rescore, sanity.dev_score): single-valued
fields match the gold value or one of its documented taxonomy synonyms (data_engine/registry/taxonomy.yaml) after
normalisation; the multi-valued medical domain earns the Jaccard index of the value sets. Following the organizers'
ruling of 2026-12-04 ("more specific is ok but not broader"), a documented narrower value of the gold value also
matches (eval.harness_replica.meta_narrower: one table with provenance), a broader one never does; the RL reward
(train.rewards) keeps exact matching. It underestimates the judge where the gold wording differs from our vocabulary
without a documented synonym, so use it for comparisons between checkpoints, not as an absolute estimate.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from eval.harness_replica.official_parse import Pass1, boxes_from_answer
from eval.harness_replica.prompts import TaskKind, route_task
from eval.harness_replica.scoring import detection_correct, judge_prompt_v3

TAXONOMY_PATH = Path(__file__).resolve().parents[2] / "data_engine" / "registry" / "taxonomy.yaml"
MULTI_FIELDS = {"medical_domain"}


def snake(field: str) -> str:
    return "_".join(field.strip().replace("_", " ").split())


def norm_answer(s: str) -> str:
    from eval.harness_replica.score import _norm
    return _norm(s)


# --- Pass 1 -----------------------------------------------------------------------------------------------------------
def needs_judge(item: dict, p1: Pass1) -> bool:
    """A judge verdict is needed when the answer parsed, the task is not detection and no exact match decides it."""
    return p1.ok and route_task(item["task"]) is not TaskKind.DETECTION and not exact_match(item, p1)


def exact_match(item: dict, p1: Pass1) -> bool:
    if not p1.ok:
        return False
    # every label item, mask-grounded ones included: one label per item (organizer reply 2026-12-04); a list is no match
    accepted = {norm_answer(str(item["answer"]))} | {norm_answer(s) for s in item.get("synonyms", [])}
    return norm_answer(p1.text) in accepted


def judge_prompt(item: dict, p1: Pass1) -> str:
    return judge_prompt_v3(item.get("options", []), item.get("question", ""), str(item["answer"]), p1.text)


def pass1_correct(item: dict, p1: Pass1, verdict: int | None) -> bool:
    """a_i in {0, 1}. verdict: the judge's verdict on judge_prompt(item, p1) (None if not judged)."""
    if not p1.ok:
        return False
    if route_task(item["task"]) is TaskKind.DETECTION:
        boxes, _ = boxes_from_answer(p1.value)
        return detection_correct(boxes, [tuple(b) for b in item.get("gt_boxes", [])])
    return exact_match(item, p1) or verdict == 1


class VerdictCache:
    """Judge verdicts keyed by the exact judge prompt (the judge is greedy, so the same prompt gets the same verdict).
    Filled from stored (judge_requests.jsonl, verdicts.jsonl) pairs, aligned by item id."""

    def __init__(self):
        self.by_prompt: dict[str, int | None] = {}

    def add_files(self, requests: Path, verdicts: Path) -> int:
        if not (requests.exists() and verdicts.exists()):
            return 0
        v = {d["id"]: d.get("verdict") for d in map(json.loads, open(verdicts))}
        n = 0
        for r in map(json.loads, open(requests)):
            if r["id"] in v and v[r["id"]] is not None:
                self.by_prompt[r["prompt"]] = v[r["id"]]
                n += 1
        return n

    def get(self, prompt: str) -> int | None:
        return self.by_prompt.get(prompt)


# --- Pass 2 -----------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _taxonomy_groups() -> dict[str, dict[str, frozenset]]:
    import yaml
    from train.rewards import norm
    tax = yaml.safe_load(TAXONOMY_PATH.read_text())
    out = {}
    for field, key in (("modality", "modalities"), ("submodality", "submodalities")):
        groups = {}
        for k, v in tax[key].items():
            members = frozenset(norm(x) for x in [k, *(v or {}).get("synonyms", [])])
            for m in members:
                groups[m] = groups.get(m, frozenset()) | members
        out[field] = groups
    return out


def expand_variants(field: str, parts: list[str]) -> list[str]:
    """Gold parts plus their documented taxonomy synonyms (modality / submodality only)."""
    from train.rewards import norm
    groups = _taxonomy_groups().get(snake(field), {})
    out = []
    for p in parts:
        out.append(p)
        out.extend(sorted(groups.get(norm(p), ())))
    return out


def meta_field_credit(field: str, value: str | list | None, variants: list[str], narrower: bool = True) -> float:
    """Per-field credit (eval.metadata_eval.score_one scores every field with it). variants: the gold value(s) and
    their documented synonyms. A value matches a variant after normalisation or, with narrower (the organizers' ruling
    of 2026-12-04: more specific is ok but not broader), when it is a documented narrower value of one
    (meta_narrower.narrower_values); narrower=False is the exact rule used before the ruling. medical_domain -> Jaccard
    index of the value sets, a narrower value counting as the gold value it refines; other fields -> 1 if the value (or
    any item of a list value; the strict parser joins lists into one string) matches. value None (missing / unknown /
    empty / unparsable) -> 0."""
    from eval.harness_replica.meta_narrower import lift_to_gold, narrower_values
    from train.rewards import _value_set, norm
    if value is None:
        return 0.0
    f = snake(field)
    if f in MULTI_FIELDS:
        got, want = _value_set(value), _value_set(variants)
        if narrower:
            got = lift_to_gold(f, got, want)
        return len(got & want) / len(got | want) if got | want else 0.0
    accepted = {norm(x) for x in variants}
    if narrower:
        accepted |= {n for x in variants for n in narrower_values(f, x)}
    return 1.0 if {norm(x) for x in (value if isinstance(value, list) else [value])} & accepted else 0.0


# --- Pass 2 with the local judge (the official metadata judge is an LLM; its prompt is not published) ----------------
# Follows the organizers' ruling of 2026-12-04 (docs/office_hours_log.md): "Metadata is not exact matching and more
# specific is ok but not broader. It is generally lenient." A more specific value within the true value earns 1, a
# broader one 0. Until 2026-12-06 the prompt asked for the same specificity and gave 0 to a narrower value
# (eval.judge.field_judge_check.FIELD_JUDGE_V1 keeps that text for comparison). Verdicts are cached by the exact prompt,
# so a change here makes dev_score judge-meta judge every field again.
FIELD_JUDGE = """You are a careful biomedical metadata judge.

You are grading, not answering. Never supply a value yourself. Grade only the text given.

Metadata field: {field}
TRUE VALUE: {true_value}
MODEL VALUE: {model_value}

Output rules:
- Output exactly one line.
- Format: Rationale: <brief rationale> [RESULT] <0 or 1>
- No markdown, JSON, or extra text.

[RESULT] 1 only if the MODEL VALUE names the same {field} as the TRUE VALUE (the same concept, or an unambiguous
synonym, abbreviation or spelling variant of it) or a more specific {field} within the TRUE VALUE (a part or subtype
of it, or a specimen type of the TRUE VALUE's organism; for example TRUE "chest", MODEL "lung"; TRUE "homo sapiens",
MODEL "human tissue"; TRUE "obstetrics and gynecology", MODEL "gynecology"). When the TRUE VALUE lists alternatives
separated by " | ", matching one of them is enough. When the TRUE VALUE lists several values separated by commas, the
MODEL VALUE must name the same values (each one the same or more specific).
[RESULT] 0 for a broader value (for example TRUE "lung", MODEL "chest"), a related-but-different value, a hedged
MODEL VALUE that offers alternatives ("A or B", "either A or B"; 0 even when one of them matches), or "unknown".

Now output exactly one line:
Rationale:"""


def field_judge_prompt(field: str, true_value: str, model_value: str) -> str:
    return FIELD_JUDGE.format(field=field.replace("_", " "), true_value=true_value, model_value=model_value)


# Hedge pre-filter of the field judge (added 2026-12-07). docs/compliance.md section 7: a list or a hedge scores 0, and
# FIELD_JUDGE asks for 0 on a hedged MODEL VALUE that offers alternatives, but the local judge does not always follow it
# (the synthetic check of 2026-12-06 judged 'ophthalmology or neurology' for 'ophthalmology' 1). Such a value scores 0
# without a judge call: ' or ' or ' / ' between words, 'and/or', 'either', 'possibly' (so 'or possibly'), or a
# parenthetical alternative ('ct (or mri)', 'lung (possibly heart)', 'ct (mri?)'). A parenthetical that only spells
# out or abbreviates the value ('computed tomography (ct)') is not a hedge, nor is a comma list (the judge's list rule)
# or a slash inside a word ('ob/gyn').
HEDGE = re.compile(
    r"\S\s+or\s+\S"                                                       # 'ct or mri'
    r"|\S\s+/\s+\S"                                                       # 'ct / mri'
    r"|\band\s*/\s*or\b"                                                  # 'and/or'
    r"|\beither\b|\bpossibly\b"                                           # 'either ... or ...', '..., possibly ...'
    r"|\(\s*(?:or|either|possibly|maybe|perhaps|alternatively|versus|vs)\b"  # 'ct (or mri)'
    r"|\([^()]*\w[^()]*\?\s*\)",                                          # 'ct (mri?)'
    re.IGNORECASE)


def hedged_value(value: str | list | None) -> bool:
    """True when a Pass-2 MODEL VALUE offers alternatives (HEDGE); such a value scores 0 without a judge call."""
    if value is None:
        return False
    text = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
    return HEDGE.search(" ".join(text.split())) is not None


def parse_field_verdict(text: str | None) -> int | None:
    """Verdict of a FIELD_JUDGE reply: '[RESULT] 0/1' at the end (scoring.parse_judge_verdict), or a bare trailing
    '[0]' / '[1]', which the local judge often writes for this prompt; None if neither."""
    import re

    from eval.harness_replica.scoring import parse_judge_verdict
    last = (text or "").strip().splitlines()[-1] if (text or "").strip() else ""
    v = parse_judge_verdict(last)
    if v is None:
        m = re.search(r"\[\s*([01])\s*\]\s*$", last)
        v = int(m.group(1)) if m else None
    return v
