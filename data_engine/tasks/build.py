"""Turn a canonical record + its registry entry into ms-swift training samples (feat-013).

Canonical record (produced by adapters):
  {"dataset_id", "image": path, "labels": [native,...], "boxes": [[x,y,w,h],...] (stored frame, with "box_labels"),
   "mask": optional path to an HxW label map / binary mask, "mask_labels": [...], "count": optional int, "group": str}
Sample (one JSONL row, ms-swift format + our metadata):
  {"messages": [...], "images": [path], "task": ..., "dataset_id": ..., "mmbu_source_risk": ..., "container": ...,
   "thinking_branch": bool, "context_level": ...}
"""
from __future__ import annotations

import json
import math
import random
import re
from functools import lru_cache
from pathlib import Path

from data_engine.tasks import templates as T
from eval.harness_replica.prompts import DEV_CARD_SYSTEM, JSON_CONTAINERS, SUFFIX_DETECTION, SUFFIX_MULTI, SUFFIX_SINGLE

K_MAX_BOXES = 10
CONTAINER_WEIGHTS = {"tags": 0.35, "json": 0.45, "plain": 0.20}
CONTEXT_WEIGHTS = {"full": 0.88, "modality": 0.07, "none": 0.05}
THINKING_BRANCH_PROB = 0.2
PARAPHRASE_PROB = 0.5          # share of questions drawn from the linted Qwen paraphrase bank (stems_paraphrased.json)
META_FIELDS = ["body_part", "medical_domain", "modality", "specimen", "stain", "submodality"]
# Requested fields are listed (and answered) in the challenge brief's order, which the official Pass-2 prompt uses
# (eval.harness_replica.official_parse.PASS2_FIELDS). v8 sorted them alphabetically, and the 0.8B then nested the
# rationale inside predicted_metadata and dropped a brace (progress.md 2026-11-28).
BRIEF_META_ORDER = ["modality", "submodality", "specimen", "body_part", "stain", "medical_domain"]


def _choice_weighted(d: dict, rng: random.Random):
    k = list(d)
    return rng.choices(k, weights=[d[x] for x in k])[0]


@lru_cache(maxsize=1)
def _paraphrases() -> dict:
    p = Path(__file__).with_name("stems_paraphrased.json")
    return json.loads(p.read_text())["banks"] if p.exists() else {}


def _stem(bank: str, rng: random.Random) -> str:
    extra = _paraphrases().get(bank) or []
    s = rng.choice(extra) if extra and rng.random() < PARAPHRASE_PROB else rng.choice(getattr(T, bank))
    return re.sub(r"(?<!the )(?<!The )\bregion \{region\}", "the region {region}", s)


def _card(entry: dict, rec: dict | None = None) -> dict:
    """The card's metadata as one record's text sees it. When the record's class (its first image-level label, as in
    the metadata pass and render.sample_modality) overrides the modality with another one, its per_class_overrides
    modality and submodality (None if it gives none) replace the entry level, so the CT classes of an MRI-level entry
    (radimagenet_vqa_ct_mri_pathology) are not called MRI. Otherwise the entry level is returned unchanged, so an entry
    whose classes never override the modality renders as before (also where a class names a more specific
    submodality of the same modality, e.g. gastroscopy under white-light endoscopy: the metadata pass answers it)."""
    m = entry["metadata"]
    over = m.get("per_class_overrides")
    if not over or rec is None:
        return m
    over = over.get((rec.get("labels") or [None])[0]) or {}
    if (over.get("modality") or m.get("modality")) == m.get("modality"):
        return m
    return {**m, "modality": over["modality"], "submodality": over.get("submodality")}


def _sub(entry: dict, rec: dict | None = None) -> str:
    """Image-type phrase for templates: the submodality, or the modality for a documented taxonomy gap (the record's
    class override applied, _card)."""
    m = _card(entry, rec)
    return m.get("submodality") or m["modality"]


def pluralize(noun: str) -> str:
    """Plural for counting questions ('nucleus' -> 'nuclei', 'polyp' -> 'polyps', 'body' -> 'bodies')."""
    words = noun.split()
    w = words[-1]
    if w.endswith("us") and len(w) > 3:
        w = w[:-2] + "i"
    elif w.endswith("y") and len(w) > 1 and w[-2] not in "aeiou":
        w = w[:-1] + "ies"
    elif w.endswith(("s", "x", "z", "ch", "sh")):
        w = w + "es"
    else:
        w = w + "s"
    return " ".join(words[:-1] + [w])


def counting_objects(entry: dict, rec: dict) -> tuple[str, str]:
    """(objects, singular) for a counting question: registry task keys if given, else the record's box label."""
    from collections import Counter
    native = Counter(rec.get("box_labels") or rec.get("labels") or []).most_common(1)[0][0]
    singular = label_target(entry, native)
    return pluralize(singular), singular


def label_target(entry: dict, native: str) -> str:
    """Primary training target = the registry 'target' for this native label (cosmetic cleanup only)."""
    for lab in entry["labels"]:
        if lab["native"] == native:
            return lab["target"]
    raise KeyError(f"label {native!r} not in registry entry {entry['id']}")


def build_context(entry: dict, level: str, rng: random.Random, rec: dict | None = None) -> str:
    if level == "none":
        return ""
    if level == "modality":
        ctx = f"A {_card(entry, rec)['modality']} image"
    else:
        ctx = entry["question"]["context"]
    wrapper = rng.choices(T.CONTEXT_WRAPPERS, weights=T.CONTEXT_WRAPPER_WEIGHTS)[0]
    return wrapper.format(ctx=ctx.rstrip(". "))


def _assistant(rationale: str, answer: str, container: str, rng: random.Random, answer_is_json_value=None) -> str:
    if container == "tags":
        return f"{rationale}\n<answer>{answer}</answer>"
    if container.startswith("json:"):
        jc = next(c for c in JSON_CONTAINERS if c.name == container.split(":", 1)[1])
        value = answer_is_json_value if answer_is_json_value is not None else answer
        pairs = [(jc.answer_key, value), (jc.rationale_key, rationale)]
        if not jc.answer_first:
            pairs.reverse()
        return json.dumps(dict(pairs), ensure_ascii=False)
    return f"{rationale} Answer: {answer}"


def _instruction(kind: str, container: str) -> tuple[str | None, str]:
    """(system prompt or None, suffix appended to the question)."""
    if container == "tags":
        suffix = {"detection": SUFFIX_DETECTION, "grounded_mask": SUFFIX_MULTI}.get(kind, SUFFIX_SINGLE)
        return DEV_CARD_SYSTEM, suffix
    if container.startswith("json:"):
        from eval.harness_replica.prompts import TaskKind
        jc = next(c for c in JSON_CONTAINERS if c.name == container.split(":", 1)[1])
        tk = {"detection": TaskKind.DETECTION, "grounded_mask": TaskKind.SEG_MULTI}.get(kind, TaskKind.SINGLE)
        return "You are a medical vision-language assistant evaluating biomedical images.", jc.instruction(tk)
    return None, "Give a one-sentence rationale, then 'Answer:' followed by the answer."


def _pick_container(rng: random.Random) -> str:
    c = _choice_weighted(CONTAINER_WEIGHTS, rng)
    if c == "json":
        return "json:" + rng.choice(JSON_CONTAINERS).name
    return c


def _finalize(entry, rec, kind, question, rationale, answer, rng, json_value=None, container=None, system_ok=True):
    container = container or _pick_container(rng)
    system, suffix = _instruction(kind, container)
    use_system = system is not None and system_ok and rng.random() < 0.8
    msgs = ([{"role": "system", "content": system}] if use_system else [])
    msgs.append({"role": "user", "content": f"<image>{question}\n\n{suffix}"})
    body = _assistant(rationale, answer, container, rng, json_value)
    thinking = rng.random() < THINKING_BRANCH_PROB
    if thinking:  # non-empty think block: token-consistent with a stock thinking-default prompt ending "<think>\n"
        sub = _sub(entry, rec)
        body = "<think>\n" + rng.choice(T.THINK_SENTENCES).format(sub=sub) + "\n</think>\n\n" + body
    msgs.append({"role": "assistant", "content": body})
    return {"messages": msgs, "images": [rec["image"]], "task": kind, "dataset_id": entry["id"],
            "mmbu_source_risk": entry["mmbu_source_risk"], "container": container, "thinking_branch": thinking}


def ungrounded(entry, rec, rng) -> dict:
    level = _choice_weighted(CONTEXT_WEIGHTS, rng)
    q = entry["question"]
    sub = _sub(entry, rec)
    question = build_context(entry, level, rng, rec) + _stem("CLASSIFICATION_STEMS", rng).format(opt=q["options_name"], sub=sub)
    label = label_target(entry, rec["labels"][0])
    rationale = rng.choice(T.RATIONALE_CLS).format(sub=sub, label=label)
    s = _finalize(entry, rec, "ungrounded_classification", question, rationale, label, rng)
    s["context_level"] = level
    return s


def grounded(entry, rec, rng, kind: str) -> dict:
    """kind: grounded_box | grounded_mask. Both answer exactly one label, the registry target of the one outlined class
    (the box's label; the mask's one class, data_engine.render): the organizers judge a mask-grounded item as a single
    label (reply of 2026-12-04, docs/office_hours_log.md), so a view with several mask classes is refused. The prompt
    keeps the organizers' mask suffix (SUFFIX_MULTI, 'label or labels'), whose answer is then that one label."""
    level = _choice_weighted(CONTEXT_WEIGHTS, rng)
    q = entry["question"]
    phrases = T.REGION_PHRASES_BOX if kind == "grounded_box" else T.REGION_PHRASES_MASK
    question = build_context(entry, level, rng, rec) + _stem("GROUNDED_STEMS", rng).format(opt=q["options_name"], region=rng.choice(phrases))
    natives = rec["box_labels"][:1] if kind == "grounded_box" else sorted(set(rec["mask_labels"]))
    if len(natives) != 1:
        raise ValueError(f"{kind} answers exactly one label, got {natives!r} for {rec.get('relpath') or rec['image']}")
    answer = label_target(entry, natives[0])
    rationale = rng.choice(T.RATIONALE_GROUNDED).format(label=answer)
    s = _finalize(entry, rec, kind, question, rationale, answer, rng)
    s["context_level"] = level
    return s


def detection(entry, rec, rng, target_native: str) -> dict:
    level = _choice_weighted(CONTEXT_WEIGHTS, rng)
    target = label_target(entry, target_native)
    boxes = [b for b, l in zip(rec["boxes"], rec["box_labels"]) if l == target_native]
    boxes = sorted(boxes, key=lambda b: (-(b[2] * b[3]), b[1], b[0]))[:K_MAX_BOXES]   # area-desc, raster ties
    boxes = [[int(round(v)) for v in b] for b in boxes]
    answer = json.dumps(boxes[0] if len(boxes) == 1 else boxes).replace(",", ", ").replace(",  ", ", ")
    question = build_context(entry, level, rng, rec) + _stem("DETECTION_STEMS", rng).format(target=target)
    rationale = rng.choice(T.RATIONALE_DET).format(target=target)
    s = _finalize(entry, rec, "detection", question, rationale, answer, rng,
                  json_value=boxes[0] if len(boxes) == 1 else boxes)
    s["context_level"] = level
    return s


def counting(entry, rec, rng, objects: str, singular: str) -> dict:
    level = _choice_weighted(CONTEXT_WEIGHTS, rng)
    n = int(rec["count"])
    question = build_context(entry, level, rng, rec) + _stem("COUNTING_STEMS", rng).format(objects=objects)
    rationale = rng.choice(T.RATIONALE_COUNT).format(obj_singular=singular, objects=objects, n=n)
    s = _finalize(entry, rec, "counting", question, rationale, str(n), rng, json_value=n)
    s["context_level"] = level
    return s


# Pass-2 prompt styles: the official prompt (challenge brief, public copy of 2026-10-07) and, for robustness, the
# earlier containers. Before 2026-11-01 the weights were 0 / 0.4 / 0.35 / 0.25.
META_STYLES = ("official", "rationale_json", "fields_json", "tags")
# Default style weights (META_STYLES order; v7). A mixture overrides them with build_shards.MixConfig.meta_style_weights
# (v8, 2026-11-26: official only, because the v7 0.8B answered the official Pass-2 prompt in a flat format 3-5% of the
# time and such answers score 0).
OFFICIAL_META_WEIGHTS = [0.6, 0.15, 0.15, 0.1]


def check_meta_style_weights(weights) -> list[float]:
    """Pass-2 style weights as floats: one per META_STYLES entry, finite, non-negative, positive sum (ValueError
    otherwise)."""
    try:
        w = [float(x) for x in weights]
    except (TypeError, ValueError):
        w = None
    if w is None or len(w) != len(META_STYLES) or any(not math.isfinite(x) or x < 0 for x in w) or sum(w) <= 0:
        raise ValueError(f"meta style weights must be {len(META_STYLES)} finite non-negative numbers with a positive "
                         f"sum, in the order {', '.join(META_STYLES)}: got {weights!r}")
    return w
# Official Submission Guide: "A metadata field answered `unknown` scores 0". A training answer therefore never holds
# 'unknown' (or another no-value placeholder) as a field value: a field without a ground-truth value is left out of the
# requested list instead.
NO_VALUE = {"unknown", "n/a", "na", "not available", "not applicable", "unspecified", "not reported"}


def _gt_value(v):
    """The field's ground-truth value with no-value placeholders removed (None when nothing is left)."""
    if isinstance(v, (list, tuple)):
        vals = [x for x in v if _gt_value(x) is not None]
        return vals or None
    if v is None or (isinstance(v, str) and (not v.strip() or v.strip().lower() in NO_VALUE)):
        return None
    return v


def metadata(entry, rec, rng, vocab: dict | None = None, style_weights=None) -> dict:
    """Pass 2: image only (no question context); random subset of annotated fields; snake_case keys. Only fields with a
    ground-truth value are requested (never answered 'unknown'). style_weights: prompt-style weights in META_STYLES
    order (None: OFFICIAL_META_WEIGHTS); the style draw consumes the same random number whatever the weights."""
    meta = dict(entry["metadata"])
    native = (rec.get("labels") or [None])[0]
    meta.update((entry["metadata"].get("per_class_overrides") or {}).get(native, {}))
    meta = {f: _gt_value(meta.get(f)) for f in META_FIELDS}
    available = [f for f in META_FIELDS if meta[f] is not None]
    if not available:
        raise ValueError(f"{entry['id']}: no metadata field has a ground-truth value")
    k = rng.randint(max(1, len(available) - 2), len(available))
    fields = sorted(rng.sample(available, k), key=BRIEF_META_ORDER.index)   # brief order, as the official Pass-2 prompt lists them
    intro = _stem("METADATA_INTRO", rng).format(fields=", ".join(fields))
    if vocab and rng.random() < 0.28:  # candidate-value lists, in case the official prompt provides vocabularies
        intro += " " + " ".join(f"Allowed {f} values: {', '.join(v for v in vocab[f] if _gt_value(v) is not None)}."
                                for f in fields if f in vocab)
    values = {f: (", ".join(meta[f]) if isinstance(meta[f], list) else meta[f]) for f in fields}
    rationale = rng.choice(T.RATIONALE_META)
    keys = ", ".join(f'"{f}"' for f in fields)
    weights = OFFICIAL_META_WEIGHTS if style_weights is None else check_meta_style_weights(style_weights)
    style = rng.choices(list(META_STYLES), weights=weights)[0]
    if style == "official":                 # the challenge brief's Pass-2 prompt and JSON schema, verbatim
        from eval.metadata_eval import OFFICIAL_PASS2
        words = [f.replace("_", " ") for f in fields]
        answer = json.dumps({"predicted_metadata": {w: values[f] for w, f in zip(words, fields)},
                             "perception_rationale": rationale}, ensure_ascii=False)
        msgs = [{"role": "user", "content": "<image>" + OFFICIAL_PASS2.format(fields=", ".join(words))},
                {"role": "assistant", "content": answer}]
        return {"messages": msgs, "images": [rec["image"]], "task": "metadata", "dataset_id": entry["id"],
                "mmbu_source_risk": entry["mmbu_source_risk"], "container": "json:metadata_official",
                "thinking_branch": False, "context_level": "none"}
    if style == "rationale_json":
        order = list(fields) + ["rationale"] if rng.random() < 0.5 else ["rationale"] + list(fields)
        answer = json.dumps({key: (values[key] if key != "rationale" else rationale) for key in order}, ensure_ascii=False)
        instruction = f'Respond with a single JSON object containing exactly these keys: {keys}, "rationale". Output only the JSON object.'
        container = "json:metadata"
    elif style == "fields_json":            # no rationale key: the object must end after the requested fields
        answer = json.dumps({f: values[f] for f in fields}, ensure_ascii=False)
        instruction = rng.choice(T.METADATA_FIELDS_ONLY_INSTR).format(keys=keys)
        container = "json:metadata_fields"
    else:
        answer = f"{rationale}\n<answer>{json.dumps({f: values[f] for f in fields}, ensure_ascii=False)}</answer>"
        instruction = rng.choice(T.METADATA_TAGS_INSTR).format(keys=keys)
        container = "tags:metadata"
    msgs = [{"role": "user", "content": f"<image>{intro}\n\n{instruction}"}, {"role": "assistant", "content": answer}]
    return {"messages": msgs, "images": [rec["image"]], "task": "metadata", "dataset_id": entry["id"],
            "mmbu_source_risk": entry["mmbu_source_risk"], "container": container, "thinking_branch": False,
            "context_level": "none"}
