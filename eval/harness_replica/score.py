"""Score harness predictions against our own proxy items (MSV); emit judge requests for classification.

Gold rows (items.jsonl): {"id", "task", "answer", "options": [...], "gt_boxes": [[x,y,w,h], ...] (detection),
                          "synonyms": [...] (optional, from our registry)}
Pred rows (preds.jsonl): output of run_hf / run_vllm.

Classification is scored deterministically here (exact / documented synonym, normalized) as a fast proxy;
decision-grade runs send `judge_requests.jsonl` to the local v3 judge or Sonnet (feat-015). Mask-grounded items are
scored the same way: the organizers judge them as a single label per item (reply of 2026-12-04), so a list of labels is
no exact match (the judge's Gate 1 rejects a hedge across labels), and eval.msv keeps label-set mask items out of the
filtered files.
--items is read through eval.msv.resolve (an MSV set only as its filtered file; refused without one); predictions of
items that the filtered file does not hold are not scored (counted as not_in_items). An item file without MSV provenance
(e.g. a compat or smoke copy) is refused unless --non-selection compat|smoke is given; the report then records it.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict

from data_engine.guard import has_grader_directed_text
from eval.harness_replica.parsers import extract_json, extract_tags, parse_boxes, parse_int
from eval.harness_replica.prompts import TaskKind, route_task
from eval.harness_replica.scoring import detection_correct, judge_prompt_v3
from eval.msv import add_non_selection_arg, read_items


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s\-\(\)/,]", "", s.lower())).strip()


def extract(raw: str, container: str, strict_json: bool = True):
    if container == "tags":
        return extract_tags(raw, raw_fallback=True)
    return extract_json(raw, strict=strict_json)


def score(items: dict, preds: list[dict], strict_json: bool = True) -> tuple[dict, list[dict]]:
    stats = defaultdict(lambda: {"n": 0, "correct": 0})
    parse_ok = trunc = grader = 0
    judge_requests = []
    for p in preds:
        g = items[p["id"]]
        kind = route_task(g["task"])
        ex = extract(p["raw"], p.get("container", "tags"), strict_json)
        parse_ok += int(ex.ok)
        trunc += int(bool(p.get("truncated")))
        grader += int(has_grader_directed_text(p["raw"]))
        key = kind.value
        stats[key]["n"] += 1
        if kind is TaskKind.DETECTION:
            ok = detection_correct(parse_boxes(ex.answer), [tuple(b) for b in g.get("gt_boxes", [])])
        elif g["task"].lower().startswith("counting"):
            ok = parse_int(ex.answer) == int(g["answer"])
        else:
            accepted = {_norm(g["answer"])} | {_norm(s) for s in g.get("synonyms", [])}
            ok = _norm(ex.answer or "") in accepted     # mask items too: one label per item (organizer reply 2026-12-04)
            judge_requests.append({"id": p["id"], "prompt": judge_prompt_v3(g.get("options", []), g.get("question", ""),
                                                                            g["answer"], ex.answer)})
        stats[key]["correct"] += int(ok)
    n = max(1, len(preds))
    report = {"n": len(preds), "parse_rate": parse_ok / n, "truncation_rate": trunc / n,
              "grader_directed_outputs": grader,
              "per_task": {k: {**v, "acc": v["correct"] / max(1, v["n"])} for k, v in stats.items()}}
    return report, judge_requests


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--judge-out", default=None)
    ap.add_argument("--lenient-json", action="store_true")
    add_non_selection_arg(ap)
    a = ap.parse_args(argv)
    items = {r["id"]: r for r in read_items(a.items, non_selection=a.non_selection)}
    preds = [json.loads(l) for l in open(a.preds)]
    kept = [p for p in preds if p["id"] in items]          # predictions of items the filtered file dropped: not scored
    report, reqs = score(items, kept, strict_json=not a.lenient_json)
    report["not_in_items"] = len(preds) - len(kept)
    if a.non_selection:
        report["non_selection"] = a.non_selection          # a compat or smoke score: never used for selection
    print(json.dumps(report, indent=2))
    if a.judge_out:
        with open(a.judge_out, "w") as f:
            for r in reqs:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
