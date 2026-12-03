"""Per-item correctness and paired run comparisons on MSV items (feat-018 pilot, MMBU_PLAN.md section 8).

  uv run python -m eval.pilot_report --items /home/prachh/work/mmbu/msv/v1cu/items_f_f2.jsonl \
      --run base=<preds.jsonl>[,<verdicts.jsonl>] --run instruct=<preds.jsonl>[,<verdicts.jsonl>] [--boot 2000]

--items is read through eval.msv.resolve: an MSV set only as its filtered file (<stem>_f2.jsonl), refused without one
(docs/compliance.md section 1); predictions of items outside the filtered file are not scored. An item file without MSV
provenance is refused unless --non-selection compat|smoke is given (recorded in the report).

Correctness per item, as eval.harness_replica.score decides it, plus the judge:
  detection         max IoU >= 0.5 against the GT boxes (scoring.detection_correct)
  mask (multi)      normalized label-set equality, else the judge verdict
  other label items exact or documented-synonym match, else the judge verdict (local v3 judge, keyed by item id)
Reports, per run: parse rate, truncation, accuracy per task kind and overall; and for every run after the first, the
paired difference to the first run on the shared items with a bootstrap 95% interval (resampling items).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict

from eval.harness_replica.parsers import parse_boxes
from eval.harness_replica.prompts import TaskKind, route_task
from eval.harness_replica.score import _norm, extract
from eval.harness_replica.scoring import detection_correct
from eval.msv import add_non_selection_arg, read_items


def item_correct(item: dict, pred: dict, verdict: int | None) -> tuple[bool, bool]:
    """(correct, parsed) for one prediction."""
    ex = extract(pred["raw"], pred.get("container", "tags"), True)
    kind = route_task(item["task"])
    if kind is TaskKind.DETECTION:
        return detection_correct(parse_boxes(ex.answer), [tuple(b) for b in item.get("gt_boxes", [])]), ex.ok
    ans = _norm(ex.answer or "")
    if kind is TaskKind.SEG_MULTI:
        pred_set = {_norm(x) for x in (ex.answer or "").split(",") if x.strip()}
        gold_set = {_norm(x) for x in item["answer"].split(",") if x.strip()}
        ok = bool(pred_set) and pred_set == gold_set
    else:
        ok = ans in {_norm(item["answer"])} | {_norm(s) for s in item.get("synonyms", [])}
    return ok or verdict == 1, ex.ok


def kind_of(item: dict) -> str:
    return re.split(r"\s*\|\s*", item["task"])[0].strip()


def evaluate(items: dict, preds_path: str, verdicts_path: str | None) -> dict[str, dict]:
    verdicts = {}
    if verdicts_path:
        verdicts = {d["id"]: d.get("verdict") for d in map(json.loads, open(verdicts_path))}
    out = {}
    for line in open(preds_path):
        p = json.loads(line)
        if p["id"] not in items:
            continue
        ok, parsed = item_correct(items[p["id"]], p, verdicts.get(p["id"]))
        out[p["id"]] = {"ok": ok, "parsed": parsed, "truncated": bool(p.get("truncated")), "kind": kind_of(items[p["id"]])}
    return out


def summary(res: dict[str, dict]) -> dict:
    by = defaultdict(list)
    for r in res.values():
        by[r["kind"]].append(r["ok"])
    n = max(1, len(res))
    return {"n": len(res), "accuracy": sum(r["ok"] for r in res.values()) / n,
            "parse_rate": sum(r["parsed"] for r in res.values()) / n,
            "truncation_rate": sum(r["truncated"] for r in res.values()) / n,
            "per_kind": {k: {"n": len(v), "acc": sum(v) / len(v)} for k, v in sorted(by.items())}}


def paired_diff(a: dict, b: dict, boot: int = 2000, seed: int = 0) -> dict:
    ids = sorted(set(a) & set(b))
    d = [int(b[i]["ok"]) - int(a[i]["ok"]) for i in ids]
    if not d:
        return {"n": 0}
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(boot))
    return {"n": len(d), "diff": sum(d) / len(d), "ci95": [means[int(0.025 * boot)], means[int(0.975 * boot) - 1]]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--run", action="append", required=True, help="name=preds.jsonl[,verdicts.jsonl]")
    ap.add_argument("--boot", type=int, default=2000)
    add_non_selection_arg(ap)
    a = ap.parse_args(argv)
    items = {r["id"]: r for r in read_items(a.items, non_selection=a.non_selection)}
    runs = {}
    for spec in a.run:
        name, paths = spec.split("=", 1)
        preds, _, verdicts = paths.partition(",")
        runs[name] = evaluate(items, preds, verdicts or None)
    names = list(runs)
    report = {"runs": {n: summary(r) for n, r in runs.items()},
              "paired_vs_" + names[0]: {n: paired_diff(runs[names[0]], runs[n], a.boot) for n in names[1:]}}
    if a.non_selection:
        report["non_selection"] = a.non_selection                  # a compat or smoke report: never for selection
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
