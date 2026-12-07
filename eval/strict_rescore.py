"""Strict (official-parser) vs lenient (current scorer) re-score of stored MSV predictions.

  uv run python -m eval.strict_rescore [--models ...] [--out report.json] [--pending pending_requests.jsonl] \
      [--extra-verdicts req.jsonl,verdicts.jsonl ...]

Lenient = the scoring our MSV reports used so far: Pass 1 by eval.pilot_report.item_correct (dev-card tags with raw
fallback, or a whole-reply JSON object under "answer"/"final_answer"; exact/synonym match or the stored judge verdict;
detection max IoU >= 0.5); Pass 2 by eval.metadata_eval.score_one (flat or nested objects accepted). Pass-2 field
credit is official_score.meta_field_credit in both columns (a documented narrower value matches: the organizers' ruling
of 2026-12-04); each Pass-2 label also reports strict_exact_match (the exact rule used before the ruling) and
narrower_changed_items (per field, the items whose strict credit the narrower rule changes).
Strict = eval.harness_replica.official_parse (Submission Guide "Output parsing": think blocks and code fences removed,
LAST JSON object, no fallback, Pass-1 key prompts.PASS1_ANSWER_KEY, Pass 2 only predicted_metadata, 'unknown' = 0),
with the same correctness rules on the strictly extracted answer (official_score). Judge verdicts are reused whenever
the judge prompt (item + extracted answer) is identical to one already judged; the rest are written to --pending for
eval.judge.run_local_judge, whose output is passed back with --extra-verdicts.
Items: every label is scored on the FILTERED file of its item set (eval.msv.resolve: <stem>_f2.jsonl, reference-hit
items and their groups removed; docs/compliance.md section 1), and a set without its filtered file stops the report
(UnfilteredMSVError). Predictions of items outside the filtered file are not scored; each label records its items file.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from eval.harness_replica.official_parse import parse_pass1, parse_pass2
from eval.harness_replica.official_score import (VerdictCache, judge_prompt, meta_field_credit, needs_judge,
                                                 pass1_correct)
from eval.harness_replica.prompts import PASS1_ANSWER_KEY
from eval.msv import resolve

EVAL = Path("/home/prachh/work/mmbu/eval")
MSV = Path("/home/prachh/work/mmbu/msv")
MODELS = ["kd96_t3_08b_v6", "kd96_t3_2b_v6", "kd96_t3_4b_6912_v6", "sft_t2_9b_v6"]
V1 = MSV / "v1cu"
# (label, run dir, items file); subsets of a run re-use its predictions with the subset's items file. Every items file
# is read as its filtered file (eval.msv.resolve: items_f.jsonl -> items_f_f2.jsonl, ...; the *_f2 labels of
# 2026-11-26 are gone: every label is filtered now).
PASS1_RUNS = [("v1cu", "v1cu", V1 / "items.jsonl"), ("v1cu_f", "v1cu", V1 / "items_f.jsonl"),
              ("hard_f", "v1cu", V1 / "items_hard_f.jsonl"), ("new_v5", "new_v5", MSV / "new_v5.jsonl"),
              ("ood_v1", "ood_v1", MSV / "ood_v1" / "items.jsonl")] + \
             [(f"detgeom_{t}", f"detgeom_{t}", V1 / "items_det_f.jsonl")
              for t in ("nopad", "nopad_pre", "nopad_pre_size", "nopad_size", "pad_pre", "pad_size")] + \
             [("official_v1cu_f", "official_v1cu_f", V1 / "items_f.jsonl"),
              ("official_hard_f", "official_v1cu_f", V1 / "items_hard_f.jsonl"),
              ("official_ood_v1", "official_ood_v1", MSV / "ood_v1" / "items.jsonl")]
PASS2_RUNS = [("v1cu_meta_official", "v1cu_meta_official", V1 / "metadata_items.jsonl"),
              ("v1cu_meta_fields", "v1cu_meta_fields", V1 / "metadata_items.jsonl"),
              ("ood_v1_meta (fields prompt)", "ood_v1_meta", MSV / "ood_v1" / "metadata_items.jsonl"),
              ("official_v1cu_meta", "official_v1cu_meta", V1 / "metadata_items.jsonl"),
              ("official_ood_meta", "official_ood_meta", MSV / "ood_v1" / "metadata_items.jsonl")]


def _rows(p: Path) -> list[dict]:
    with open(p) as f:
        return [json.loads(line) for line in f]


def build_cache(models: list[str], extra: list[str]) -> VerdictCache:
    cache = VerdictCache()
    for m in models:
        for d in sorted((EVAL / m).glob("*")):
            cache.add_files(d / "judge_requests.jsonl", d / "verdicts.jsonl")
    for pair in extra:
        req, ver = pair.split(",")
        cache.add_files(Path(req), Path(ver))
    return cache


def pass1_report(items: dict, preds: list[dict], verdicts: dict, cache: VerdictCache, pending: dict) -> dict:
    from eval.pilot_report import item_correct
    n = len_ok = st_ok = 0
    status = Counter()
    trunc = rejudge = 0
    for p in preds:
        it = items.get(p["id"])
        if it is None:
            continue
        n += 1
        trunc += bool(p.get("truncated"))
        lenient_v = verdicts.get(p["id"])
        if p.get("container", "tags") != "tags":          # JSON-prompt runs: judge the lenient answer by prompt too
            from eval.harness_replica.score import extract
            from eval.harness_replica.official_parse import Pass1
            ex = extract(p["raw"], p["container"].removeprefix("json:"), True)
            lp = Pass1("ok", value=ex.answer, text=ex.answer) if ex.answer else Pass1("x")
            if needs_judge(it, lp):
                pr = judge_prompt(it, lp)
                lenient_v = cache.get(pr)
                if lenient_v is None:
                    pending[pr] = p["id"]
        ok_len, _ = item_correct(it, dict(p, container=p.get("container", "tags").removeprefix("json:")), lenient_v)
        len_ok += ok_len
        p1 = parse_pass1(p["raw"], PASS1_ANSWER_KEY, bool(p.get("opened_think")))
        status[p1.status] += 1
        v = None
        if needs_judge(it, p1):
            pr = judge_prompt(it, p1)
            v = cache.get(pr)
            if v is None:
                rejudge += 1
                pending[pr] = p["id"]
        st_ok += pass1_correct(it, p1, v)
    return {"n": n, "lenient": round(len_ok / max(1, n), 4), "strict": round(st_ok / max(1, n), 4),
            "strict_parse_fail_rate": round(1 - status["ok"] / max(1, n), 4), "truncated": trunc,
            "strict_needs_judge_pending": rejudge, "status": dict(status.most_common())}


def pass2_report(items: dict, preds: list[dict]) -> dict:
    """Pass-2 credit under the field matcher (documented narrower values match: organizer ruling of 2026-12-04), with
    the strict credit under the exact pre-ruling rule and, per field, the number of items whose strict credit the
    narrower rule changes."""
    from eval.metadata_eval import fields_for, score_one
    n = 0
    len_c = st_c = ex_c = 0.0
    status, fstat, changed = Counter(), Counter(), Counter()
    for p in preds:
        it = items.get(p["id"])
        if it is None:
            continue
        n += 1
        gt = it["metadata_gt"]
        len_c += score_one(p["raw"], gt)["credit"]
        variants = fields_for(gt)
        p2 = parse_pass2(p["raw"], list(gt), bool(p.get("opened_think")))
        status[p2.status] += 1
        fstat.update(p2.field_status.values())
        new = {f: meta_field_credit(f, p2.values.get(f), variants[f]) for f in gt}
        old = {f: meta_field_credit(f, p2.values.get(f), variants[f], narrower=False) for f in gt}
        changed.update(f for f in gt if new[f] != old[f])
        st_c += sum(new.values()) / max(1, len(gt))
        ex_c += sum(old.values()) / max(1, len(gt))
    return {"n": n, "lenient": round(len_c / max(1, n), 4), "strict": round(st_c / max(1, n), 4),
            "strict_exact_match": round(ex_c / max(1, n), 4), "narrower_changed_items": dict(sorted(changed.items())),
            "strict_parse_fail_rate": round(1 - status["ok"] / max(1, n), 4), "status": dict(status.most_common()),
            "field_status": dict(fstat.most_common())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--out", type=Path, default=EVAL / "strict_rescore" / "report.json")
    ap.add_argument("--pending", type=Path, default=EVAL / "strict_rescore" / "pending_requests.jsonl")
    ap.add_argument("--extra-verdicts", nargs="*", default=[])
    a = ap.parse_args(argv)
    # the filtered file of every label's set, before anything is scored (a set without one refuses the whole report)
    filtered = {p: resolve(p) for p in dict.fromkeys(p for _, _, p in PASS1_RUNS + PASS2_RUNS)}
    loaded: dict[Path, dict] = {}

    def items_of(p: Path) -> dict:
        f = filtered[p]
        if f not in loaded:
            loaded[f] = {r["id"]: r for r in _rows(f)}
        return loaded[f]

    cache = build_cache(a.models, a.extra_verdicts)
    pending: dict[str, str] = {}
    report = {"pass1_answer_key": PASS1_ANSWER_KEY, "cached_verdicts": len(cache.by_prompt),
              "items_files": {lab: str(filtered[p]) for lab, _, p in PASS1_RUNS + PASS2_RUNS}, "models": {}}
    for m in a.models:
        rep = report["models"][m] = {}
        for label, run, items_path in PASS1_RUNS:
            pp = EVAL / m / run / "preds.jsonl"
            if not pp.exists():
                continue
            vp = EVAL / m / run / "verdicts.jsonl"
            verdicts = {d["id"]: d.get("verdict") for d in _rows(vp)} if vp.exists() else {}
            rep[label] = {"pass": 1, "items": str(filtered[items_path]),
                          **pass1_report(items_of(items_path), _rows(pp), verdicts, cache, pending)}
        for label, run, items_path in PASS2_RUNS:
            pp = EVAL / m / run / "preds.jsonl"
            if pp.exists():
                rep[label] = {"pass": 2, "items": str(filtered[items_path]),
                              **pass2_report(items_of(items_path), _rows(pp))}
    report["pending_judge_prompts"] = len(pending)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    with open(a.pending, "w") as f:
        for i, (pr, item_id) in enumerate(pending.items()):
            f.write(json.dumps({"id": f"{item_id}#{i}", "prompt": pr}) + "\n")
    for m, rep in report["models"].items():
        for label, r in rep.items():
            top = ", ".join(f"{k} {v}" for k, v in list(r["status"].items())[:4])
            print(f"{m:20s} {label:28s} P{r['pass']} n={r['n']:5d} lenient {r['lenient']:.4f} strict {r['strict']:.4f} "
                  f"fail {r['strict_parse_fail_rate']:.4f} | {top}")
    print(f"pending judge prompts: {len(pending)} -> {a.pending}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
