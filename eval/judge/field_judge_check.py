"""Synthetic check of the Pass-2 field judge (official_score.FIELD_JUDGE) against the organizers' ruling of 2026-12-04
(docs/office_hours_log.md: "Metadata is not exact matching and more specific is ok but not broader. It is generally
lenient.").

Cases (field_judge_cases.jsonl, beside this file): hand-written (field, true value, model value) triples built from our
metadata vocabulary (data_engine/registry/taxonomy.yaml: the MMBU paper's Figs. 3, 8 and 10 and section 3.3) and
generic biomedical terms, never from the dev set or any benchmark. None repeats an example named in the prompt. Each
case has a category, and the ruling fixes its target verdict: same, synonym and narrower (a more specific value within
the true value) -> 1; broader, unrelated (including related-but-different siblings), hedged and unknown -> 0; list (a
medical-domain list that misses or adds a value; the comma-list rule kept from the pre-ruling prompt) -> 0. The
pre-ruling prompt (FIELD_JUDGE_V1, used until 2026-12-06) is judged against the same targets; it was written to give 0
to a narrower value. Prompts, decoding and verdict parsing are those of sanity.dev_score judge-meta / score
(eval.judge.run_local_judge, official_score.parse_field_verdict).

Gate (fixed before the first run): the current prompt reaches GATE_MIN_CATEGORY accuracy in every category and
GATE_MIN_OVERALL overall, with at most GATE_MAX_UNPARSABLE unparsable replies. A first draft of the new prompt failed
it on batch 1 (it accepted 8 of 11 hedges such as "ct or mri" for "ct"; 2026-12-06); batch 2 (22 cases: hedges,
organism-to-specimen-type narrowing, specimen siblings and lists) was written before the revised prompt was judged,
so the revision is also measured on cases it was not written against (report: by_batch).

  source envs/train/env.sh && CUDA_VISIBLE_DEVICES=<gpu> uv run --project envs/train --no-sync \
      python -m eval.judge.field_judge_check --model <judge> --out <dir>/field_judge_check.json [--gate]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

CASES = Path(__file__).with_name("field_judge_cases.jsonl")
TARGET = {"same": 1, "synonym": 1, "narrower": 1, "broader": 0, "unrelated": 0, "hedged": 0, "unknown": 0, "list": 0}
GATE_MIN_CATEGORY = 0.8
GATE_MIN_OVERALL = 0.9
GATE_MAX_UNPARSABLE = 2

# official_score.FIELD_JUDGE as used until 2026-12-06 (before the organizers' ruling was applied), kept verbatim
FIELD_JUDGE_V1 = """You are a conservative biomedical metadata-equivalence judge.

You are grading, not answering. Never supply a value yourself. Grade only the text given.

Metadata field: {field}
TRUE VALUE: {true_value}
MODEL VALUE: {model_value}

Output rules:
- Output exactly one line.
- Format: Rationale: <brief rationale> [RESULT] <0 or 1>
- No markdown, JSON, or extra text.

[RESULT] 1 only if the MODEL VALUE names the same {field} as the TRUE VALUE: the same concept, or an unambiguous
synonym, abbreviation or spelling variant of it, at the same specificity. When the TRUE VALUE lists alternatives
separated by " | ", matching one of them is enough. When the TRUE VALUE lists several values separated by commas, the
MODEL VALUE must name the same values.
[RESULT] 0 for a broader, narrower, related-but-different or hedged ("A or B") value, or for "unknown".

Now output exactly one line:
Rationale:"""

VERSIONS = ("v1", "v2")          # v1: FIELD_JUDGE_V1; v2: the current official_score.FIELD_JUDGE


def load_cases(path: Path = CASES) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def prompt_for(version: str, case: dict) -> str:
    from eval.harness_replica.official_score import field_judge_prompt
    if version == "v1":
        return FIELD_JUDGE_V1.format(field=case["field"].replace("_", " "), true_value=case["true"],
                                     model_value=case["model"])
    if version == "v2":
        return field_judge_prompt(case["field"], case["true"], case["model"])
    raise ValueError(f"unknown prompt version {version!r}")


def report(cases: list[dict], verdicts: dict[tuple[str, str], int | None]) -> dict:
    """verdicts: (version, case id) -> parsed verdict (None: unparsable). Accuracy against the ruling's targets, per
    category and overall; an unparsable reply counts as wrong."""
    out = {}
    for ver in VERSIONS:
        cells = defaultdict(lambda: {"n": 0, "correct": 0, "unparsable": 0})
        batches = defaultdict(lambda: {"n": 0, "correct": 0})
        wrong = []
        for c in cases:
            v = verdicts.get((ver, c["id"]))
            cell, b = cells[c["category"]], batches[str(c.get("batch", 1))]
            cell["n"] += 1
            b["n"] += 1
            cell["unparsable"] += v is None
            if v == TARGET[c["category"]]:
                cell["correct"] += 1
                b["correct"] += 1
            else:
                wrong.append(c["id"])
        cats = {k: dict(v, acc=round(v["correct"] / v["n"], 4)) for k, v in sorted(cells.items())}
        n = sum(v["n"] for v in cells.values())
        out[ver] = {"n": n, "acc": round(sum(v["correct"] for v in cells.values()) / max(1, n), 4),
                    "unparsable": sum(v["unparsable"] for v in cells.values()), "by_category": cats,
                    "by_batch": {k: dict(v, acc=round(v["correct"] / v["n"], 4)) for k, v in sorted(batches.items())},
                    "wrong": wrong}
    return out


def gate(rep: dict) -> list[str]:
    """Reasons the current prompt (v2) fails the gate; empty when it passes."""
    r = rep["v2"]
    bad = [f"{k} {v['acc']:.3f} < {GATE_MIN_CATEGORY}" for k, v in r["by_category"].items()
           if v["acc"] < GATE_MIN_CATEGORY]
    if r["acc"] < GATE_MIN_OVERALL:
        bad.append(f"overall {r['acc']:.3f} < {GATE_MIN_OVERALL}")
    if r["unparsable"] > GATE_MAX_UNPARSABLE:
        bad.append(f"unparsable {r['unparsable']} > {GATE_MAX_UNPARSABLE}")
    return bad


def run(cases: list[dict], model: str, gpu_mem: float) -> tuple[dict, list[dict]]:
    """Both prompt versions of every case in one judge load."""
    from eval.harness_replica.official_score import parse_field_verdict
    from eval.judge.run_local_judge import judge as run_judge
    keys = [(ver, c) for ver in VERSIONS for c in cases]
    texts, _ = run_judge([prompt_for(ver, c) for ver, c in keys], model, gpu_mem)
    rows, verdicts = [], {}
    for (ver, c), t in zip(keys, texts):
        v = parse_field_verdict(t)
        verdicts[(ver, c["id"])] = v
        rows.append({"version": ver, **c, "target": TARGET[c["category"]], "verdict": v, "judge_output": t})
    return report(cases, verdicts), rows


def main(argv: list[str] | None = None) -> int:
    from eval.judge.run_local_judge import DEFAULT_JUDGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=CASES)
    ap.add_argument("--model", default=DEFAULT_JUDGE)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--out", type=Path, required=True, help="JSON report with every reply (synthetic cases only)")
    ap.add_argument("--gate", action="store_true", help="exit 3 when the current prompt fails the gate")
    a = ap.parse_args(argv)
    cases = load_cases(a.cases)
    rep, rows = run(cases, a.model, a.gpu_mem)
    failed = gate(rep)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"model": a.model, "cases": str(a.cases), "n_cases": len(cases), "report": rep,
                                 "gate": {"min_category": GATE_MIN_CATEGORY, "min_overall": GATE_MIN_OVERALL,
                                          "max_unparsable": GATE_MAX_UNPARSABLE, "failed": failed},
                                 "rows": rows}, indent=1))
    print(json.dumps({ver: {"acc": r["acc"], "unparsable": r["unparsable"],
                            "by_category": {k: v["acc"] for k, v in r["by_category"].items()}}
                      for ver, r in rep.items()}, indent=1))
    print("gate:", "PASS" if not failed else "FAIL " + "; ".join(failed))
    return 3 if (a.gate and failed) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
