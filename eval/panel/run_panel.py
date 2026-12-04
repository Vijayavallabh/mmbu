"""MSV-Hard panel (feat-016; MMBU_PLAN.md section 8): original-MMBU-era models answer MSV items open-ended at full
context; items solved by at most one panel model form MSV-Hard (detection items are sampled per dataset instead).

  source envs/train/env.sh && uv run --project envs/train --no-sync python -m eval.panel.run_panel \
      --items items.jsonl --out-dir panel/ --gpu 5 [--models ...] [--judge-gpu 7]

Correctness per (model, item): exact/synonym match from eval.harness_replica.score, otherwise the local v3 judge
(only our proxy items are judged; never dev). Outputs: preds_<model>.jsonl, verdicts, hard_ids.json, panel_report.json.
--items is read only as its filtered file (eval.msv.resolve; a set without one is refused, docs/compliance.md section
1); predictions of items outside it are ignored.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from eval.msv import read_items, resolve

DEFAULT_PANEL = ["Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen3-VL-8B-Instruct", "OpenGVLab/InternVL3_5-8B-HF",
                 "Qwen/Qwen3-VL-4B-Instruct", "llava-hf/llava-1.5-7b-hf", "OctoMed/OctoMed-7B"]
REPO = Path(__file__).resolve().parents[2]


def _slug(model: str) -> str:
    return model.replace("/", "__")


def run_model(model: str, items: Path, out: Path, gpu: str, extra: list[str]) -> int:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    cmd = [sys.executable, "-m", "eval.harness_replica.run_vllm", "--model", model, "--items", str(items),
           "--out", str(out), "--max-tokens", "1024", "--max-model-len", "8192", "--gpu-mem", "0.85", *extra]
    return subprocess.run(cmd, cwd=REPO, env=env).returncode


def correct_map(items: Path, preds: Path, judge_verdicts: dict[str, int]) -> dict[str, bool]:
    """Exact/synonym/IoU correctness from the scorer, then judge verdicts for the remaining label items."""
    from eval.harness_replica.parsers import extract_tags, parse_boxes, strip_think
    from eval.harness_replica.prompts import TaskKind, route_task
    from eval.harness_replica.scoring import detection_correct
    gold = {r["id"]: r for r in read_items(items)}
    out = {}
    for line in open(preds):
        p = json.loads(line)
        g = gold.get(p["id"])
        if g is None:                                             # an item the filtered file does not hold
            continue
        ans = extract_tags(strip_think(p["raw"])).answer or ""
        if route_task(g["task"]) == TaskKind.DETECTION:
            out[p["id"]] = detection_correct(parse_boxes(ans), [tuple(b) for b in g.get("gt_boxes", [])])
            continue
        norm = lambda s: " ".join(str(s).lower().replace("_", " ").split()).strip(" .")   # noqa: E731
        accepted = {norm(g["answer"])} | {norm(s) for s in g.get("synonyms", [])}
        model_slug = preds.stem.removeprefix("preds_")                # verdict ids are '<model_slug>::<item>'
        out[p["id"]] = norm(ans) in accepted or judge_verdicts.get(f"{model_slug}::{p['id']}") == 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--models", nargs="*", default=DEFAULT_PANEL)
    ap.add_argument("--judge-verdicts", type=Path, default=None, help="jsonl with {'id': '<model_slug>::<item>', 'verdict'}")
    ap.add_argument("--max-solvers", type=int, default=1)
    a = ap.parse_args()
    a.items = resolve(a.items)                                    # the filtered file; refused without one
    a.out_dir.mkdir(parents=True, exist_ok=True)
    status = {}
    for m in a.models:
        out = a.out_dir / f"preds_{_slug(m)}.jsonl"
        status[m] = "cached" if out.exists() else ("ok" if run_model(m, a.items, out, a.gpu, []) == 0 else "failed")
    verdicts = {}
    if a.judge_verdicts and a.judge_verdicts.exists():
        verdicts = {d["id"]: d["verdict"] for d in map(json.loads, open(a.judge_verdicts))}
    solved = defaultdict(int)
    per_model = {}
    for m, st in status.items():
        p = a.out_dir / f"preds_{_slug(m)}.jsonl"
        if st == "failed" or not p.exists():
            continue
        cm = correct_map(a.items, p, verdicts)
        per_model[m] = sum(cm.values()) / max(1, len(cm))
        for i, ok in cm.items():
            solved[i] += int(ok)
    gold = read_items(a.items)
    hard = [g["id"] for g in gold if not g["task"].lower().startswith("object detection") and solved[g["id"]] <= a.max_solvers]
    (a.out_dir / "hard_ids.json").write_text(json.dumps(hard))
    report = {"models": status, "accuracy": per_model, "n_items": len(gold), "n_hard": len(hard),
              "solver_histogram": dict(Counter(solved[g["id"]] for g in gold))}
    (a.out_dir / "panel_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
