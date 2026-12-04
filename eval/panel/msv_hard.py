"""MSV-Hard on several GPUs (feat-016): one panel model per GPU, local v3 judge on the label answers, then the
panel aggregation of eval.panel.run_panel (items solved by at most --max-solvers models are hard).

  source envs/train/env.sh && uv run --project envs/train --no-sync python -m eval.panel.msv_hard \
      --items /home/prachh/work/mmbu/msv/v1cu/items_f_f2.jsonl --out-dir /home/prachh/work/mmbu/msv/v1cu/panel_f2 \
      --gpus 0,1,2,3,4 --judge-gpu 5

Predictions and verdicts are cached in --out-dir (preds_<model>.jsonl, judge_requests.jsonl, verdicts.jsonl); rerun to
resume. Only our proxy items are judged, never MMBU dev items (docs/compliance.md section 2). --items is read only as
its filtered file (eval.msv.resolve; a set without one is refused, section 1); cached predictions of items outside it
are ignored.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from eval.msv import resolve
from eval.panel.run_panel import DEFAULT_PANEL, REPO, _slug


def _preds_cmd(model: str, items: Path, out: Path) -> list[str]:
    return [sys.executable, "-m", "eval.harness_replica.run_vllm", "--model", model, "--items", str(items),
            "--out", str(out), "--max-tokens", "1024", "--max-model-len", "8192", "--gpu-mem", "0.85"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--gpus", default="0,1,2,3,4")
    ap.add_argument("--judge-gpu", default="5")
    ap.add_argument("--models", nargs="*", default=DEFAULT_PANEL)
    ap.add_argument("--max-solvers", type=int, default=1)
    a = ap.parse_args(argv)
    a.items = resolve(a.items)                                # the filtered file; refused without one
    a.out_dir.mkdir(parents=True, exist_ok=True)
    gpus = a.gpus.split(",")
    todo = [m for m in a.models if not (a.out_dir / f"preds_{_slug(m)}.jsonl").exists()]
    for k in range(0, len(todo), len(gpus)):                  # one model per GPU, in waves
        procs = []
        for m, g in zip(todo[k:k + len(gpus)], gpus):
            log = open(a.out_dir / f"log_{_slug(m)}.txt", "w")
            procs.append((m, subprocess.Popen(_preds_cmd(m, a.items, a.out_dir / f"preds_{_slug(m)}.jsonl"), cwd=REPO,
                                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=g), stdout=log, stderr=log)))
        for m, p in procs:
            print(f"{m}: exit {p.wait()}", flush=True)
    from eval.harness_replica.score import score
    items = {r["id"]: r for r in map(json.loads, open(a.items))}
    reqs_path, verdicts_path = a.out_dir / "judge_requests.jsonl", a.out_dir / "verdicts.jsonl"
    if not verdicts_path.exists():
        with open(reqs_path, "w") as f:
            for m in a.models:
                p = a.out_dir / f"preds_{_slug(m)}.jsonl"
                if not p.exists():
                    continue
                _, reqs = score(items, [q for q in map(json.loads, open(p)) if q["id"] in items])
                for r in reqs:
                    f.write(json.dumps({"id": f"{_slug(m)}::{r['id']}", "prompt": r["prompt"]}) + "\n")
        rc = subprocess.run([sys.executable, "-m", "eval.judge.run_local_judge", "--requests", str(reqs_path),
                             "--out", str(verdicts_path)], cwd=REPO,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=a.judge_gpu)).returncode
        if rc != 0:
            raise SystemExit(f"local judge failed (exit {rc})")
    return subprocess.run([sys.executable, "-m", "eval.panel.run_panel", "--items", str(a.items), "--out-dir",
                           str(a.out_dir), "--models", *a.models, "--judge-verdicts", str(verdicts_path),
                           "--max-solvers", str(a.max_solvers)], cwd=REPO).returncode


if __name__ == "__main__":
    raise SystemExit(main())
