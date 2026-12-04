#!/bin/bash
# vLLM version matrix for a submission folder under the official protocol (Submission Guide "Inference settings").
#
#   package/compat_official.sh <export_dir> [env ...]
#
# For each uv env (default: every envs/compat-vllm* plus envs/train) it loads <export_dir> fully offline (empty HF_HOME,
# HF_HUB_OFFLINE=1) with exactly the mmbu_eval.yaml engine settings (dtype, max_model_len, trust_remote_code, model_impl,
# limit_mm_per_prompt, mm_processor_kwargs, tensor_parallel_size) and vLLM defaults otherwise -- in particular NO
# gdn_prefill_backend override (eval.harness_replica.run_official forces triton; this does not) -- then runs Pass 1 and
# Pass 2 (prompts.pass1_messages / pass2_messages, original image, greedy n=1 seed 0, max_tokens=max_new_tokens,
# enable_thinking from the yaml) batched, then every request again one at a time. Per env it records: loads / error,
# strict parse rates (official_parse), exact and parsed-answer agreement with the reference env, s/question batched and
# one at a time, peak GPU memory of the vLLM process tree.
#
# Environment knobs:
#   GPU=0  GPU_MEM=0.2   physical GPU and gpu_memory_utilization (shared node: keep small; organizers use their own)
#   N=50                 items per pass, a deterministic dataset-stratified subset of the MSV files below (filtered
#                        files only: eval.msv maps a raw name to its <stem>_f2.jsonl copy and refuses a set without one;
#                        $OUT/items/msv_source.json records the source, so the picks are a derived MSV set)
#   P1=/home/prachh/work/mmbu/msv/v1cu/items_f_f2.jsonl  P2=/home/prachh/work/mmbu/msv/v1cu/metadata_items_f2.jsonl
#   YAML_FROM=<dir>      take mmbu_eval.yaml from here (for a stock control that has none); default <export_dir>
#   REF=compat-vllm030   env whose outputs the agreement columns compare against
#   OUT=/home/prachh/work/mmbu/compat/official_<name>_<date>
#   SOURCE_ENVSH=0       1 = source envs/<env>/env.sh first. Default 0: envs/train/env.sh points CUDA_HOME at the
#                        nvidia-cuda-nvcc wheel, whose lib/ has no lib64/libcudart.so, so FlashInfer 0.6.x JIT links
#                        the system CUDA 11.5 libcudart and its GDN prefill kernel fails ("run failed"); see
#                        /home/prachh/work/mmbu/compat/vllm_matrix_2026-11-26.md.
#   FI_WS_ROOT=/home/prachh/work/mmbu/compat/fi_ws   per-env FlashInfer JIT workspace (built once per env)
#   VLLM_USE_FLASHINFER_SAMPLER=0  default here: greedy decoding never uses the fused sampler, and on this node its JIT
#                        build fails in envs without a matching nvcc (vLLM 0.34 failed to load without it). Set 1 to test.
#   EXTRA_ARGS=""        extra driver args, diagnostics only (e.g. "--gdn triton", "--max-num-seqs 64")
# Never pass dev items (data_engine.guard refuses quarantined image paths). Nothing is downloaded or uploaded.
set -u
cd "$(dirname "$0")/.."
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1    # no vLLM usage statistics (stats.vllm.ai); see envs/train/env.sh
REPO=$(pwd)
MODEL=$(readlink -f "$1"); shift
ENVS=${*:-$(ls -d envs/compat-vllm* 2>/dev/null | xargs -n1 basename) train}
GPU=${GPU:-0}; GPU_MEM=${GPU_MEM:-0.2}; N=${N:-50}; REF=${REF:-compat-vllm030}
P1=${P1:-/home/prachh/work/mmbu/msv/v1cu/items_f_f2.jsonl}; P2=${P2:-/home/prachh/work/mmbu/msv/v1cu/metadata_items_f2.jsonl}
YAML_FROM=$(readlink -f "${YAML_FROM:-$MODEL}")
OUT=${OUT:-/home/prachh/work/mmbu/compat/official_$(basename "$MODEL")_$(date +%Y-%m-%d)}
FI_WS_ROOT=${FI_WS_ROOT:-/home/prachh/work/mmbu/compat/fi_ws}
mkdir -p "$OUT/_tools" "$OUT/items" "$FI_WS_ROOT"
[ -f "$YAML_FROM/mmbu_eval.yaml" ] || { echo "no mmbu_eval.yaml in $YAML_FROM (set YAML_FROM)"; exit 2; }
unset VIRTUAL_ENV

cat > "$OUT/_tools/compat_driver.py" <<'PYEOF'
"""Official-protocol compat run of one model folder in the CURRENT vLLM env (run from the repo root).

Engine: exactly the folder's mmbu_eval.yaml (dtype, max_model_len, trust_remote_code, model_impl, limit_mm_per_prompt,
mm_processor_kwargs, tensor_parallel_size), vLLM defaults otherwise (NO gdn_prefill_backend override unless --gdn is
given as a diagnostic). --yaml-from lets a stock control use a release's yaml. gpu_memory_utilization is ours (shared GPU).
Prompts: eval.harness_replica.prompts.pass1_messages / pass2_messages (as run_official), original image (RGB only),
greedy n=1 seed 0, max_tokens = yaml max_new_tokens, chat_template_kwargs enable_thinking from the yaml.
Writes <out>/preds_p1.jsonl, preds_p2.jsonl, result.json. Fully offline (empty HF_HOME).
"""
from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["VLLM_NO_USAGE_STATS"] = "1"      # no vLLM usage statistics (stats.vllm.ai), before vLLM loads
os.environ["DO_NOT_TRACK"] = "1"

import argparse  # noqa: E402
import importlib.metadata as md  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402


class ProcMem:
    """Peak GPU memory (MiB) of this process tree on one physical GPU, from nvidia-smi --query-compute-apps."""

    def __init__(self, period=0.25):
        import psutil
        self.psutil, self.period, self.peak, self._stop = psutil, period, 0, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def used(self) -> int:
        me = self.psutil.Process()
        pids = {me.pid} | {c.pid for c in me.children(recursive=True)}
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        tot = 0
        for line in out.strip().splitlines():
            try:
                pid, mem = (int(x) for x in line.split(","))
            except ValueError:
                continue
            if pid in pids:
                tot += mem
        return tot

    def _run(self):
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, self.used())
            except Exception:
                pass
            time.sleep(self.period)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def versions() -> dict:
    out = {}
    for p in ("vllm", "transformers", "torch", "flashinfer-python", "triton", "tokenizers"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--yaml-from", type=Path, default=None, help="folder whose mmbu_eval.yaml to use (stock control)")
    ap.add_argument("--p1", required=True)
    ap.add_argument("--p2", default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gpu-mem", type=float, default=0.2)
    ap.add_argument("--max-num-seqs", type=int, default=None, help="diagnostic only (organizers use their own)")
    ap.add_argument("--gdn", default=None, help="diagnostic gdn_prefill_backend override")
    ap.add_argument("--sequential", type=int, default=-1, help="requests per pass re-run one at a time (-1: all)")
    ap.add_argument("--extra-engine", default=None, help="JSON dict of extra engine args (diagnostic)")
    a = ap.parse_args()

    import yaml

    from eval.harness_replica.official_parse import parse_pass1, parse_pass2
    from eval.harness_replica.prompts import PASS1_ANSWER_KEY, pass1_messages, pass2_messages
    from eval.harness_replica.run_official import load_image, opens_think, ordered_fields, with_image

    a.out.mkdir(parents=True, exist_ok=True)
    home = a.out / "empty_hf_home"
    home.mkdir(exist_ok=True)
    os.environ["HF_HOME"] = str(home)
    os.environ.pop("HF_TOKEN", None)
    y = yaml.safe_load(((a.yaml_from or a.model) / "mmbu_eval.yaml").read_text())
    engine = dict(model=str(a.model), tokenizer=str(a.model), dtype=y["dtype"], max_model_len=y["max_model_len"],
                  trust_remote_code=y["trust_remote_code"], model_impl=y["model_impl"],
                  limit_mm_per_prompt=y["limit_mm_per_prompt"], tensor_parallel_size=y["tensor_parallel_size"],
                  seed=0, gpu_memory_utilization=a.gpu_mem)
    if y.get("mm_processor_kwargs"):
        engine["mm_processor_kwargs"] = y["mm_processor_kwargs"]
    deviations = [f"gpu_memory_utilization={a.gpu_mem} (shared GPU)"]
    if a.max_num_seqs:
        engine["max_num_seqs"] = a.max_num_seqs
        deviations.append(f"max_num_seqs={a.max_num_seqs}")
    if a.gdn:
        engine["gdn_prefill_backend"] = a.gdn
        deviations.append(f"gdn_prefill_backend={a.gdn}")
    if a.extra_engine:
        extra = json.loads(a.extra_engine)
        engine.update(extra)
        deviations.append(f"extra={extra}")
    chat_kw = {"chat_template_kwargs": {"enable_thinking": y["enable_thinking"]}}

    p1 = [json.loads(l) for l in open(a.p1)]
    p2 = [json.loads(l) for l in open(a.p2)] if a.p2 else []
    m1 = [pass1_messages(r["question"], r["task"]) for r in p1]
    m2 = [pass2_messages(ordered_fields(r["metadata_gt"])) for r in p2]
    c1 = [with_image(m, load_image(r["image"])) for m, r in zip(m1, p1)]
    c2 = [with_image(m, load_image(r["image"])) for m, r in zip(m2, p2)]
    res = {"model": str(a.model), "yaml": y, "engine_args": engine, "deviations": deviations, "versions": versions(),
           "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                                                   "HF_HOME", "FLASHINFER_WORKSPACE_BASE", "VLLM_USE_FLASHINFER_SAMPLER",
                                                   "CUDA_HOME", "VLLM_CACHE_ROOT")},
           "loaded": False, "error": None}
    from vllm import LLM, SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=y["max_new_tokens"], n=1, seed=0)
    pm = ProcMem()
    llm = None
    stage = "load"
    try:
        with pm:
            t0 = time.time()
            llm = LLM(**engine)
            res["loaded"] = True
            res["load_s"] = round(time.time() - t0, 1)
            res["mem_after_load_mib"] = pm.used()
            tok = llm.get_tokenizer()
            opened1 = opens_think(tok, m1[0]) if m1 else None
            opened2 = opens_think(tok, m2[0]) if m2 else None
            stage = "pass1"
            t0 = time.time()
            o1 = llm.chat(c1, sp, use_tqdm=False, **chat_kw)
            res["pass1_batch_s"] = round(time.time() - t0, 2)
            stage = "pass2"
            o2 = []
            if c2:
                t0 = time.time()
                o2 = llm.chat(c2, sp, use_tqdm=False, **chat_kw)
                res["pass2_batch_s"] = round(time.time() - t0, 2)
            stage = "sequential"
            ns = len(c1) if a.sequential < 0 else a.sequential
            seq, s1, s2 = [], [], []
            for conv, dst in [(c, s1) for c in c1[:ns]] + [(c, s2) for c in c2[:ns]]:
                t0 = time.time()
                dst.append(llm.chat([conv], sp, use_tqdm=False, **chat_kw)[0])
                seq.append(time.time() - t0)
            res["seq_s_per_request"] = round(sum(seq) / max(1, len(seq)), 3)
    except Exception as e:  # record, do not hide
        res["error"] = {"stage": stage, "type": type(e).__name__, "msg": str(e)[:2000],
                        "traceback": traceback.format_exc()[-6000:]}
    res["peak_proc_mem_mib"] = pm.peak
    if res["error"] is None:
        for name, rows, outs in (("preds_p1.jsonl", p1, o1), ("preds_p2.jsonl", p2, o2),
                                 ("preds_seq_p1.jsonl", p1, s1), ("preds_seq_p2.jsonl", p2, s2)):
            with open(a.out / name, "w") as f:
                for r, o in zip(rows, outs):
                    c = o.outputs[0]
                    f.write(json.dumps({"id": r["id"], "raw": c.text, "n_tokens": len(c.token_ids),
                                        "truncated": c.finish_reason == "length"}) + "\n")
        ok1 = sum(parse_pass1(o.outputs[0].text, PASS1_ANSWER_KEY, bool(opened1)).ok for o in o1)
        ok2 = sum(parse_pass2(o.outputs[0].text, [k.replace("_", " ") for k in ordered_fields(r["metadata_gt"])],
                              bool(opened2)).ok for r, o in zip(p2, o2))
        obj2 = sum(parse_pass2(o.outputs[0].text, list(r["metadata_gt"]), bool(opened2)).status
                   in ("ok", "flat_metadata_object") for r, o in zip(p2, o2))
        res["pass2_json_object"] = obj2 / max(1, len(c2)) if c2 else None
        n = len(c1) + len(c2)
        res.update({"n_pass1": len(c1), "n_pass2": len(c2), "pass1_parse": ok1 / max(1, len(c1)),
                    "pass2_parse": ok2 / max(1, len(c2)) if c2 else None,
                    "truncated": sum(o.outputs[0].finish_reason == "length" for o in list(o1) + list(o2)),
                    "batched_s_per_q": round((res["pass1_batch_s"] + res.get("pass2_batch_s", 0)) / max(1, n), 4),
                    "opened_think": [opened1, opened2]})
    (a.out / "result.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    summary = {k: res.get(k) for k in ("loaded", "load_s", "pass1_parse", "pass2_parse", "pass2_json_object", "truncated",
                                       "batched_s_per_q", "seq_s_per_request", "peak_proc_mem_mib")}
    summary["error"] = None if res["error"] is None else f"{res['error']['stage']}: {res['error']['type']}: " \
                                                         f"{res['error']['msg'][:300]}"
    print("COMPAT_RESULT " + json.dumps(summary), flush=True)
    try:  # shut the engine-core subprocess down explicitly (os._exit would orphan it with its GPU memory)
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    sys.exit(0 if res["error"] is None else 3)


if __name__ == "__main__":
    main()
PYEOF

cat > "$OUT/_tools/table.py" <<'PYEOF'
"""Summarise compat runs: python3 table.py <matrix_dir> <reference_run_name> [run ...] -> markdown table on stdout."""
import json
import sys
from pathlib import Path


def load(p):
    return {json.loads(l)["id"]: json.loads(l)["raw"] for l in open(p)} if p.exists() else None


def answers(raws, kind):
    from eval.harness_replica.official_parse import last_object, parse_pass1
    from eval.harness_replica.prompts import PASS1_ANSWER_KEY
    if raws is None:
        return None
    if kind == "p1":
        return {i: parse_pass1(r, PASS1_ANSWER_KEY).text for i, r in raws.items()}
    return {i: json.dumps(last_object(r)[0], sort_keys=True) for i, r in raws.items()}


def agree(a, b):
    if a is None or b is None:
        return "-"
    ids = [i for i in a if i in b]
    return f"{sum(a[i] == b[i] for i in ids)}/{len(ids)}"


def main():
    root, ref = Path(sys.argv[1]), sys.argv[2]
    runs = sys.argv[3:] or sorted(p.name for p in root.iterdir() if (p / "result.json").exists())
    refd = root / ref
    R = {k: load(refd / f"preds_{k}.jsonl") for k in ("p1", "p2", "seq_p1", "seq_p2")}
    print("| run | vLLM / flashinfer / torch | loads | error | P1 strict parse | P2 strict parse | P2 JSON obj | "
          "agree vs ref, one-at-a-time P1 / P2 | parsed-answer agree vs ref, one-at-a-time P1 / P2 | agree vs ref, batched P1 / P2 | self batched=one-at-a-time P1 / P2 | "
          "s/q batched | s/q one-at-a-time | peak GPU MiB |")
    print("|" + "---|" * 14)
    for r in runs:
        d = root / r
        res = json.loads((d / "result.json").read_text())
        v = res["versions"]
        ver = f"{v.get('vllm')} / {v.get('flashinfer-python')} / {v.get('torch')}"
        err = "" if not res.get("error") else f"{res['error']['stage']}: {res['error']['msg'][:90]}".replace("|", "/").replace("\n", " ")
        P = {k: load(d / f"preds_{k}.jsonl") for k in ("p1", "p2", "seq_p1", "seq_p2")}
        f = lambda x, n=2: "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))  # noqa: E731
        print(f"| {r} | {ver} | {'yes' if res.get('loaded') and not res.get('error') else ('load ok, crash' if res.get('loaded') else 'no')} "
              f"| {err} | {f(res.get('pass1_parse'))} | {f(res.get('pass2_parse'))} | {f(res.get('pass2_json_object'))} "
              f"| {agree(P['seq_p1'], R['seq_p1'])} / {agree(P['seq_p2'], R['seq_p2'])} "
              f"| {agree(answers(P['seq_p1'], 'p1'), answers(R['seq_p1'], 'p1'))} / "
              f"{agree(answers(P['seq_p2'], 'p2'), answers(R['seq_p2'], 'p2'))} "
              f"| {agree(P['p1'], R['p1'])} / {agree(P['p2'], R['p2'])} "
              f"| {agree(P['p1'], P['seq_p1'])} / {agree(P['p2'], P['seq_p2'])} "
              f"| {f(res.get('batched_s_per_q'), 3)} | {f(res.get('seq_s_per_request'), 3)} | {res.get('peak_proc_mem_mib')} |")


if __name__ == "__main__":
    main()
PYEOF

cat > "$OUT/_tools/pick.py" <<'PYEOF'
"""Deterministic dataset-stratified subset: pick.py <in.jsonl> <n> <out.jsonl> (an MSV set is read only as its
filtered file: eval.msv.resolve refuses a set without one). The subset's directory records its filtered source in
msv_source.json (eval.msv.write_provenance), so a dry run or scorer can read the picks as a derived set."""
import collections, hashlib, json, sys
from pathlib import Path
from data_engine.guard import assert_not_quarantined
from eval.msv import decide, require_derived, resolve, write_provenance
src, n, dst = sys.argv[1], int(sys.argv[2]), sys.argv[3]
assert_not_quarantined(src)
kind = decide(src).kind
src = str(resolve(src))
assert_not_quarantined(src)
origin = require_derived(src) if kind == "derived" else src
rows = [json.loads(l) for l in open(src)]
for r in rows:
    assert_not_quarantined(r["image"])
rows.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
by = collections.OrderedDict()
for r in rows:
    by.setdefault(r["dataset_id"], []).append(r)
out, i = [], 0
while len(out) < min(n, len(rows)):
    for v in by.values():
        if i < len(v) and len(out) < n:
            out.append(v[i])
    i += 1
open(dst, "w").write("".join(json.dumps(r) + "\n" for r in out))
write_provenance(Path(dst).parent, {Path(dst).name: origin}, "package/compat_official.sh pick.py")
PYEOF

export PYTHONPATH=$REPO OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 TMPDIR=${TMPDIR:-/home/prachh/work/tmp}
uv run --no-sync python "$OUT/_tools/pick.py" "$P1" "$N" "$OUT/items/p1.jsonl" || exit 2
uv run --no-sync python "$OUT/_tools/pick.py" "$P2" "$N" "$OUT/items/p2.jsonl" || exit 2

echo "compat matrix for $MODEL (yaml: $YAML_FROM/mmbu_eval.yaml) on GPU $GPU -> $OUT"
RUNS=()
for env in $ENVS; do
  [ -d "envs/$env" ] || { echo "skip $env (no envs/$env)"; continue; }
  free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free,memory.total --format=csv,noheader,nounits | awk -F, -v f="$GPU_MEM" '{print int($1 - f*$2)}')
  if [ "$free" -lt 1024 ]; then echo "$env SKIPPED: not enough free memory on GPU $GPU for GPU_MEM=$GPU_MEM"; continue; fi
  (
    if [ "${SOURCE_ENVSH:-0}" = 1 ] && [ -f "envs/$env/env.sh" ]; then source "envs/$env/env.sh"; fi
    export FLASHINFER_WORKSPACE_BASE=$FI_WS_ROOT/$env VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-/home/prachh/work/cache/vllm}
    export CUDA_VISIBLE_DEVICES=$GPU VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
    mkdir -p "$FLASHINFER_WORKSPACE_BASE"
    # shellcheck disable=SC2086
    timeout 3600 uv run --project "envs/$env" --no-sync python "$OUT/_tools/compat_driver.py" --model "$MODEL" \
      --yaml-from "$YAML_FROM" --p1 "$OUT/items/p1.jsonl" --p2 "$OUT/items/p2.jsonl" --out "$OUT/$env" \
      --gpu-mem "$GPU_MEM" ${EXTRA_ARGS:-} > "$OUT/$env.log" 2>&1
  )
  echo "$env rc=$? $(grep COMPAT_RESULT "$OUT/$env.log" | cut -c16-400)"
  [ -f "$OUT/$env/result.json" ] && RUNS+=("$env")
done
uv run --no-sync python "$OUT/_tools/table.py" "$OUT" "$REF" "${RUNS[@]}" | tee "$OUT/table.md"
