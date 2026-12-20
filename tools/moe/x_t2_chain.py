"""Generator of chain_x_t2.sh: Track-2 candidate X, the recipe of docs/overhaul_addendum_bases_2026-12-20.md section 3.4,
run only if E5 was GO (eval_moe/e5/decision.json). It writes the chain; it never runs it (the coordinator does, detached).

Recipe (section 3.4, as approved on 2026-12-20 at 09:35 CET):
  - run 1's recipe (scratch/coordinator/moe/chain_moe1/chain_moe1.sh): train/sft.sh with TRAINABLE=all and the 256
    routed experts frozen (--freeze_parameters_regex '\\.mlp\\.experts\\.'): attention, GDN, norms, router, shared
    expert, embeddings and lm_head at LLM 2e-5, the ViT at 2e-6, the aligner at 1e-5 (train/sft.sh's rates); router
    aux-loss 0.001; ZeRO-3; cosine with 3% warmup; packing 16,384;
  - v9.4 data as in G1 (sft/v94/full.jsonl, 950,900 rows, sha256 1245c328..), 2 epochs;
  - its own seed: SEED = DATA_SEED = 7 [J: no Track-3 MoE run uses 7 (run 1 and the heals use 42, 2, 3), so the
    checkpoint is distinct and shares no ingredient with Track 3's model];
  - one run, no soup; GPUs 1, 2 and 7 (global batch 3; the GPU count is part of the recipe);
  - packaged untrimmed with enable_thinking false: package.export --track 2 of the code snapshot (it needs the MoE
    export of E11: Qwen3.6's own template with only the thinking default changed, BF16 GDN tensors).
Launch guards (E10): E5's record says GO with the sha256 pinned at generation; no other MoE training job running or
queued (tools/moe/e5_check.py moe-jobs, then the MoE training lock scratch/coordinator/moe/MOE_TRAINING.lock, which the
route's chains hold while they wait, train or export: taken only once every other guard holds, so X never queues ahead
of the route (E7), and held through training and export); /home >= 710 GiB free (df -BG; E10 ii, X's own guard; D-2's
plan reserve is read as the route's rule); GPUs 1, 2 and 7 empty on 3 checks a minute apart; the v9.4 data check;
ckpt/<run> absent. A failed training stage is resumed once from its last checkpoint (standing rule), same seeds and GPUs.
Then: the export; predictions on our sets (eval.harness_replica.run_official, --gpu-mem 0.92: MSV-ID, MSV-new ext5 and
ext6, the proxy) into eval_moe/x_t2; the judge; X's gate prelook (tools/moe/x_t2_gate.py); only if it authorizes:
the ONE dev look of X together with E9's four stock scorings (dev_score on cf3445eb, aggregates only; START and END
lines in logs/dev_access.log, caller tools/moe/x_t2_chain.py:chain_x_t2.sh), then the gate's final. Nothing is deleted:
the checkpoint's optimizer folder and 16-bit copy become eligible under E10 (iii)/(iv) once the export is verified, and
the chain logs them for the coordinator. Disk: about 169 GB of checkpoint (339 GB while saving) plus a 70 GB export.

  cd /home/prachh/v/mmbu-moe && env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --no-sync python tools/moe/x_t2_chain.py write --code <snapshot dir> --code-commit <40 hex> \\
          --out /home/prachh/work/mmbu/scratch/coordinator/moe/chain_x_t2/chain_x_t2.sh
  ... x_t2_chain.py render --code <dir> --code-commit <hex> --out <file>   (review copy: refuses to run)
Tests: tests/test_moe_x_t2.py.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
W = Path("/home/prachh/work/mmbu")
CET = dt.timezone(dt.timedelta(hours=1))
E5_RECORD = W / "eval_moe" / "e5" / "decision.json"
RUN = "sft_t2_q36moe_v94_nr"
SEED = 7
GPUS = "1,2,7"
DATA = W / "sft" / "v94" / "full.jsonl"
DATA_GO = W / "sft" / "v94" / "V94_TRAIN_GO"
DATA_ROWS = 950900
DATA_SHA = "1245c3289643ff86b997c00487ad2d6b1559194afbc6139433d69a709840b2cd"
SNAP = "cf3445ebef3544cb974ee48926554502da9efa38"
MIN_FREE_GIB = 710
MOE_LOCK = W / "scratch" / "coordinator" / "moe" / "MOE_TRAINING.lock"   # tools/moe/make_chain_moe.sh's MoE training lock
REVIEW = "REVIEW_COPY_DOES_NOT_RUN"
# files of the code snapshot that the chain runs; each must equal its blob at the pinned commit
CODE_FILES = ("train/sft.sh", "train/trainable_args.sh", "package/export.py", "package/fp32_from_zero.py",
              "tools/moe/x_t2_gate.py", "tools/moe/e5_check.py", "tools/moe/probe_t2.py", "tools/v95/v95_gate.py",
              "eval/harness_replica/run_official.py", "eval/harness_replica/sanity/dev_score.py",
              "eval/judge/run_local_judge.py", "envs/train/env.sh", "envs/train/uv.lock")


class Refused(Exception):
    pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*args: str) -> str:
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                       env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    if r.returncode != 0:
        raise Refused(f"git {' '.join(args)}: {r.stderr.strip()[:200]}")
    return r.stdout.strip()


def blob_of_file(p: Path) -> str:
    r = subprocess.run(["git", "hash-object", "--no-filters", str(p)], capture_output=True, text=True)
    if r.returncode != 0:
        raise Refused(f"git hash-object {p}: {r.stderr.strip()[:200]}")
    return r.stdout.strip()


def check_code(code: Path, commit: str) -> dict:
    """Every CODE_FILES file of the snapshot equals its blob at commit; eval/ of the snapshot equals commit's eval/."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise Refused("--code-commit must be a full 40-hex commit")
    git("cat-file", "-e", f"{commit}^{{commit}}")
    bad = []
    for rel in CODE_FILES:
        want = git("rev-parse", f"{commit}:{rel}")
        f = code / rel
        if not f.is_file() or blob_of_file(f) != want:
            bad.append(rel)
    listed = git("ls-tree", "-r", commit, "eval").splitlines()
    for line in listed:
        meta, rel = line.split("\t", 1)
        f = code / rel
        if not f.is_file() or blob_of_file(f) != meta.split()[2]:
            bad.append(rel)
    have = {str(p.relative_to(code)) for p in (code / "eval").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    extra = sorted(have - {x.split("\t", 1)[1] for x in listed})
    if bad or extra:
        raise Refused(f"the snapshot {code} is not commit {commit[:12]} (differs: {bad[:6]}, extra in eval/: {extra[:6]})")
    if not (code / "envs" / "train" / ".venv").exists() or not (code / ".venv").exists():
        raise Refused(f"{code} lacks .venv or envs/train/.venv")
    return {"code": str(code), "commit": commit, "eval_tree": git("rev-parse", f"{commit}:eval"),
            "files_checked": len(CODE_FILES) + len(listed)}


def gate_mod():
    spec = importlib.util.spec_from_file_location("x_t2_gate_for_chain", HERE / "x_t2_gate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def e9_lines() -> str:
    """E9_RUNS lines: '<run> <model folder> <gpu-mem>' (from x_t2_gate.e9_runs, which the gate's final checks)."""
    g = gate_mod()
    out = []
    for (m, a), (run, model) in sorted(g.e9_runs().items()):
        out.append(f"{run} {model} {0.92 if m == 'q36' else 0.85}")
    return "\n".join(out)


TEMPLATE = r'''#!/bin/bash
# chain_x_t2.sh: Track-2 candidate X (docs/overhaul_addendum_bases_2026-12-20.md section 3.4, approved by the user on
# 2026-12-20 at 09:35 CET: "approve all the decisions in the addendum"), generated by tools/moe/x_t2_chain.py at
# @@GENERATED@@ from the code snapshot @@CODE@@ (commit @@COMMIT@@, eval/ tree @@EVAL_TREE@@).
# E5 record: @@E5@@ (sha256 @@E5_SHA@@). Never edit this file while it runs (bash reads scripts incrementally).
# Recipe: run 1's (chain_moe1.sh) with the routed experts frozen, router aux-loss 0.001, LLM 2e-5 / ViT 2e-6 /
# aligner 1e-5, ZeRO-3, v9.4 data, 2 epochs, SEED = DATA_SEED = @@SEED@@, GPUs @@GPUS@@ (global batch 3), one run;
# export --track 2 (untrimmed, enable_thinking false). Then our sets, the judge, X's gate (prelook), the ONE dev look
# with E9 if authorized, the gate's final. Stages already done are skipped on a restart; nothing is deleted.
#   nohup setsid bash @@SELF@@ > /home/prachh/work/mmbu/logs/chain_x_t2.outer.log 2>&1 < /dev/null &
set -u
umask 077
export GIT_OPTIONAL_LOCKS=0
CODE=@@CODE@@
GITREPO=@@GITREPO@@
COMMIT=@@COMMIT@@
EVAL_TREE=@@EVAL_TREE@@
W=/home/prachh/work/mmbu
L=$W/logs; C=$W/ckpt; ST=@@STATE@@
R=@@RUN@@; SEED=@@SEED@@; GPUS=@@GPUS@@
D=@@DATA@@; GO=@@DATA_GO@@; D_ROWS=@@DATA_ROWS@@; D_SHA=@@DATA_SHA@@
E5=@@E5@@; E5_SHA=@@E5_SHA@@
MIN_FREE_GIB=@@MIN_FREE_GIB@@
MOE_LOCK=@@MOE_LOCK@@
XROOT=$W/eval_moe/x_t2; JD=$XROOT/judge
SNAP=@@SNAP@@
JUDGE=@@JUDGE@@
CALLER="tools/moe/x_t2_chain.py:chain_x_t2.sh"
CL=$L/chain_x_t2.log
E9_RUNS="@@E9_RUNS@@"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0
export TMPDIR=/home/prachh/work/tmp HF_HOME=/home/prachh/work/cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
unset VIRTUAL_ENV TRAINABLE DATA_SEED; export CUDA_VISIBLE_DEVICES=
PY=(env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python)

log() { echo "$(date -Is) $*" >> "$CL"; }
fail() { log "CHAIN-X-T2-STOPPED: $* (stop and ask)"; exit 1; }
used() { nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9; }
empty() { local m; m=$(used "$1"); [ -n "$m" ] && [ "$m" -lt 1000 ]; }
all_empty3() { local k g; for k in 1 2 3; do for g in "$@"; do empty "$g" || return 1; done; [ $k -lt 3 ] && sleep 60; done; return 0; }
free_gib() { df -BG --output=avail /home | tail -1 | tr -dc 0-9; }
rows() { grep -c '[^[:space:]]' "$1" 2>/dev/null; }
sha() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
data_ok() { local n g s; n=$(wc -l < "$D"); g=$(tr -dc 0-9 < "$GO"); [ "$n" = "$D_ROWS" ] && [ "$g" = "$D_ROWS" ] || return 1
  s=$(sha "$D"); [ "$s" = "$D_SHA" ]; }
gate() { ( cd "$CODE" && "${PY[@]}" tools/moe/x_t2_gate.py "$@" ); }
moe_jobs() { ( cd "$CODE" && "${PY[@]}" tools/moe/e5_check.py moe-jobs ) | tail -1 | jq -r .count 2>/dev/null; }
e5_go() { [ "$(sha "$E5")" = "$E5_SHA" ] && [ "$(jq -r .status "$E5" 2>/dev/null)" = GO ]; }
code_ok() {   # the snapshot's eval/ is the pinned tree and the gate files are the commit's (no edits since generation)
  local rel want
  for rel in tools/moe/x_t2_gate.py tools/moe/e5_check.py tools/moe/probe_t2.py tools/v95/v95_gate.py \
             eval/harness_replica/run_official.py eval/harness_replica/sanity/dev_score.py; do
    want=$(git -C "$GITREPO" rev-parse "$COMMIT:$rel" 2>/dev/null)
    [ -n "$want" ] && [ "$(git hash-object --no-filters "$CODE/$rel")" = "$want" ] || { log "code check: $rel differs"; return 1; }
  done
  [ "$(git -C "$GITREPO" rev-parse "$COMMIT:eval" 2>/dev/null)" = "$EVAL_TREE" ]
}
last_ckpt() { ls -d "$C/$R"/v*/checkpoint-* 2>/dev/null | sort -V | tail -1; }
trained_ok() {
  local vd gs last
  vd=$(ls -d "$C/$R"/v*/ 2>/dev/null | sort -V | tail -1); [ -n "$vd" ] || return 1
  gs=$(grep '^{"train_runtime"' "${vd%/}/logging.jsonl" 2>/dev/null | tail -1 | grep -oE '"global_step/max_steps": "[0-9]+/[0-9]+"' | grep -oE '[0-9]+/[0-9]+')
  last=$(last_ckpt)
  [ -n "$gs" ] && [ "${gs%/*}" = "${gs#*/}" ] && [ -n "$last" ] && [ "${last##*-}" = "${gs%/*}" ]
}
export_ok() { [ -f "$C/$R/export/config.json" ] && grep -q '"ok": true' "$L/export_$R.log" 2>/dev/null; }

guards() {   # E10's launch guards; waits up to 12 h. On success fd 8 holds the MoE training lock (E10 i: one MoE
             # training job at a time; the route's chains hold the same lock), taken only when every other guard holds
  local t0 last=0 n
  t0=$(date +%s)
  e5_go || fail "E5's record $E5 is not the pinned GO record"
  data_ok || fail "frozen v9.4 data check failed"
  code_ok || fail "the code snapshot is not the pinned commit"
  while :; do
    n=$(moe_jobs)
    if [ "$n" = 0 ] && [ "$(free_gib)" -ge "$MIN_FREE_GIB" ] && all_empty3 ${GPUS//,/ }; then
      exec 8>>"$MOE_LOCK"
      if flock -n 8; then log "MoE training lock $MOE_LOCK held"; return 0; fi
      exec 8>&-
      n="lock held"
    fi
    if [ $(( $(date +%s) - last )) -ge 1800 ]; then
      log "waiting: MoE jobs ${n:-?} (need 0 and the MoE lock), /home $(free_gib) GiB (need >= $MIN_FREE_GIB), GPUs $GPUS: $(for g in ${GPUS//,/ }; do printf '%s:%sMiB ' "$g" "$(used "$g")"; done)"
      last=$(date +%s)
    fi
    [ $(( $(date +%s) - t0 )) -ge 43200 ] && fail "launch guards not met within 12 h"
    sleep 120
  done
}

train() {   # $1: extra sft.sh arguments (a resume)
  local p rc
  log "train/sft.sh: $R on GPUs $GPUS (SEED = DATA_SEED = $SEED; /home $(free_gib) GiB free) $*"
  ( cd "$CODE" && SEED=$SEED DATA_SEED=$SEED TRAINABLE=all SAVE_STEPS=1000 exec train/sft.sh Qwen/Qwen3.6-35B-A3B "$GPUS" "$D" "$R" 2 2e-5 zero3 -1 \
      --freeze_parameters_regex '\.mlp\.experts\.' --router_aux_loss_coef 0.001 "$@" ) >> "$L/sft_$R.outer.log" 2>&1 &
  p=$!; echo "$p" > "$ST/train_pid"; log "train/sft.sh pid $p (log $L/sft_$R.log)"
  wait $p; rc=$?
  log "train/sft.sh exit $rc (training is judged by logging.jsonl, as chain_moe1)"
}

predict() {   # set: run_official on GPU (first of GPUS), --gpu-mem 0.92, into eval_moe/x_t2/<run>/
  local s=$1 i1 i2 d1 d2 g ts
  case $s in
    msv_id) i1=$W/msv/v1cu/items_f.jsonl; i2=$W/msv/v1cu/metadata_items.jsonl; d1=official_v1cu_f; d2=official_v1cu_meta ;;
    *) i1=$W/msv/$s/items.jsonl; i2=$W/msv/$s/metadata_items.jsonl; d1=official_$s; d2=official_${s}_meta ;;
  esac
  case $s in
    msv_id) [ "$(rows "$XROOT/$R/$d1/preds.jsonl")" = "$(rows "$W/msv/v1cu/items_f_f2.jsonl")" ] && \
            [ "$(rows "$XROOT/$R/$d2/preds.jsonl")" = "$(rows "$W/msv/v1cu/metadata_items_f2.jsonl")" ] && return 0 ;;
    *) [ "$(rows "$XROOT/$R/$d1/preds.jsonl")" = "$(rows "$W/msv/$s/items_f2.jsonl")" ] && \
       [ "$(rows "$XROOT/$R/$d2/preds.jsonl")" = "$(rows "$W/msv/$s/metadata_items_f2.jsonl")" ] && return 0 ;;
  esac
  ts=$(date +%Y%m%dT%H%M%S)
  for x in "$d1" "$d2"; do [ -e "$XROOT/$R/$x" ] && mv "$XROOT/$R/$x" "$XROOT/$R/$x.incomplete_$ts"; done
  mkdir -p "$XROOT/$R/$d1" "$XROOT/$R/$d2"
  g=${GPUS%%,*}
  until all_empty3 "$g"; do sleep 120; done
  log "predictions on $s (GPU $g)"
  ( cd "$CODE" && source envs/train/env.sh && CUDA_VISIBLE_DEVICES=$g uv run --project envs/train --no-sync python \
      -m eval.harness_replica.run_official --model "$C/$R/export" --items "$i1" --out "$XROOT/$R/$d1/preds.jsonl" \
      --meta-items "$i2" --meta-out "$XROOT/$R/$d2/preds.jsonl" --gpu-mem 0.92 ) >> "$L/eval_x_t2_$s.log" 2>&1 \
    || { log "predictions on $s FAILED ($L/eval_x_t2_$s.log)"; return 1; }
}

judge() {   # X's Pass-1 prompts that no judged pair holds
  local d n g
  d=$JD/S_$(date +%Y%m%dT%H%M%S)_x
  mkdir -p "$d"
  gate pending --out "$d/pending.jsonl" > "$d/pending.log" 2>&1 || { mv "$d" "$JD/X_${d##*/S_}"; return 1; }
  n=$(grep '^{"pending"' "$d/pending.log" | tail -1 | jq -r .pending 2>/dev/null)
  case $n in ''|*[!0-9]*) mv "$d" "$JD/X_${d##*/S_}"; return 1 ;; esac
  [ "$n" = 0 ] && { rm -f "$d"/*; rmdir "$d"; log "judge: nothing pending"; return 0; }
  g=${GPUS%%,*}
  until all_empty3 "$g"; do sleep 120; done
  ( cd "$CODE" && source envs/train/env.sh && CUDA_VISIBLE_DEVICES=$g uv run --project envs/train --no-sync python \
      -m eval.judge.run_local_judge --model "$JUDGE" --requests "$d/pending.jsonl" --out "$d/verdicts.jsonl" ) \
      > "$d/judge.log" 2>&1
  [ "$(rows "$d/verdicts.jsonl")" = "$n" ] || { log "judge FAILED ($d; renamed X_)"; mv "$d" "$JD/X_${d##*/S_}"; return 1; }
  log "judge: $n prompts judged ($d)"
}

dev_line() { printf '%s\t%s\t%s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$CALLER" "$1" >> "$L/dev_access.log"; }
look_lines() { grep -F "$CALLER" "$L/dev_access.log" 2>/dev/null | grep -F " cand=X "; }
dev() {   # gpu args...: dev_score on the dev snapshot (aggregates only)
  local g=$1; shift
  ( cd "$CODE" && source envs/train/env.sh && CUDA_VISIBLE_DEVICES=$g uv run --project envs/train --no-sync python \
      -m eval.harness_replica.sanity.dev_score --snapshot "$SNAP" "$@" )
}
look() {   # X's ONE dev look with E9's four stock scorings (only after the prelook authorized it)
  local pre=$W/eval_moe/gate_x_t2/prelook.json runs=() models=() mems=() i g gl=() rc=0 pids=() line ends=""
  [ "$(jq -r .status "$pre" 2>/dev/null)" = LOOK_AUTHORIZED ] || fail "no authorized look"
  if look_lines | grep -q 'XT2-DEV-LOOK-START '; then
    look_lines | grep -q 'XT2-DEV-LOOK-END ' && { log "X's look was taken already"; return 0; }
    fail "X's look started and did not finish (no END line): never a second look"
  fi
  code_ok || fail "code changed before the look"
  runs=("$R"); models=("$C/$R/export"); mems=(0.92)
  while read -r a b c; do [ -n "$a" ] && { runs+=("$a"); models+=("$b"); mems+=("$c"); }; done <<< "$E9_RUNS"
  for i in "${!runs[@]}"; do
    [ ! -e "$L/dev_scores/${runs[$i]}@${SNAP:0:12}.json" ] || fail "${runs[$i]} has a dev aggregate before the look"
    [ -f "${models[$i]}/config.json" ] || fail "no model folder ${models[$i]}"
  done
  IFS=, read -r -a gl <<< "$GPUS"
  until all_empty3 "${gl[@]}"; do sleep 120; done
  dev_line "XT2-DEV-LOOK-START cand=X run=$R prelook_sha256=$(sha "$pre") eval_tree=$EVAL_TREE code=$COMMIT runs=$(IFS=,; echo "${runs[*]}")"
  log "X's dev look started (runs ${runs[*]})"
  for i in "${!runs[@]}"; do                      # inference: up to one run per GPU at a time
    g=${gl[$(( i % ${#gl[@]} ))]}
    ( dev "$g" infer --model "${models[$i]}" --run "${runs[$i]}" --gpu-mem "${mems[$i]}" >> "$L/eval_dev_${runs[$i]}@${SNAP:0:12}.log" 2>&1 ) &
    pids+=($!)
    if [ ${#pids[@]} -eq ${#gl[@]} ] || [ "$i" -eq $(( ${#runs[@]} - 1 )) ]; then
      for p in "${pids[@]}"; do wait "$p" || rc=1; done; pids=()
    fi
  done
  if [ $rc = 0 ]; then
    for i in "${!runs[@]}"; do
      g=${gl[$(( i % ${#gl[@]} ))]}
      ( dev "$g" judge --run "${runs[$i]}" --model "$JUDGE" >> "$L/eval_dev_${runs[$i]}@${SNAP:0:12}.log" 2>&1 ) &
      pids+=($!)
      if [ ${#pids[@]} -eq ${#gl[@]} ] || [ "$i" -eq $(( ${#runs[@]} - 1 )) ]; then
        for p in "${pids[@]}"; do wait "$p" || rc=1; done; pids=()
      fi
    done
  fi
  [ $rc = 0 ] && { dev "${gl[0]}" judge-meta --run "${runs[@]}" --model "$JUDGE" >> "$L/eval_dev_x_t2_judge_meta@${SNAP:0:12}.log" 2>&1 || rc=1; }
  if [ $rc = 0 ]; then
    for i in "${!runs[@]}"; do
      ( cd "$CODE" && source envs/train/env.sh && CUDA_VISIBLE_DEVICES= uv run --project envs/train --no-sync python \
          -m eval.harness_replica.sanity.dev_score --snapshot "$SNAP" score --run "${runs[$i]}" ) \
          >> "$L/eval_dev_${runs[$i]}@${SNAP:0:12}.log" 2>&1 || rc=1
    done
  fi
  for i in "${!runs[@]}"; do ends="$ends sha256[${runs[$i]}]=$(sha "$L/dev_scores/${runs[$i]}@${SNAP:0:12}.json")"; done
  dev_line "XT2-DEV-LOOK-END cand=X run=$R rc=$rc$ends"
  [ $rc = 0 ] || fail "the dev look did not complete (rc $rc); do not read the aggregates before the gate's final"
  log "X's dev look done (aggregates written; not read here)"
}

if [ "${CHAIN_X_T2_TEST:-0}" = 1 ]; then return 0 2>/dev/null || exit 0; fi
[ "$E5_SHA" != @@REVIEW@@ ] || { echo "a review copy: it does not run"; exit 2; }
mkdir -p "$ST" "$XROOT" "$JD"
exec 9>>"$ST/chain.lock"; flock -n 9 || { echo "another chain_x_t2 instance runs"; exit 1; }
trap 'log "CHAIN-X-T2-FAILED (signal)"; exit 1' TERM INT
log "chain x_t2 started (driver pid $$; code $CODE at $COMMIT)"
if [ ! -e "$ST/trained" ]; then
  if [ ! -e "$C/$R" ]; then
    guards
    log "guards passed: launching $R"
    train
  fi
  if ! trained_ok; then
    guards                                       # waits while any MoE training (an orphaned one too) still runs
    if ! trained_ok && [ ! -e "$ST/resumed" ] && [ -n "$(last_ckpt)" ]; then
      touch "$ST/resumed"
      log "training incomplete: one resume from $(last_ckpt) (standing rule)"
      train --resume_from_checkpoint "$(last_ckpt)"
    fi
  fi
  trained_ok || fail "training incomplete ($(last_ckpt))"
  touch "$ST/trained"; log "X-T2-TRAINED: $R ($(last_ckpt))"
fi
if ! export_ok; then
  if ! { true >&8; } 2>/dev/null; then              # a restart after training: take the MoE lock for the export
    exec 8>>"$MOE_LOCK"; until flock -n 8; do sleep 120; done
  fi
  ( cd "$CODE" && "${PY[@]}" -m package.export --checkpoint "$(last_ckpt)" --out "$C/$R/export" --sibling Qwen/Qwen3.6-35B-A3B --track 2 ) \
      > "$L/export_$R.log" 2>&1
  export_ok || fail "export of $R failed ($L/export_$R.log)"
fi
{ true >&8; } 2>/dev/null && { flock -u 8; exec 8>&-; log "MoE training lock released (training and export done)"; }
log "X-T2-EXPORTED: $C/$R/export. Eligible for deletion under E10 (iii)/(iv) once the coordinator verifies the export: $(last_ckpt)/global_step* and the 16-bit copy in $(last_ckpt) (not deleted here)"
for s in msv_id new_v9_ext5 new_v9_ext6 unseen_v92; do predict "$s" || predict "$s" || fail "predictions on $s"; done
judge || judge || fail "judge"
if [ ! -s "$W/eval_moe/gate_x_t2/prelook.json" ]; then
  gate prelook >> "$CL" 2>&1; rc=$?
  case $rc in 0|10) ;; *) fail "the gate's prelook refused (exit $rc; eval_moe/gate_x_t2/refused_*)" ;; esac
fi
if [ "$(jq -r .status "$W/eval_moe/gate_x_t2/prelook.json")" = LOOK_AUTHORIZED ]; then
  look
  if [ ! -s "$W/eval_moe/gate_x_t2/final.json" ]; then
    gate final >> "$CL" 2>&1; rc=$?
    case $rc in 0|10) ;; *) fail "the gate's final refused (exit $rc)" ;; esac
  fi
fi
log "X DECIDED: $(jq -r .status "$W/eval_moe/gate_x_t2/final.json" 2>/dev/null || jq -r .status "$W/eval_moe/gate_x_t2/prelook.json")"
log "end"
'''


def render(code: Path, commit: str, out: Path, review: bool) -> dict:
    info = check_code(code, commit)
    if review:
        e5_sha, e5_note = REVIEW, "review copy"
    else:
        rec = json.loads(E5_RECORD.read_text()) if E5_RECORD.is_file() else {}
        if rec.get("status") != "GO":
            raise Refused(f"E5 is {rec.get('status') or 'not decided'}: X's chain is written only on GO")
        e5_sha, e5_note = sha256_file(E5_RECORD), "GO"
    if (W / "ckpt" / RUN).exists() and not review:
        raise Refused(f"{W / 'ckpt' / RUN} exists")
    judge = "/home/prachh/work/cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B-FP8/snapshots/" \
            "9d1823d2dee688a6b25e77009dc727688c44936e"
    vals = {"GENERATED": dt.datetime.now(CET).isoformat(timespec="seconds"), "CODE": str(code), "COMMIT": commit,
            "EVAL_TREE": info["eval_tree"], "GITREPO": str(REPO), "E5": str(E5_RECORD), "E5_SHA": e5_sha,
            "SEED": str(SEED), "GPUS": GPUS, "RUN": RUN, "DATA": str(DATA), "DATA_GO": str(DATA_GO),
            "DATA_ROWS": str(DATA_ROWS), "DATA_SHA": DATA_SHA, "MIN_FREE_GIB": str(MIN_FREE_GIB), "SNAP": SNAP,
            "JUDGE": judge, "E9_RUNS": e9_lines(), "STATE": str(out.parent / "state"), "SELF": str(out),
            "REVIEW": REVIEW, "MOE_LOCK": str(MOE_LOCK)}
    text = TEMPLATE
    for k, v in vals.items():
        text = text.replace(f"@@{k}@@", v)
    left = re.findall(r"@@[A-Z0-9_]+@@", text)
    if left:
        raise Refused(f"unfilled placeholders {left}")
    if out.exists():
        raise Refused(f"{out} exists: write a new chain to a new path")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    os.chmod(out, 0o500)
    return {"out": str(out), "sha256": sha256_file(out), "e5": e5_note, **info}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("write", "render"):
        s = sub.add_parser(name)
        s.add_argument("--code", required=True, type=Path)
        s.add_argument("--code-commit", required=True)
        s.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        print(json.dumps(render(a.code.resolve(), a.code_commit, a.out, review=a.cmd == "render")))
        return 0
    except Refused as e:
        print(f"x_t2_chain {a.cmd}: REFUSED: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
