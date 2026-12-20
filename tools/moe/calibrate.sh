#!/bin/bash
# tools/moe/calibrate.sh: X_P calibration and keep-set selection (docs/overhaul_addendum_moe_2026-12-20.md 2.3 steps
# 1-2; tools/moe/prune_experts.py has the method). GPUs 3-6 only.
#   tools/moe/calibrate.sh <gpus: a subset of 3,4,5,6> <X_U export dir> <work dir>
#   e.g. tools/moe/calibrate.sh 3,4,5,6 /home/prachh/work/mmbu/ckpt/sft_t3_q36moe_v94_nr/export \
#        /home/prachh/work/mmbu/eval_moe/prune_k72
# 1. rows (CPU; skipped when <work>/rows.json exists: run it ahead of the GPU slot, about 5-10 min, no GPU)
# 2. calibrate 4,096 rows: plan, one worker per GPU (a whole replica of the 65.4 GiB model each), merge
# 3. select --precheck (CPU): exit 3 = every candidate's mean half-split Jaccard < 0.8 -> 8,192 rows first
# 4. select: one worker per GPU (512 rows x 5 forwards), then --decide; exit 3 = the chosen keep-set's Jaccard < 0.8
#    -> calibrate 8,192 rows, precheck and select once more (the rule doubles once)
# Result: <work>/keep_experts.json (+ select_report.json, candidates.json, stats.json, rows.json); exit 0.
# Refuses: a GPU outside 3-6; a GPU running any compute process other than the MoE route's reservation
# (tools/moe/gpu_reserve.py, --mmbu-moe-reservation in its cmdline), so nothing runs next to a training run; a GPU with
# less than MIN_FREE_MIB free. Re-running resumes: finished calibration and selection rows are kept.
# Guards (both scripts; V3's review): GPUs 3-6 only, each carrying the MoE route's reservation (tools/moe/gpu_reserve.py,
# --mmbu-moe-reservation, started by tools/moe/gpus36.sh take) and no other compute process, so the user's harvest loop
# cannot restart its server under us and nothing runs next to a training run; eval_moe/locks/gpu<g>.lock of each GPU
# held for the whole run (score_moe.sh takes the same locks); never after Wed 2026-12-23 18:00 CET (U3's latest
# release); the work directory under /home/prachh/work/mmbu/eval_moe/ (checked before anything is written).
set -uo pipefail
umask 077
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT" || exit 2
if [ $# -ne 3 ]; then sed -n '2,/^set -uo pipefail/p' "$0" | sed '$d'; exit 2; fi
GPUS=$1; MODEL=$2; WORK=$3
MIN_FREE_MIB=${MIN_FREE_MIB:-72000}
IFS=, read -ra G <<< "$GPUS"
[ "${#G[@]}" -ge 1 ] || { echo "refused: no GPU given"; exit 2; }
for g in "${G[@]}"; do case "$g" in 3|4|5|6) ;; *) echo "refused: GPU '$g' (only 3, 4, 5, 6)"; exit 2 ;; esac; done
[ "$(printf '%s\n' "${G[@]}" | sort -u | wc -l)" -eq "${#G[@]}" ] || { echo "refused: a GPU is listed twice"; exit 2; }
W=${#G[@]}
LATEST_RELEASE=$(date -d 2026-12-23T18:00:00+01:00 +%s)        # U3: GPUs 3-6 back by Wed Dec 23 18:00 CET
[ "$(date +%s)" -lt "$LATEST_RELEASE" ] || { echo "refused: past Wed 2026-12-23 18:00 CET (U3's latest release of GPUs 3-6)"; exit 2; }
case $(readlink -m "$WORK") in
  /home/prachh/work/mmbu/eval_moe/?*) ;;
  *) echo "refused: work dir $WORK must be under /home/prachh/work/mmbu/eval_moe/ (MoE outputs; never eval/ or eval_v95/)"; exit 2 ;;
esac
GLK=/home/prachh/work/mmbu/eval_moe/locks
mkdir -p "$GLK" || exit 2
for g in "${G[@]}"; do      # held until this script exits (score_moe.sh and probe-style blocks take the same locks)
  exec {lfd}>>"$GLK/gpu$g.lock"
  flock -n "$lfd" || { echo "refused: GPU $g is held by another MoE block ($GLK/gpu$g.lock)"; exit 2; }
done
mkdir -p "$WORK/logs" || exit 2
LOG="$WORK/logs/calibrate.log"
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }

gpu_check() {  # every GPU of G: our reservation and no other compute process, at least MIN_FREE_MIB free
  local g uuid u pid cmd free seen
  for g in "${G[@]}"; do
    uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g="$g" '$1==g {print $2}')
    [ -n "$uuid" ] || { log "refused: GPU $g not found"; return 1; }
    seen=0
    while IFS=', ' read -r u pid; do
      [ "$u" = "$uuid" ] || continue
      cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)
      case "$cmd" in *--mmbu-moe-reservation*) seen=1 ;; *) log "refused: GPU $g runs pid $pid (${cmd:-unreadable})"; return 1 ;; esac
    done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader)
    [ "$seen" = 1 ] || { log "refused: GPU $g does not carry the MoE route's reservation (tools/moe/gpus36.sh take first)"; return 1; }
    free=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v g="$g" '$1==g {print $2}')
    [ "${free:-0}" -ge "$MIN_FREE_MIB" ] || { log "refused: GPU $g has ${free:-?} MiB free (< $MIN_FREE_MIB)"; return 1; }
  done
}

export TMPDIR=/home/prachh/work/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export NUMPY_MADVISE_HUGEPAGE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset VIRTUAL_ENV
# shellcheck disable=SC1091
source envs/train/env.sh
PY=(uv run --project envs/train --no-sync python -m tools.moe.prune_experts)
cpu() { CUDA_VISIBLE_DEVICES= "${PY[@]}" "$@" 2>&1 | tee -a "$LOG"; return "${PIPESTATUS[0]}"; }

on_gpus() {  # on_gpus <name> <args...>: one worker per GPU (--worker i --workers W), wait for all
  local name=$1; shift
  local i pids=() rc=0
  for i in "${!G[@]}"; do
    CUDA_VISIBLE_DEVICES=${G[$i]} "${PY[@]}" "$@" --worker "$i" > "$WORK/logs/${name}_w$i.log" 2>&1 &
    pids+=($!)
    log "$name worker $i on GPU ${G[$i]}: pid ${pids[-1]} (log $WORK/logs/${name}_w$i.log)"
  done
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { rc=1; log "$name worker $i FAILED (tail of its log below)"; tail -5 "$WORK/logs/${name}_w$i.log" | tee -a "$LOG"; }
  done
  return $rc
}

calibrate() {  # calibrate <n_cal>
  local n=$1
  log "calibrate: $n rows on GPUs $GPUS"
  cpu calibrate --work "$WORK" --plan --n-cal "$n" --workers "$W" || return 1
  gpu_check || return 1
  on_gpus "calib_$n" calibrate --work "$WORK" --model "$MODEL" || return 1
  cpu calibrate --work "$WORK" --merge --n-cal "$n"
}

select_keep() {  # precheck already done; workers then decide; returns decide's exit code (0, 3 or 1)
  gpu_check || return 1
  on_gpus select select --work "$WORK" --model "$MODEL" --workers "$W" || return 1
  cpu select --work "$WORK" --decide
}

log "calibrate.sh start: GPUs $GPUS, model $MODEL, work $WORK, code $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null)"
gpu_check || exit 1
if [ ! -f "$WORK/rows.json" ]; then
  log "rows.json missing: rendering the rows on CPU now (GPUs wait)"
  cpu rows --model "$MODEL" --work "$WORK" || { log "CALIBRATE-FAILED: rows"; exit 1; }
fi
N=4096
calibrate $N || { log "CALIBRATE-FAILED: calibrate $N"; exit 1; }
cpu select --work "$WORK" --precheck; rc=$?
if [ $rc -eq 3 ]; then
  N=8192; log "precheck: every candidate below the Jaccard bar: doubling to $N rows"
  calibrate $N || { log "CALIBRATE-FAILED: calibrate $N"; exit 1; }
  cpu select --work "$WORK" --precheck; rc=$?
fi
[ $rc -eq 0 ] || { log "CALIBRATE-FAILED: precheck exit $rc"; exit 1; }
select_keep; rc=$?
if [ $rc -eq 3 ] && [ $N -eq 4096 ]; then
  N=8192; log "decide: the chosen keep-set is below the Jaccard bar: doubling to $N rows"
  calibrate $N || { log "CALIBRATE-FAILED: calibrate $N"; exit 1; }
  cpu select --work "$WORK" --precheck || { log "CALIBRATE-FAILED: precheck after doubling"; exit 1; }
  select_keep; rc=$?
fi
[ $rc -eq 0 ] && [ -f "$WORK/keep_experts.json" ] || { log "CALIBRATE-FAILED: select exit $rc"; exit 1; }
log "CALIBRATE-DONE: $WORK/keep_experts.json ($N calibration rows); GPUs $GPUS are free again"
