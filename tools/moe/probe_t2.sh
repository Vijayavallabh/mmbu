#!/bin/bash
# Track-2 stock probe of Qwen/Qwen3.6-35B-A3B (docs/overhaul_addendum_bases_2026-12-20.md section 3.3, decision E4;
# approved by the user on 2026-12-20 at 09:35 CET: "approve all the decisions in the addendum"; both T_base readings
# required). Information only: our own sets, never dev. Every decision of what to run, on which items and how it is
# scored is in tools/moe/probe_t2.py (its READINGS); this file only schedules the GPU work.
#
# The coordinator runs a COPY of this file detached (bash reads scripts incrementally: never edit a running script):
#   cp tools/moe/probe_t2.sh /home/prachh/work/mmbu/scratch/coordinator/moe/jobs/probe_t2.sh
#   GPU=0 DEADLINE=2026-12-21T08:00:00+01:00 nohup setsid bash \
#       /home/prachh/work/mmbu/scratch/coordinator/moe/jobs/probe_t2.sh run \
#       > /home/prachh/work/mmbu/logs/probe_t2.outer.log 2>&1 < /dev/null &
#   bash tools/moe/probe_t2.sh status          (no GPU; prints which stages are complete, no score)
# Knobs:
#   GPU=<0|2|7>     the one GPU this instance uses: only the probe's slots (section 3.3 'Where' and the section 4 table);
#                   GPU 1 is never a probe slot, and 3-6 are the user's (or the MoE route's): both are refused
#   DEADLINE=<ISO>  hard stop, at or before the slot's own (refused otherwise): no stage starts with less than MIN_LEFT
#                   seconds (default 900) to go, and every GPU process this job starts is ended (timeout: TERM, then
#                   KILL 60 s later, to its whole process group) MARGIN seconds (120) before it. A stage stopped that way
#                   leaves no complete output; the next start moves the partial files aside (never deletes them) and runs
#                   the stage again.
#   The slots (CET; SLOTS below; the DEADLINE picks the slot of its GPU): no stage starts before the slot opens, i.e.
#   before its earliest time AND before the plan stage that holds that GPU has ended (chain_v95b's state markers, read
#   only; chain_v95b and chain_v95a take GPUs when they are empty, without a lock, so an empty GPU alone protects no plan
#   stage):
#     GPU 0  Sun 20 18:38 -> 19:40 (the gap before v9.5 run 1), after the V95 eval job's GPU-0 scoring (F1, M8 and the
#            M1 validity recorded, or chain_v95b's GPU0_FREE_FOR_V95), as chain_v95b's own gpu0_free;
#     GPU 0  Mon 21 04:00 -> 08:00 (before the C1 packaging), after v9.5 run 1 ended (chain_v95b state/R1_ended);
#     GPU 2  Mon 21 04:40 -> 08:15 (before G5 or X), after v9.5 run 2 ended (state/R2_ended);
#     GPU 7  Mon 21 04:40 -> 08:15, after v9.5 run 3 ended (state/R3_ended).
#   STAGES="..."    the prediction stages this instance runs, in this order (default: all, short ones first):
#                   load q36_nothink_proxy q36_nothink_sub q9_nothink_sub q9_think_sub q36_think_proxy q36_think_sub
#                   Two instances on two GPUs may split them: each stage holds its own lock and is skipped while
#                   another instance runs it. A Qwen3.6 stage first runs the load test if it has not passed.
#   REPO=<dir>      the checkout whose code runs (default the moe-route worktree /home/prachh/v/mmbu-moe)
# Stages: prepare (CPU: the subsample, the non-thinking folders, the load-test rows), the load test (Qwen3.6, arm n,
# the first 12 + 6 proxy rows as a derived MSV set, never scored: does it load and generate at TP 1 with gpu-mem 0.92;
# peak memory, MoE kernel and KV-cache lines recorded in eval_moe/probe_t2/loadtest/load.json), the prediction stages
# (eval.harness_replica.run_official, unchanged), the judge (eval.judge.run_local_judge on the prompts no judged pair
# holds), then the record (CPU, once, when every stage is complete).
# GPUs: a stage takes GPU only when it is empty (< 1000 MiB on 3 checks a minute apart) and holds
# eval_moe/locks/gpu<GPU>.lock plus, if it exists, the V95 eval job's eval_v95/locks/gpu<GPU>.lock (opened read-only:
# nothing under eval_v95 is written). Processes this job did not start are never touched.
# Outputs: /home/prachh/work/mmbu/eval_moe/probe_t2/ (never under eval/ or eval_v95/); logs logs/probe_t2*.log.
# PROBE_T2_TEST=1 (tests only): define the functions and return before any log line.
set -uo pipefail
umask 077
export GIT_OPTIONAL_LOCKS=0
REPO=${REPO:-/home/prachh/v/mmbu-moe}
W=/home/prachh/work/mmbu
ROOT=$W/eval_moe/probe_t2
L=$W/logs
CL=$L/probe_t2.log
LK=$W/eval_moe/locks
V95LK=$W/eval_v95/locks
JUDGE=/home/prachh/work/cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B-FP8/snapshots/9d1823d2dee688a6b25e77009dc727688c44936e
ALL_STAGES="load q36_nothink_proxy q36_nothink_sub q9_nothink_sub q9_think_sub q36_think_proxy q36_think_sub"
STAGES=${STAGES:-$ALL_STAGES}
GPU=${GPU:-}
DEADLINE=${DEADLINE:-}
MIN_LEFT=${MIN_LEFT:-900}
MARGIN=${MARGIN:-120}
V95B_ST=$W/scratch/coordinator/chain_v95b/state      # chain_v95b's stage markers (read only)
EVAL_GATE=$W/eval_v95/gate                            # the V95 eval job's records (read only)
T3_EVAL_LOG=$L/chain_v95_eval_t3.log
# GPU, earliest start, hard stop, the plan stage that must have ended first (bases addendum 3.3 'Where' and section 4)
SLOTS="0 2026-12-20T18:38:00+01:00 2026-12-20T19:40:00+01:00 gpu0_scored
0 2026-12-21T04:00:00+01:00 2026-12-21T08:00:00+01:00 R1_ended
2 2026-12-21T04:40:00+01:00 2026-12-21T08:15:00+01:00 R2_ended
7 2026-12-21T04:40:00+01:00 2026-12-21T08:15:00+01:00 R3_ended"
SLOT_START=0; SLOT_STOP=0; SLOT_AFTER=""
PY=(env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TMPDIR=/home/prachh/work/tmp uv run --no-sync python)
DL=0
MFD=""; VFD=""; MON=""

log() { echo "$(date -Is) $*" >> "$CL"; }
probe() { ( cd "$REPO" && "${PY[@]}" tools/moe/probe_t2.py "$@" ); }
rows() { grep -c '[^[:space:]]' "$1" 2>/dev/null; }
used() { nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9; }
left() { echo $(( DL - $(date +%s) )); }
gpu_ok() { case $1 in 0|2|7) return 0 ;; *) return 1 ;; esac; }
slot_pick() {   # GPU DL(epoch): the slot of GPU whose hard stop is at or after DL and whose start is at least MIN_LEFT
                # before DL; sets SLOT_START, SLOT_STOP (epochs) and SLOT_AFTER; 1 if none
  local g a b after sa sb
  while read -r g a b after; do
    [ "$g" = "$1" ] || continue
    sa=$(date -d "$a" +%s) && sb=$(date -d "$b" +%s) || return 1
    if [ "$2" -le "$sb" ] && [ $(( $2 - sa )) -ge "$MIN_LEFT" ]; then
      SLOT_START=$sa; SLOT_STOP=$sb; SLOT_AFTER=$after; return 0
    fi
  done <<< "$SLOTS"
  return 1
}
plan_stage_ended() {   # the plan stage that holds the slot's GPU before the slot has ended (read-only checks)
  case $SLOT_AFTER in
    gpu0_scored) [ -e "$V95B_ST/GPU0_FREE_FOR_V95" ] && return 0
                 [ -s "$EVAL_GATE/M1/validity.json" ] && [ -s "$EVAL_GATE/M8_stock_qwen35_9b/m8.json" ] \
                   && grep -q 'F1 scored' "$T3_EVAL_LOG" 2>/dev/null ;;
    R1_ended|R2_ended|R3_ended) [ -e "$V95B_ST/$SLOT_AFTER" ] ;;
    *) return 1 ;;
  esac
}
slot_open() { [ "$(date +%s)" -ge "$SLOT_START" ] && plan_stage_ended; }
wait_slot() {   # until the slot opens (no stage lock is held meanwhile, so an instance started early for a later slot
                # cannot starve one in an earlier slot); 1 if it does not open MIN_LEFT before the deadline
  local last=0
  until slot_open; do
    [ "$(left)" -ge "$MIN_LEFT" ] || { log "the slot of GPU $GPU did not open before the deadline: no stage run"; return 1; }
    if [ $(( $(date +%s) - last )) -ge 1800 ]; then
      log "waiting for the slot of GPU $GPU (from $(date -d "@$SLOT_START" -Is), after $SLOT_AFTER)"; last=$(date +%s)
    fi
    sleep 120
  done
}
empty3() {   # GPU $1 below 1000 MiB on 3 checks a minute apart
  local k m
  for k in 1 2 3; do m=$(used "$1"); [ "${m:-99999}" -lt 1000 ] || return 1; [ $k -lt 3 ] && sleep 60; done
  return 0
}
release_gpu() {
  [ -n "$VFD" ] && { flock -u "$VFD"; exec {VFD}<&-; }
  [ -n "$MFD" ] && { flock -u "$MFD"; exec {MFD}>&-; }
  VFD=""; MFD=""
}
gpu_acquire() {   # label: 0 with GPU held (our lock, the V95 lock if present, empty); 1 if too little time is left
  local lab=$1 last=0
  mkdir -p "$LK"
  while :; do
    if [ "$(left)" -lt "$MIN_LEFT" ]; then log "$lab: less than ${MIN_LEFT}s before the deadline: not started"; return 1; fi
    if ! slot_open; then
      if [ $(( $(date +%s) - last )) -ge 1800 ]; then
        log "$lab: the slot of GPU $GPU is not open yet (from $(date -d "@$SLOT_START" -Is), after $SLOT_AFTER)"
        last=$(date +%s)
      fi
      sleep 120; continue
    fi
    exec {MFD}>>"$LK/gpu$GPU.lock"
    if flock -n "$MFD"; then
      if [ -f "$V95LK/gpu$GPU.lock" ]; then
        exec {VFD}<"$V95LK/gpu$GPU.lock"
        flock -n "$VFD" || { exec {VFD}<&-; VFD=""; }
      fi
      if { [ ! -f "$V95LK/gpu$GPU.lock" ] || [ -n "$VFD" ]; } && empty3 "$GPU"; then
        log "$lab: GPU $GPU held ($(used "$GPU") MiB used)"; return 0
      fi
      release_gpu
    else
      exec {MFD}>&-; MFD=""
    fi
    if [ $(( $(date +%s) - last )) -ge 1800 ]; then
      log "$lab: waiting for GPU $GPU (empty and unlocked; now $(used "$GPU") MiB)"; last=$(date +%s)
    fi
    sleep 120
  done
}
peak_start() {   # file: the GPU's highest memory.used (MiB) every 5 s while the stage runs
  echo 0 > "$1"
  ( while :; do m=$(used "$GPU"); p=$(cat "$1" 2>/dev/null); [ "${m:-0}" -gt "${p:-0}" ] && echo "$m" > "$1"; sleep 5; done ) &
  MON=$!
}
peak_stop() { [ -n "$MON" ] && { kill "$MON" 2>/dev/null; wait "$MON" 2>/dev/null; }; MON=""; }
stage_lock() {   # stage: hold <root>/locks/<stage>.lock for this process's life (1 if another instance runs it)
  local fd
  mkdir -p "$ROOT/locks"
  exec {fd}>>"$ROOT/locks/$1.lock"
  flock -n "$fd"
}
q36_loaded() { probe complete load; }

run_official() {   # stage args-json logfile: the GPU process, under the deadline; returns its exit status. Every item
                   # file is an MSV file or a derived MSV set (eval.msv provenance), read through eval.msv
  local st=$1 a=$2 lg=$3 model items out mitems mout gm secs
  model=$(jq -r .model <<< "$a"); items=$(jq -r .items <<< "$a"); out=$(jq -r .out <<< "$a")
  mitems=$(jq -r '.meta_items // empty' <<< "$a"); mout=$(jq -r '.meta_out // empty' <<< "$a")
  gm=$(jq -r .gpu_mem <<< "$a")
  secs=$(( $(left) - MARGIN ))
  [ "$secs" -gt 60 ] || return 124
  mkdir -p "$(dirname "$out")"; [ -n "$mout" ] && mkdir -p "$(dirname "$mout")"
  log "$st: run_official on GPU $GPU (model $model, gpu-mem $gm, at most ${secs}s)"
  ( cd "$REPO" && source envs/train/env.sh && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 \
      MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 && \
      CUDA_VISIBLE_DEVICES=$GPU timeout -k 60 "$secs" uv run --project envs/train --no-sync \
      python -m eval.harness_replica.run_official --model "$model" --items "$items" --out "$out" \
        ${mitems:+--meta-items "$mitems" --meta-out "$mout"} --gpu-mem "$gm" ) >> "$lg" 2>&1
}

load_record() {   # ok rc seconds peakfile logfile: eval_moe/probe_t2/loadtest/load.json (the load test's facts)
  local ok=$1 rc=$2 s=$3 pk=$4 lg=$5 lines
  lines=$(grep -aiE 'moe|kv cache|concurrency|backend|gpu_memory_utilization|out of memory|CUDA error|Traceback' "$lg" \
          | tail -60 | jq -R . | jq -s .)
  jq -n --argjson ok "$ok" --argjson rc "$rc" --argjson s "$s" --argjson peak "$(cat "$pk" 2>/dev/null || echo 0)" \
        --argjson lines "${lines:-[]}" --arg gpu "$GPU" --arg at "$(date -Is)" --arg log "$lg" \
        --arg vllm "$(cd "$REPO" && CUDA_VISIBLE_DEVICES= uv run --project envs/train --no-sync python -c \
                       'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null)" \
    '{ok: $ok, exit: $rc, seconds: $s, peak_mib: $peak, gpu: $gpu, at: $at, log: $log, vllm: $vllm,
      model: "Qwen/Qwen3.6-35B-A3B (arm n folder)", tensor_parallel: 1, gpu_memory_utilization: 0.92,
      rows: "the first 12 Pass-1 + 6 Pass-2 proxy rows (a derived MSV set), never scored", log_lines: $lines}' \
    > "$ROOT/loadtest/load.json.tmp" && mv "$ROOT/loadtest/load.json.tmp" "$ROOT/loadtest/load.json"
}

run_stage() {   # stage: 0 done (or complete, or run by another instance), 1 not done before the deadline, 2 stop and ask
  local st=$1 a f ts rc t0 lg pk
  if probe complete "$st"; then log "$st: complete"; return 0; fi
  stage_lock "$st" || { log "$st: another instance holds its lock: skipped here"; return 0; }
  if probe complete "$st"; then log "$st: complete"; return 0; fi
  a=$(probe stage-args "$st" 2>> "$CL") || { log "ABORT: $st: stage-args refused"; return 2; }
  if [ "$(jq -r .q36 <<< "$a")" = true ] && [ "$st" != load ] && ! q36_loaded; then
    run_stage load; rc=$?
    [ $rc = 2 ] && return 2
    q36_loaded || { log "$st: the load test has not passed yet (here or in another instance): not started"; return 1; }
  fi
  [ -f "$(jq -r .model <<< "$a")/config.json" ] || { log "ABORT: $st: no model folder $(jq -r .model <<< "$a")"; return 2; }
  ts=$(date +%Y%m%dT%H%M%S)
  for f in "$(jq -r .out <<< "$a")" "$(jq -r '.meta_out // empty' <<< "$a")"; do
    [ -n "$f" ] && [ -e "$f" ] && { mv "$f" "$f.incomplete_$ts"; log "$st: partial $f moved aside"; }
  done
  gpu_acquire "$st" || return 1
  lg=$L/probe_t2_$st.log; pk=$ROOT/peak_$st.mib
  mkdir -p "$ROOT/loadtest"
  peak_start "$pk"; t0=$(date +%s)
  run_official "$st" "$a" "$lg"; rc=$?
  peak_stop; release_gpu
  if [ "$st" = load ]; then
    if [ $rc = 0 ] && [ "$(rows "$ROOT/loadtest/preds_p1.jsonl")" = 12 ] && [ "$(rows "$ROOT/loadtest/preds_p2.jsonl")" = 6 ]; then
      load_record true 0 $(( $(date +%s) - t0 )) "$pk" "$lg"
      log "load: Qwen3.6 loaded and generated at TP 1, gpu-mem 0.92 (peak $(cat "$pk") MiB, $(( $(date +%s) - t0 ))s)"
      return 0
    fi
    load_record false "$rc" $(( $(date +%s) - t0 )) "$pk" "$lg"
    if [ $rc = 124 ] || [ $rc = 137 ]; then log "load: stopped at the deadline"; return 1; fi
    log "ABORT: load test failed (exit $rc; $lg; $ROOT/loadtest/load.json): Qwen3.6 does not load or generate at TP 1" \
        "with gpu-mem 0.92 here: stop and ask"
    return 2
  fi
  if [ $rc = 124 ] || [ $rc = 137 ]; then log "$st: stopped at the deadline (exit $rc)"; return 1; fi
  if [ $rc != 0 ] || ! probe complete "$st"; then log "ABORT: $st failed (exit $rc; $lg): stop and ask"; return 2; fi
  log "$st: done ($(( $(date +%s) - t0 ))s, peak $(cat "$pk") MiB)"
}

judge_stage() {   # 0 judged (or nothing pending), 1 not done before the deadline, 2 stop and ask
  local d n rc secs fd
  mkdir -p "$ROOT/judge" "$ROOT/locks"
  exec {fd}>>"$ROOT/locks/judge.lock"
  flock -n "$fd" || { log "judge: another instance judges"; return 1; }
  d=$ROOT/judge/S_$(date +%Y%m%dT%H%M%S)_probe
  mkdir -p "$d"
  if ! probe pending --out "$d/pending.jsonl" > "$d/pending.log" 2>&1; then
    log "judge: pending refused ($d/pending.log; renamed X_)"; mv "$d" "$ROOT/judge/X_${d##*/S_}"; return 2
  fi
  n=$(grep '^{"pending"' "$d/pending.log" | tail -1 | jq -r .pending 2>/dev/null)
  case $n in ''|*[!0-9]*) log "judge: no pending count ($d/pending.log)"; mv "$d" "$ROOT/judge/X_${d##*/S_}"; return 2 ;; esac
  if [ "$n" = 0 ]; then rm -f "$d/pending.jsonl" "$d/pending.log"; rmdir "$d"; log "judge: nothing pending"; return 0; fi
  [ -f "$JUDGE/config.json" ] || { log "ABORT: judge snapshot $JUDGE missing"; mv "$d" "$ROOT/judge/X_${d##*/S_}"; return 2; }
  gpu_acquire "judge ($n prompts)" || { mv "$d" "$ROOT/judge/X_${d##*/S_}"; return 1; }
  secs=$(( $(left) - MARGIN ))
  ( cd "$REPO" && source envs/train/env.sh && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && \
      CUDA_VISIBLE_DEVICES=$GPU timeout -k 60 "$secs" uv run --project envs/train --no-sync python \
        -m eval.judge.run_local_judge --model "$JUDGE" --requests "$d/pending.jsonl" --out "$d/verdicts.jsonl" ) \
      > "$d/judge.log" 2>&1
  rc=$?
  release_gpu
  if [ $rc != 0 ] || [ "$(rows "$d/verdicts.jsonl")" != "$n" ]; then
    log "judge FAILED or stopped (exit $rc, $(rows "$d/verdicts.jsonl") of $n verdicts; renamed X_)"
    mv "$d" "$ROOT/judge/X_${d##*/S_}"
    [ $rc = 124 ] || [ $rc = 137 ] && return 1
    return 2
  fi
  log "judge: $n prompts judged ($d)"
}

all_complete() { local s; for s in $ALL_STAGES; do probe complete "$s" || return 1; done; }

main_run() {
  local st rc stopped=0
  gpu_ok "$GPU" || { echo "probe_t2.sh: GPU '$GPU' must be one of 0, 2, 7 (the probe's slots; 1 and 3-6 are not)"; exit 2; }
  [ -n "$DEADLINE" ] || { echo "probe_t2.sh: DEADLINE is required (the slot's hard stop)"; exit 2; }
  DL=$(date -d "$DEADLINE" +%s 2>/dev/null) || { echo "probe_t2.sh: DEADLINE '$DEADLINE' is not a time"; exit 2; }
  [ "$(left)" -ge "$MIN_LEFT" ] || { echo "probe_t2.sh: the deadline is less than ${MIN_LEFT}s away"; exit 2; }
  slot_pick "$GPU" "$DL" || { echo "probe_t2.sh: DEADLINE $DEADLINE is in no slot of GPU $GPU (hard stops: GPU 0 Sun 20" \
    "19:40 or Mon 21 08:00, GPUs 2 and 7 Mon 21 08:15; each slot's start at least MIN_LEFT before the deadline)"; exit 2; }
  for st in $STAGES; do case " $ALL_STAGES " in *" $st "*) ;; *) echo "probe_t2.sh: unknown stage $st"; exit 2 ;; esac; done
  mkdir -p "$ROOT" "$LK"
  log "start (GPU $GPU, deadline $DEADLINE, slot $(date -d "@$SLOT_START" -Is) -> $(date -d "@$SLOT_STOP" -Is) after" \
      "$SLOT_AFTER, stages: $STAGES; pid $$; job sha256 $(sha256sum "$0" | cut -c1-64);" \
      "code $REPO at $(git -C "$REPO" rev-parse --short=12 HEAD))"
  ( flock 8; probe prepare ) 8>>"$ROOT/.prepare.lock" >> "$CL" 2>&1 || { log "ABORT: prepare refused or failed"; exit 2; }
  wait_slot || { log "end: the slot never opened (status: bash tools/moe/probe_t2.sh status)"; exit 3; }
  for st in $STAGES; do
    run_stage "$st"; rc=$?
    [ $rc = 2 ] && { log "ABORT at $st: stop and ask"; exit 2; }
    [ $rc = 1 ] && { stopped=1; log "stopping before the deadline: $st not done"; break; }
  done
  if [ $stopped = 0 ] && [ "$(left)" -ge "$MIN_LEFT" ]; then
    judge_stage; rc=$?
    [ $rc = 2 ] && { log "ABORT at the judge stage: stop and ask"; exit 2; }
    if [ $rc = 0 ] && all_complete; then
      if [ -s "$ROOT/probe.json" ]; then log "record exists"
      elif probe record >> "$CL" 2>&1; then log "PROBE RECORDED ($ROOT/probe.json)"
      else log "record refused (see above): stop and ask"; exit 2; fi
    fi
  fi
  all_complete && [ -s "$ROOT/probe.json" ] && { log "end: probe complete"; exit 0; }
  log "end: probe not complete yet (status: bash tools/moe/probe_t2.sh status)"; exit 3
}

if [ "${PROBE_T2_TEST:-0}" = 1 ]; then return 0 2>/dev/null || exit 0; fi

case ${1:-} in
  status) probe status ;;
  run) main_run ;;
  *) echo "usage: GPU=<0|2|7> DEADLINE=<ISO time within the GPU's slot> probe_t2.sh run | probe_t2.sh status"; exit 2 ;;
esac
