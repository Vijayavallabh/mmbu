#!/bin/bash
# score_x2.sh: X2's scoring job (docs/overhaul_addendum_larger_2026-12-22.md section 6; bars in tools/x2/x2_gate.py).
# It runs the functions of the pinned scoring job that scored X (scratch/coordinator/jobs/score_moe.sh, sha256 below), so
# X2's predictions, judging, dry runs and dev look take X's code path. Changed here, and nothing else: the output root
# (eval_x2 instead of eval_moe), the GPUs and their locks, the gate it asks, and the names in the look's log lines
# (cand=X2, caller tools/x2/score_x2.sh). It never reads a score.
#   sets      X2 on every own set (MSV-ID, MSV-new ext5 + ext6, proxy, M1), then the judge. Needs the pins of stage score.
#   dryrun    X7's two dry runs of the pinned package X2_PACKAGE_DIR (vLLM 0.32.0, utilization 0.92 and 0.90)
#   decide    the gate's prelook; the ONE dev look, only if the gate authorized it; the gate's final
#   GPUS="0" DEADLINE=<ISO time> nohup setsid bash tools/x2/score_x2.sh <mode> \
#       > /home/prachh/work/mmbu/logs/score_x2_<mode>.outer.log 2>&1 < /dev/null &
# GPUS (required): from 0 1 2 7; never 3-6 (the user's server). A GPU is used only with all its locks held for the whole
# block and empty (< 1,000 MiB, no process) on 3 checks a minute apart: GPU 0 eval_moe/locks/gpu0.lock; GPUs 1, 2, 7
# scratch/larger_models/locks/gpu<N>.lock; and the GPU's lock in eval_v96, eval_v95 and eval_moe where that file exists.
# DEADLINE (required): when the GPUs must be free again; every GPU process is ended 2 minutes before it. No block starts with
# less than MIN_LEFT seconds left (900), the look not with less than DEV_MIN_LEFT (14400).
# Restartable: complete predictions, judged pairs and dry runs are reused, partial ones moved aside. A look that started and
# did not end is never repeated: the job stops and asks. One instance at a time (logs/score_x2.lock).
# Logs: logs/score_x2_<mode>.log. Nobody reads logs/eval_dev_<X2>* or logs/dev_scores/<X2>* before the gate's final record.
set -uo pipefail
umask 077
X2_SELF=$(readlink -f "${BASH_SOURCE[0]}")
X2_REPO=$(dirname "$(dirname "$(dirname "$X2_SELF")")")
X2_W=/home/prachh/work/mmbu
X2_JOB=$X2_W/scratch/coordinator/jobs/score_moe.sh
X2_JOB_SHA=ec9c237e4e6028494fb5b1414d98fbad771335acf6e6bc10ef4bbf05ea6830ac
X2_ROOT=$X2_W/eval_x2
X2_PINS=$X2_REPO/tools/x2/PINS.txt

x2_die() { echo "score_x2.sh: REFUSED: $*"; [ -z "${CL:-}" ] || log "REFUSED: $*"; exit 2; }
x2_pin() { sed -n "s/^$1=//p" "$X2_PINS" 2>/dev/null | head -1; }
x2_rewrite() {   # function count old new: the function again, with `old` replaced; `old` must occur exactly count times
  local body rest n
  body=$(declare -f "$1") || return 1
  rest=${body//"$3"/}; n=$(( (${#body} - ${#rest}) / ${#3} ))
  [ "$n" = "$2" ] || { echo "score_x2.sh: $1 holds '$3' $n times, not $2"; return 1; }
  eval "${body//"$3"/$4}"
}

x2_load() {   # mode: the pinned job's functions, with X2's places
  [ "$(sha256sum "$X2_JOB" 2>/dev/null | cut -d' ' -f1)" = "$X2_JOB_SHA" ] || x2_die "$X2_JOB is not the job that scored X"
  unset RES_PID_FILE MOE_LOCK POLL NOT_BEFORE
  SCORE_MOE_TEST=1 source "$X2_JOB" "$1"
  unset SCORE_MOE_TEST
  MOE=$X2_ROOT; JD=$MOE/judge; GD=$MOE/gate
  CL=$L/score_x2_$1.log
  NOREAD="do not read logs/eval_dev_<X2>* or logs/dev_scores/<X2>*: only the gate reads them, in its final phase"
  x2_rewrite predict 1 '/home/prachh/work/mmbu/eval_moe)' "$X2_ROOT)" \
    && x2_rewrite look_lines 1 'tools/moe/score_moe.sh' 'tools/x2/score_x2.sh' && x2_rewrite look_lines 1 ' cand=X ' ' cand=X2 ' \
    && x2_rewrite dev_line 1 'tools/moe/score_moe.sh' 'tools/x2/score_x2.sh' \
    && x2_rewrite dev_look 1 '$GD/X/prelook.json' '$GD/X2/prelook.json' && x2_rewrite dev_look 2 'cand=X run=' 'cand=X2 run=' \
    && x2_rewrite dev_look 6 '"X: ' '"X2: ' && x2_rewrite dev_look 6 'ABORT: X: ' 'ABORT: X2: ' \
    || x2_die "the pinned job's functions are not as expected"

  gate() { ( cd "$X2_REPO" && env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TMPDIR=/home/prachh/work/tmp \
               uv run --project "$REPO" --no-sync python "$X2_REPO/tools/x2/x2_gate.py" "$@" ); }
  self_pinned() { [ "$(sha "$X2_SELF")" = "$(x2_pin SCORE_JOB_SHA256)" ]; }
  wait_pins() {   # no waiting: the pins of this stage hold now, or nothing runs
    local s=score; [ "$MODE" = sets ] || s=decide
    self_pinned || x2_die "this file is not the pinned job (SCORE_JOB_SHA256)"
    gate check-pins --for $s >> "$CL" 2>&1 || x2_die "the gate's check-pins failed for $s (see $CL)"
    log "pins OK for $s"
  }
  gpus_ok() {
    local g; [ -n "${GPUS// /}" ] || return 1
    for g in $GPUS; do case $g in 0|1|2|7) ;; *) return 1 ;; esac; done
  }
  dl_of() { echo "${DL0:-0}"; }
  usable3() {   # GPU $1 empty on 3 checks a minute apart; a failed query counts as not empty
    local g=$1 k u apps m
    for k in 1 2 3; do
      m=$(used "$g"); [ "${m:-99999}" -lt 1000 ] || return 1
      u=$(gpu_uuid "$g"); [ -n "$u" ] || return 1
      apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null) || return 1
      ! grep -qF "$u" <<< "$apps" || return 1
      [ $k = 3 ] || sleep 60
    done
  }
  X2_FDS=()
  x2_lock() {   # GPU: every lock of it, without waiting; 1 = nothing held
    local g=$1 fd f own
    own=$X2_W/scratch/larger_models/locks/gpu$g.lock; [ "$g" != 0 ] || own=$X2_W/eval_moe/locks/gpu0.lock
    X2_FDS=()
    exec {fd}>>"$own" || return 1
    X2_FDS+=("$fd"); flock -n "$fd" || { gpu_release; return 1; }
    for f in "$X2_W"/{eval_v96,eval_v95,eval_moe}/locks/gpu"$g".lock; do
      { [ -e "$f" ] && [ "$f" != "$own" ]; } || continue
      exec {fd}<"$f" || { gpu_release; return 1; }
      X2_FDS+=("$fd"); flock -n "$fd" || { gpu_release; return 1; }
    done
  }
  gpu_release() {
    local fd
    for fd in "${X2_FDS[@]}"; do flock -u "$fd"; exec {fd}>&-; done
    X2_FDS=(); GPU=""
  }
  gpu_acquire() {   # label [need]: GPU = the first of GPUS that is locked, empty and has need seconds left; waits; 1 = no time left
    local lab=$1 need=${2:-$MIN_LEFT} g last=0
    while [ "$(left_of any)" -ge "$need" ]; do
      for g in $GPUS; do
        x2_lock "$g" || continue
        if usable3 "$g" && [ "$(left_of "$g")" -ge "$need" ]; then
          GPU=$g; log "$lab: GPU $g (locks held; deadline $DEADLINE)"; return 0
        fi
        gpu_release
      done
      if [ $(( $(date +%s) - last )) -ge 1800 ]; then log "$lab: waiting for a free GPU of $GPUS"; last=$(date +%s); fi
      sleep 120
    done
    log "$lab: not started: less than ${need}s before the deadline $DEADLINE"; return 1
  }
}

x2_sets() {
  local run
  wait_pins
  gate begin >> "$CL" 2>&1 || x2_die "the gate did not open the scoring (see $CL)"
  run=$(x2_pin X2_RUN)
  predict_sets "$run" "$C/$run/export" "$MOE_GPU_MEM" $ALL_SETS || { log "stopped: predictions incomplete (start again to resume)"; exit 1; }
  judge "x2_$run" "$run" || { log "stopped: judge incomplete (start again to resume)"; exit 1; }
  log "end"
}
x2_status() { jq -r '.status // "unreadable"' "$GD/X2/$1.json" 2>/dev/null || echo none; }
x2_decide() {
  local rc
  wait_pins
  if [ ! -e "$GD/X2/prelook.json" ]; then
    gate decide --phase prelook >> "$CL" 2>&1; rc=$?
    case $rc in 0|10) ;; *) log "ABORT: prelook exit $rc (refused or failed): stop and ask"; exit 1 ;; esac
  fi
  if [ "$(x2_status prelook)" = LOOK_AUTHORIZED ] && [ ! -e "$GD/X2/final.json" ]; then
    # verify refuses any trace of a dev access, so it runs only before the look; a look that has begun is judged by dev_look
    if ! past "$(jq -r .plan.k4_latest "$GD/X2/prelook.json")" && [ -z "$(look_lines)" ]; then
      gate verify >> "$CL" 2>&1 || { log "ABORT: the authorization does not stand: stop and ask"; exit 1; }
    fi
    dev_look || exit 1
    gate decide --phase final >> "$CL" 2>&1; rc=$?
    case $rc in 0|10) ;; *) log "ABORT: final exit $rc (refused or failed): stop and ask ($NOREAD)"; exit 1 ;; esac
  fi
  rc=$(x2_status final); [ "$rc" != none ] || rc=$(x2_status prelook)
  log "X2 DECIDED: $rc"; log "end"
}

x2_main() {
  local why
  case ${1:-} in sets|dryrun|decide) ;; *) echo "usage: GPUS=.. DEADLINE=.. score_x2.sh sets|dryrun|decide"; return 2 ;; esac
  GPUS=${GPUS:-}; DEADLINE=${DEADLINE:-}
  [ -n "${GPUS// /}" ] && [ -n "$DEADLINE" ] || { echo "score_x2.sh: GPUS and DEADLINE are required"; return 2; }
  x2_load "$1"
  gpus_ok || { echo "score_x2.sh: GPUS '$GPUS' must name only GPUs 0, 1, 2, 7"; return 2; }
  why=$(deadlines_ok); [ -z "$why" ] || { echo "score_x2.sh: $why"; return 2; }
  deadlines_ok > /dev/null                         # sets DL0 in this shell
  mkdir -p "$JD" "$GD"
  exec 9>"$L/score_x2.lock"
  flock -n 9 || { echo "score_x2.sh: another instance holds $L/score_x2.lock"; return 1; }
  log "start $1 (GPUs $GPUS, deadline $DEADLINE, pid $$, sha256 $(sha "$X2_SELF"))"
  case $1 in
    sets) x2_sets ;;
    dryrun) mode_dryrun XP "$(x2_pin X2_PACKAGE_DIR)" ;;
    decide) x2_decide ;;
  esac
}
[ "${SCORE_X2_TEST:-0}" = 1 ] || { x2_main "$@"; exit $?; }
