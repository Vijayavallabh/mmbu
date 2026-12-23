#!/bin/bash
# score_x3.sh: the scoring job of X3 and of its fallback U (docs/overhaul_addendum_x3_2026-12-23.md; bars in tools/x3/x3_gate.py).
# From tools/x2/score_x2.sh. It runs the functions of the pinned job that scored X and X2 (scratch/coordinator/jobs/score_moe.sh, sha256
# below), so predictions, judging, dry runs and the dev look take the same code path. Changed here, and nothing else: the output root
# (eval_x3), the GPUs and their locks, the gate it asks, the names in the look's log lines (cand=X3 or cand=U, caller tools/x3/score_x3.sh;
# a look of either candidate counts as THE look), and one more set, new_v9_ext7, which is reported and is no bar. It never reads a score.
#   sets      the candidate on every own set (MSV-ID, MSV-new ext5 + ext6, proxy, M1), then the judge; after that the held-out items of the
#             seven new datasets for the candidate and once for X2 (a failure there is logged and stops nothing). Needs the pins of stage score.
#   dryrun    the two dry runs of the pinned package X3_PACKAGE_DIR or U_PACKAGE_DIR (vLLM 0.32.0, utilization 0.92 and 0.90)
#   decide    the gate's prelook; the ONE dev look, only if the gate authorized it for this candidate; the gate's final
#   GPUS="0" DEADLINE=<ISO time> nohup setsid bash tools/x3/score_x3.sh <mode> --cand X3|U \
#       > /home/prachh/work/mmbu/logs/score_x3_<mode>_<cand>.outer.log 2>&1 < /dev/null &
# GPUS (required): from 0 1 2 7; never 3-6 (the user's server). One GPU is used at a time, only with all its locks held for the whole
# block and empty (< 1,000 MiB, no process) on 3 checks a minute apart: GPU 0 eval_moe/locks/gpu0.lock; GPUs 1, 2, 7
# scratch/larger_models/locks/gpu<N>.lock; and the GPU's lock in larger_models, eval_v96, eval_v95 and eval_moe where that file exists.
# DEADLINE (required): when the GPUs must be free again; every GPU process is ended 2 minutes before it. No block starts with
# less than MIN_LEFT seconds left (900), the look not with less than DEV_MIN_LEFT (14400).
# Restartable: complete predictions, judged pairs and dry runs are reused, partial ones moved aside. A look that started and
# did not end is never repeated: the job stops and asks. One instance at a time, for both candidates (logs/score_x3.lock).
# Logs: logs/score_x3_<mode>_<cand>.log. Nobody reads logs/eval_dev_<run>* or logs/dev_scores/<run>* before the gate's final record.
set -uo pipefail
umask 077
X3_SELF=$(readlink -f "${BASH_SOURCE[0]}")
X3_REPO=$(dirname "$(dirname "$(dirname "$X3_SELF")")")
X3_W=/home/prachh/work/mmbu
X3_JOB=$X3_W/scratch/coordinator/jobs/score_moe.sh
X3_JOB_SHA=ec9c237e4e6028494fb5b1414d98fbad771335acf6e6bc10ef4bbf05ea6830ac
X3_ROOT=$X3_W/eval_x3
X3_PINS=$X3_REPO/tools/x3/PINS.txt
EXT7=new_v9_ext7

x3_die() { echo "score_x3.sh: REFUSED: $*"; [ -z "${CL:-}" ] || log "REFUSED: $*"; exit 2; }
x3_pin() { sed -n "s/^$1=//p" "$X3_PINS" 2>/dev/null | head -1; }
x3_rewrite() {   # function count old new: the function again, with `old` replaced; `old` must occur exactly count times
  local body rest n
  body=$(declare -f "$1") || return 1
  rest=${body//"$3"/}; n=$(( (${#body} - ${#rest}) / ${#3} ))
  [ "$n" = "$2" ] || { echo "score_x3.sh: $1 holds '$3' $n times, not $2"; return 1; }
  eval "${body//"$3"/$4}"
}

x3_load() {   # mode: the pinned job's functions, with the places of $X3_CAND
  [ "$(sha256sum "$X3_JOB" 2>/dev/null | cut -d' ' -f1)" = "$X3_JOB_SHA" ] || x3_die "$X3_JOB is not the job that scored X and X2"
  unset RES_PID_FILE MOE_LOCK POLL NOT_BEFORE
  SCORE_MOE_TEST=1 source "$X3_JOB" "$1"
  unset SCORE_MOE_TEST
  MOE=$X3_ROOT; JD=$MOE/judge; GD=$MOE/gate
  CL=$L/score_x3_$1_$X3_CAND.log
  NOREAD="do not read logs/eval_dev_<run>* or logs/dev_scores/<run>*: only the gate reads them, in its final phase"
  x3_rewrite predict 1 '/home/prachh/work/mmbu/eval_moe)' "$X3_ROOT)" \
    && x3_rewrite look_lines 1 'tools/moe/score_moe.sh' 'tools/x3/score_x3.sh' && x3_rewrite look_lines 1 ' cand=X ' ' cand=' \
    && x3_rewrite dev_line 1 'tools/moe/score_moe.sh' 'tools/x3/score_x3.sh' \
    && x3_rewrite dev_look 1 '$GD/X/prelook.json' "\$GD/$X3_CAND/prelook.json" && x3_rewrite dev_look 2 'cand=X run=' "cand=$X3_CAND run=" \
    && x3_rewrite dev_look 6 '"X: ' "\"$X3_CAND: " && x3_rewrite dev_look 6 'ABORT: X: ' "ABORT: $X3_CAND: " \
    && x3_rewrite set_files 1 'new_v9_ext5 | new_v9_ext6 | unseen_v92)' "new_v9_ext5 | new_v9_ext6 | unseen_v92 | $EXT7)" \
    || x3_die "the pinned job's functions are not as expected"

  gate() { ( cd "$X3_REPO" && env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TMPDIR=/home/prachh/work/tmp \
               uv run --project "$REPO" --no-sync python "$X3_REPO/tools/x3/x3_gate.py" --cand "$X3_CAND" "$@" ); }
  self_pinned() { [ "$(sha "$X3_SELF")" = "$(x3_pin SCORE_JOB_SHA256)" ]; }
  wait_pins() {   # no waiting: the pins of this stage hold now, or nothing runs
    local s=score; [ "$MODE" = sets ] || s=decide
    self_pinned || x3_die "this file is not the pinned job (SCORE_JOB_SHA256)"
    gate check-pins --for $s >> "$CL" 2>&1 || x3_die "the gate's check-pins failed for $s (see $CL)"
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
  X3_FDS=()
  x3_lock() {   # GPU: every lock of it, without waiting; 1 = nothing held
    local g=$1 fd f own
    own=$X3_W/scratch/larger_models/locks/gpu$g.lock; [ "$g" != 0 ] || own=$X3_W/eval_moe/locks/gpu0.lock
    X3_FDS=()
    exec {fd}>>"$own" || return 1
    X3_FDS+=("$fd"); flock -n "$fd" || { gpu_release; return 1; }
    for f in "$X3_W"/{eval_v96,eval_v95,eval_moe,scratch/larger_models}/locks/gpu"$g".lock; do
      { [ -e "$f" ] && [ "$f" != "$own" ]; } || continue
      exec {fd}<"$f" || { gpu_release; return 1; }
      X3_FDS+=("$fd"); flock -n "$fd" || { gpu_release; return 1; }
    done
  }
  gpu_release() {
    local fd
    for fd in "${X3_FDS[@]}"; do flock -u "$fd"; exec {fd}>&-; done
    X3_FDS=(); GPU=""
  }
  gpu_acquire() {   # label [need]: GPU = the first of GPUS that is locked, empty and has need seconds left; waits; 1 = no time left
    local lab=$1 need=${2:-$MIN_LEFT} g last=0
    while [ "$(left_of any)" -ge "$need" ]; do
      for g in $GPUS; do
        x3_lock "$g" || continue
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

x3_candidate() {   # the candidate's run name, as the gate recorded it when it opened the scoring
  local run; run=$(jq -r '.run.run // empty' "$GD/$X3_CAND/scoring.json" 2>/dev/null)
  [[ "$run" =~ ^[a-z0-9_]+$ ]] && echo "$run"
}
x3_sets() {
  local run ref
  wait_pins
  gate begin >> "$CL" 2>&1 || x3_die "the gate did not open the scoring (see $CL)"
  run=$(x3_candidate) || x3_die "no run name in $GD/$X3_CAND/scoring.json"
  predict_sets "$run" "$C/$run/export" "$MOE_GPU_MEM" $ALL_SETS || { log "stopped: predictions incomplete (start again to resume)"; exit 1; }
  judge "x3_$run" "$run" || { log "stopped: judge incomplete (start again to resume)"; exit 1; }
  log "the sets of the bars are complete"
  ref=$(x3_pin X2_RUN)                                     # reported only
  { predict_sets "$run" "$C/$run/export" "$MOE_GPU_MEM" "$EXT7" && predict_sets "$ref" "$C/$ref/export" "$MOE_GPU_MEM" "$EXT7" \
      && judge "ext7_$run" "$run" "$ref"; } || log "note: $EXT7 is incomplete (reported only; start again to complete it)"
  log "end"
}
x3_status() { jq -r '.status // "unreadable"' "$GD/$X3_CAND/$1.json" 2>/dev/null || echo none; }
x3_decide() {
  local rc
  wait_pins
  if [ ! -e "$GD/$X3_CAND/prelook.json" ]; then
    gate decide --phase prelook >> "$CL" 2>&1; rc=$?
    case $rc in 0|10) ;; *) log "ABORT: prelook exit $rc (refused or failed): stop and ask"; exit 1 ;; esac
  fi
  if [ "$(x3_status prelook)" = LOOK_AUTHORIZED ] && [ ! -e "$GD/$X3_CAND/final.json" ]; then
    # verify refuses any trace of a dev access, so it runs only before the look; a look that has begun is judged by dev_look
    if ! past "$(jq -r .plan.k4_latest "$GD/$X3_CAND/prelook.json")" && [ -z "$(look_lines)" ]; then
      gate verify >> "$CL" 2>&1 || { log "ABORT: the authorization does not stand: stop and ask"; exit 1; }
    fi
    dev_look || exit 1
    gate decide --phase final >> "$CL" 2>&1; rc=$?
    case $rc in 0|10) ;; *) log "ABORT: final exit $rc (refused or failed): stop and ask ($NOREAD)"; exit 1 ;; esac
  fi
  rc=$(x3_status final); [ "$rc" != none ] || rc=$(x3_status prelook)
  log "$X3_CAND DECIDED: $rc"; log "end"
}

x3_main() {
  local why
  case "${1:-} ${2:-} ${3:-} ${4:-}" in
    "sets --cand X3 "|"sets --cand U "|"dryrun --cand X3 "|"dryrun --cand U "|"decide --cand X3 "|"decide --cand U ") ;;
    *) echo "usage: GPUS=.. DEADLINE=.. score_x3.sh sets|dryrun|decide --cand X3|U"; return 2 ;;
  esac
  X3_CAND=$3
  GPUS=${GPUS:-}; DEADLINE=${DEADLINE:-}
  [ -n "${GPUS// /}" ] && [ -n "$DEADLINE" ] || { echo "score_x3.sh: GPUS and DEADLINE are required"; return 2; }
  x3_load "$1"
  gpus_ok || { echo "score_x3.sh: GPUS '$GPUS' must name only GPUs 0, 1, 2, 7"; return 2; }
  why=$(deadlines_ok); [ -z "$why" ] || { echo "score_x3.sh: $why"; return 2; }
  deadlines_ok > /dev/null                         # sets DL0 in this shell
  mkdir -p "$JD" "$GD"
  exec 9>"$L/score_x3.lock"
  flock -n 9 || { echo "score_x3.sh: another instance holds $L/score_x3.lock"; return 1; }
  log "start $1 of $X3_CAND (GPUs $GPUS, deadline $DEADLINE, pid $$, sha256 $(sha "$X3_SELF"))"
  case $1 in
    sets) x3_sets ;;
    dryrun) mode_dryrun XP "$(x3_pin "${X3_CAND}_PACKAGE_DIR")" ;;
    decide) x3_decide ;;
  esac
}
[ "${SCORE_X3_TEST:-0}" = 1 ] || { x3_main "$@"; exit $?; }
