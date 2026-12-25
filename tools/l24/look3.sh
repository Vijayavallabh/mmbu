#!/bin/bash
# look3.sh: Track 2's one look at the public dev set with three runs of the new model and three of rc5, the uploaded model; the means decide
# (docs/addendum_track2_look_three_runs_2026-12-25.md; how it is read: READING in look3.py, which keeps the records and decides).
# It runs the functions of the gate's job, score_l24.sh of this checkout (unchanged, sha256 below), and so those of the pinned job that scored the earlier models
# (scratch/coordinator/jobs/score_moe.sh): for every run the same four commands in the same environment (all answers; the judge's verdicts on them; its verdicts on
# the metadata fields; the score), on the snapshot cf3445eb, with the PACKAGE folder as the model, at the memory setting 0.85, on one GPU.
# Changed here in these functions, and nothing else: every run has its own name (l24_t2_.._look3_run1 to 3, reference_t2_rc5_look3_run1 to 3); the caller in
# logs/dev_access.log is tools/l24/look3.sh, one START and one END line per run; the lock file of the look is made once, before the first run (look3.py run-start calls
# the gate for it); a GPU stays with the job between two runs; the printout of the score goes nowhere (the numbers stand in the score file only).
#   check   what is still missing for the look; writes nothing, never touches dev. No GPUS and DEADLINE needed
#   go      the gate's own prelook, if it was not asked yet; if it says LOOK_AUTHORIZED, the six runs; then the decision
#   GPUS="0 1 2" DEADLINE=<ISO time> nohup setsid bash tools/l24/look3.sh go > /home/prachh/work/mmbu/logs/look3_T2.outer.log 2>&1 < /dev/null &
# GPUS: from 0, 1, 2 and 7, with all their locks (l24_lock), each only after it was empty on 3 checks a minute apart. A pair (run k of the new model and run k of
# rc5) is made on one GPU, one run after the other, and the starts alternate between the two models. One run takes about 9 minutes: with three GPUs the six runs
# take about 20 minutes, with one GPU about an hour.
# DEADLINE: when the GPUs must be free again, not after Sun Dec 27 08:00; no run begins with less than LOOK3_RUN_LEFT seconds left (2700).
# A run that breaks off, or that hangs for 45 minutes, is put aside, recorded and made again as a whole under a new name; two in a row on one GPU stop the work there.
# What a dead engine leaves behind is ended first: only processes of ours whose output is the log of that run.
# Restartable: start the same line again. Finished runs are never made again; after the decision nothing runs. To stop it after the runs that are going: kill <pid>
# (the number is in the log's start line). A kill that also hits a run breaks it off.
# One instance (logs/score_l24_T2.lock, the lock of the gate's own job for Track 2). Log: logs/look3_T2.log; it holds no number of the look.
# Nobody reads logs/eval_dev_*_look3_* or logs/dev_scores/*_look3_* before final.json exists.
set -uo pipefail
umask 077
LOOK3_SELF=$(readlink -f "${BASH_SOURCE[0]}")
LOOK3_REPO=$(dirname "$(dirname "$(dirname "$LOOK3_SELF")")")
LOOK3_GATE_JOB=$LOOK3_REPO/tools/l24/score_l24.sh
LOOK3_GATE_JOB_SHA=6e40200f9b163a391930684670333b54ba5ac5241886a1adab07243bb39ad56d
LOOK3_RUN_LEFT=${LOOK3_RUN_LEFT:-2700}
LOOK3_RUN_MAX=${LOOK3_RUN_MAX:-2700}                        # seconds; a run that hangs is ended then
LOOK3_X="" LOOK3_RC=125 LOOK3_MAIN=$$ LOOK3_STOPPED=""

look3_die() { echo "look3.sh: REFUSED: $*"; [ -z "${CL:-}" ] || log "REFUSED: $*"; exit 2; }

look3_load() {   # the functions of the gate's job for the candidate that PINS.txt names, with the changes above
  local f
  [ "$(sha256sum "$LOOK3_GATE_JOB" 2>/dev/null | cut -d' ' -f1)" = "$LOOK3_GATE_JOB_SHA" ] || look3_die "$LOOK3_GATE_JOB is not the gate's job that this file was written for"
  SCORE_L24_TEST=1 source "$LOOK3_GATE_JOB"                 # defines functions and runs nothing
  unset SCORE_L24_TEST
  L24_T=T2 L24_REF=reference_t2_rc5 L24_EARLY=""
  f=$(l24_pin T2_CANDIDATE | sed -n 's/^[0-9a-f]\{64\}  \(\/.*\)$/\1/p')
  case $(readlink -f -- "$f") in "$(readlink -f "$L24_W/scratch/lift24")"/*) ;; *) f="" ;; esac       # as l24_main: jq reads it before the guard has seen it, only from this folder
  L24_RUN=$(jq -r '.run // empty' "$f" 2>/dev/null); L24_PKG=$(jq -r '.package.dir // empty' "$f" 2>/dev/null)
  [[ "$L24_RUN" =~ ^l24_t2_[a-z0-9_]+$ ]] && [ -n "$L24_PKG" ] || look3_die "T2_CANDIDATE in PINS.txt names no candidate file of Track 2"
  l24_load look3
  CL=$L/look3_T2.log; MODE=decide                           # wait_pins then asks the gate for the pins of a decision
  LOOK3_BOOK=$GD/$L24_RUN/look3; LOOK3_STOP=$LOOK3_BOOK/stop
  l24_rewrite dev_line 1 'tools/l24/score_l24.sh' 'tools/l24/look3.sh' && l24_rewrite look_lines 1 'tools/l24/score_l24.sh' 'tools/l24/look3.sh' \
    && l24_rewrite look_lines 1 '" cand=T2 "' '" cand=T2 run=$LOOK3_X "' \
    && l24_rewrite dev_look 1 'X=$(jq -r .X "$pre")' 'X=$LOOK3_X' \
    && l24_rewrite dev_look 2 'past "$k4"' 'false' \
    && l24_rewrite dev_look 1 'gpu_acquire "dev look X ($X)" "$DEV_MIN_LEFT"' '[ -n "$GPU" ]' \
    && l24_rewrite dev_look 1 'l24_take' 'true' \
    && l24_rewrite dev_look 3 'gpu_release' 'LOOK3_RC=${rc:-125}' \
    && l24_rewrite dev_look 1 'score --run "$X" )' 'score --run "$X" > /dev/null )' \
    && l24_rewrite dev_look 1 'the dev look did not complete (exit $rc): stop and ask' 'this run did not complete (exit $rc) and will be made again as a whole' \
    || look3_die "the functions of the gate's job are not as expected"
}

look3() {   # the records, the packages, the decision
  ( cd "$LOOK3_REPO" && env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TMPDIR=/home/prachh/work/tmp \
      uv run --project "$REPO" --no-sync python "$LOOK3_REPO/tools/l24/look3.py" "$@" )
}
look3_try() {   # it may meet the pins or the addendum in the minute in which somebody commits, so three times, half a minute apart
  local k
  for k in 1 2 3; do look3 "$@" && return 0; [ -z "$LOOK3_STOPPED" ] || return 1; [ $k = 3 ] || sleep 30; done; return 1
}
look3_gpus_ok() {   # GPUS: one or more of 0, 1, 2 and 7, each once
  local g seen=" "; [ -n "${GPUS// /}" ] || return 1
  for g in $GPUS; do case $g in 0|1|2|7) ;; *) return 1 ;; esac; [[ "$seen" != *" $g "* ]] || return 1; seen="$seen$g "; done
}
look3_left() {   # a run is neither finished nor going
  local n; n=$(ls "$LOOK3_BOOK"/{new,rc5}_run[123]{,.running}.json 2>/dev/null | wc -l); [ "$n" -lt 6 ]
}
look3_going() {   # nobody asked the job to stop, and it is still this worker's parent
  local p; read -r _ _ _ p _ < "/proc/$BASHPID/stat"
  [ -z "$LOOK3_STOPPED" ] && [ ! -e "$LOOK3_STOP" ] && [ "$p" = "$LOOK3_MAIN" ]
}
look3_take_gpu() {   # GPU: all its locks, once it is empty; 1 = nothing left to do, or no time
  local g=$1 last=0
  while look3_going && look3_left; do
    [ "$(left_of "$g")" -ge "$LOOK3_RUN_LEFT" ] || { log "GPU $g: no run begins less than ${LOOK3_RUN_LEFT}s before the deadline $DEADLINE"; return 1; }
    if l24_lock "$g"; then usable3 "$g" && { GPU=$g; log "GPU $g: locks held"; return 0; }; gpu_release; fi
    if [ $(( $(date +%s) - last )) -ge 1800 ]; then log "GPU $g: waiting until it is free"; last=$(date +%s); fi
    sleep 60
  done
  return 1
}
look3_sweep() {   # name: ends what a dead engine of this run left behind. If an engine is killed, its worker process lives on and may keep the GPU's memory. Only
                  # processes of ours whose output is this run's own log, and only after all commands of the run have ended
  local f p k s left
  f=$(readlink -f "$L/eval_dev_$1@${SNAP:0:12}.log") && [ -f "$f" ] || return 0
  for k in TERM KILL; do
    for s in {1..5}; do
      left=""
      for p in $(pgrep -U "$UID" .); do [ "$(readlink "/proc/$p/fd/1" 2>/dev/null)" != "$f" ] || left="$left $p"; done
      [ -n "$left" ] || return 0
      [ $s != 1 ] || { log "$1: ending what its dead engine left behind ($k):$left"; kill -$k $left 2>/dev/null; }
      sleep 4
    done
  done
  log "$1: still there:$left"
}
look3_one() {   # name package: one run of the look on $GPU, with its record. 0 = finished, 1 = broke off, 2 = nothing more may run
  local LOOK3_X=$1 L24_PKG=$2 LOOK3_RC=125 DL0=$DL0 end rc fd more=()
  end=$(( $(date +%s) + LOOK3_RUN_MAX + MARGIN )); [ "$DL0" -le "$end" ] || DL0=$end                    # gpu_run ends it MARGIN before DL0
  exec {fd}> "$LOOK3_BOOK/.alive_$LOOK3_X"; flock "$fd"     # every process of this run holds it: as long as one lives, the run is not closed by a later start
  dev_look || [ "$LOOK3_RC" != 0 ] || more=(--code-changed)  # all four commands ended well, but eval/ or the pinned code was not as pinned afterwards
  exec {fd}>&-
  look3_sweep "$LOOK3_X"
  look3 run-end --of "$L24_RUN" --name "$LOOK3_X" --rc "$LOOK3_RC" "${more[@]}" >> "$CL" 2>&1; rc=$?
  case $rc in 0) log "$LOOK3_X is finished"; return 0 ;; 10) log "$LOOK3_X broke off (exit $LOOK3_RC)"; return 1 ;; esac
  log "ABORT: the end of $LOOK3_X could not be recorded (see $CL): stop and ask"; return 2
}
look3_worker() {   # GPU: one run after the other, until none is left for this GPU
  local g=$1 me=$BASHPID got x p rc bad=0
  trap 'LOOK3_STOPPED=1' TERM INT
  while look3_going; do
    [ -n "$GPU" ] || look3_take_gpu "$g" || break
    [ "$(left_of "$g")" -ge "$LOOK3_RUN_LEFT" ] || { log "GPU $g: no run begins less than ${LOOK3_RUN_LEFT}s before the deadline $DEADLINE"; break; }
    got=$(look3_try run-start --gpu "$g" --gpus "$GPUS" --pid "$me" 2>> "$CL") || { log "GPU $g: ABORT: no run may begin (see $CL): stop and ask"; touch "$LOOK3_STOP"; break; }
    [ -n "$got" ] || break
    read -r x p <<< "$got"
    look3_one "$x" "$p"; rc=$?
    case $rc in 0) bad=0 ;; 1) bad=$((bad + 1)) ;; *) touch "$LOOK3_STOP"; break ;; esac
    [ $bad -lt 2 ] || { log "GPU $g: two runs in a row broke off, it makes no more"; break; }
    l24_empty "$g" || gpu_release
  done
  gpu_release
}
look3_runs() {   # every run of the look that is not finished, on all GPUs of GPUS side by side
  local k g left pids=() f
  for k in 1 2 3; do
    left=$(look3 runs --of "$L24_RUN" 2>> "$CL") || { log "ABORT: look3.py did not name the open runs (see $CL)"; return 1; }
    for f in "$LOOK3_BOOK"/broken/*.json; do [ ! -e "$f" ] || look3_sweep "$(basename "$f" .json)"; done
    [ -n "$left" ] || { log "all six runs are finished"; return 0; }
    { [ $k -lt 3 ] && [ "$(left_of any)" -ge "$LOOK3_RUN_LEFT" ]; } || break
    log "runs to make: $left; on GPUs $GPUS"
    pids=(); for g in $GPUS; do look3_worker "$g" & pids+=($!); done
    wait "${pids[@]}"
    [ ! -e "$LOOK3_STOP" ] || break
  done
  left=$(look3 runs --of "$L24_RUN" 2>> "$CL"); [ -z "$left" ] || log "not finished: $left"
}
look3_go() {
  local rc late=""
  wait_pins
  look3 check >> "$CL" 2>&1; rc=$?
  case $rc in
    0) ;;
    4) late=1; log "the time of the look is over: no run begins, only the end is recorded" ;;
    *) look3_die "look3.py check says that something is missing (see $CL, or: bash $LOOK3_SELF check)" ;;
  esac
  if [ ! -e "$GD/$L24_RUN/prelook.json" ]; then
    gate decide --phase prelook >> "$CL" 2>&1; rc=$?
    case $rc in 0|10) ;; *) log "ABORT: prelook exit $rc (refused or failed): stop and ask"; return 1 ;; esac
  fi
  if [ "$(l24_status prelook)" != LOOK_AUTHORIZED ]; then log "Track 2 DECIDED for $L24_RUN: $(l24_status prelook)"; log "end"; return 0; fi
  rm -f "$LOOK3_STOP"                                       # of an earlier start
  [ -n "$late" ] || look3_runs
  look3 decide >> "$CL" 2>&1; rc=$?
  case $rc in
    0|10) log "Track 2 DECIDED for $L24_RUN: $(l24_status final)"; log "end"; return 0 ;;
    3) log "stopped: runs are missing, nothing is decided (start again to go on)"; return 1 ;;
    *) log "ABORT: decide exit $rc (refused or failed): stop and ask ($NOREAD)"; return 1 ;;
  esac
}
look3_main() {
  local why
  case "$*" in go|check) ;; *) echo "usage: GPUS=\"0 1 2\" DEADLINE=<ISO time> look3.sh go  or  look3.sh check"; return 2 ;; esac
  GPUS=$(echo ${GPUS:-}) DEADLINE=${DEADLINE:-}             # single spaces
  if [ "$1" = go ]; then [ -n "$DEADLINE" ] && look3_gpus_ok || { echo "look3.sh: GPUS (from 0, 1, 2 and 7, each once) and DEADLINE are required"; return 2; }; fi
  look3_load
  if [ "$1" = check ]; then look3 check; return; fi
  why=$(deadlines_ok); [ -z "$why" ] || { echo "look3.sh: $why"; return 2; }
  deadlines_ok > /dev/null                                  # sets DL0 in this shell
  mkdir -p "$GD"
  exec 9>"$L/score_l24_T2.lock"
  flock -n 9 || { echo "look3.sh: another job for Track 2 holds $L/score_l24_T2.lock"; return 1; }
  case $(l24_status final)/$(l24_status prelook) in
    none/none|none/LOOK_AUTHORIZED) ;;
    none/*) log "$L24_RUN is decided already: $(l24_status prelook), before the look. Nothing runs"; echo "look3.sh: decided already, before the look"; return 0 ;;
    *) log "$L24_RUN is decided already: $(l24_status final). Nothing runs"; echo "look3.sh: decided already"; return 0 ;;
  esac
  log "start of the look with three runs: $L24_RUN (package $L24_PKG) against rc5, GPUs $GPUS, deadline $DEADLINE, pid $$, sha256 $(sha "$LOOK3_SELF")"
  look3_go
}
[ "${LOOK3_TEST:-0}" = 1 ] || { look3_main "$@"; exit $?; }
