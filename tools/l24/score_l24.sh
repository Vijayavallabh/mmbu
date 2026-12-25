#!/bin/bash
# score_l24.sh: the scoring job of the improvement round of December 24 to 27, for both tracks (docs/overhaul_addendum_lift24_2026-12-24.md;
# bars in tools/l24/l24_gate.py). From tools/x3/score_x3.sh. It runs the functions of the pinned job that scored X, X2 and X3
# (scratch/coordinator/jobs/score_moe.sh, sha256 below), so predictions, judging, dry runs and the dev look take the same code path.
# Changed here, and nothing else: the output root (eval_l24), the GPUs and their locks, the gate it asks, the names in the look's log lines
# (cand=T3 or cand=T2, caller tools/l24/score_l24.sh), two more sets (new_v9_ext7 and covcheck_v1), the model folder of the look (the PACKAGE that
# would be uploaded, for every step), and the gate's take-look just before the look's START line: it makes the lock file that forbids a second look.
# The candidate (run name, package folder) comes from the track's candidate file that PINS.txt names. The job never reads a dev score.
#   sets      opens the scoring (the gate's begin), the candidate's predictions on all seven own sets, the judge, then the gate's report
#   dryrun    the two dry runs of the package (vLLM 0.32.0, memory setting 0.92 and 0.90)
#   prepare   sets, then dryrun
#   decide    the gate's prelook; the ONE dev look of the track, only if the gate authorized it; the gate's final
#   GPUS="0" DEADLINE=<ISO time> nohup setsid bash tools/l24/score_l24.sh <mode> --track 3|2 [--before-approval] \
#       > /home/prachh/work/mmbu/logs/score_l24_<mode>_T<track>.outer.log 2>&1 < /dev/null &
# --before-approval: sets, dryrun and prepare may run before the user approved the rules (they never touch dev). Never with decide.
# GPUS (required): from 0 to 7. One GPU is used at a time, only with all its locks held for the whole block and empty (< 1,000 MiB, no
# process) on 3 checks a minute apart. On the lent GPUs 3 to 6 our own placeholder (scratch/lift24/loan, about 1.55 GB) may stay, alone and
# with < 2,048 MiB, but only for Track 2's predictions, judge and look (memory setting 0.85). Everything at 0.92 needs a whole GPU: X3 took
# 79,995 of 81,559 MiB there, and a look that runs out of memory is lost. Locks: GPU 0 eval_moe/locks/gpu0.lock; 1, 2, 7 scratch/larger_models/locks/gpu<N>.lock;
# 3 to 6 scratch/lift24/full/locks/gpu<N>.lock; and the GPU's lock in the other lock folders where that file exists.
# DEADLINE (required): when the GPUs must be free again; every GPU process is ended 2 minutes before it. No block starts with
# less than MIN_LEFT seconds left (900), the look not with less than DEV_MIN_LEFT (14400).
# Restartable: complete predictions, judged pairs and dry runs are reused, partial ones moved aside. A look that started and did not end
# is never repeated: the job stops and asks. One instance at a time per track (logs/score_l24_T<track>.lock); the two tracks may run side by
# side on different GPUs. Logs: logs/score_l24_<mode>_T<track>.log. Nobody reads logs/eval_dev_<run>* or logs/dev_scores/<run>* before the
# gate's final record.
set -uo pipefail
umask 077
L24_SELF=$(readlink -f "${BASH_SOURCE[0]}")
L24_REPO=$(dirname "$(dirname "$(dirname "$L24_SELF")")")
L24_W=/home/prachh/work/mmbu
L24_JOB=$L24_W/scratch/coordinator/jobs/score_moe.sh
L24_JOB_SHA=ec9c237e4e6028494fb5b1414d98fbad771335acf6e6bc10ef4bbf05ea6830ac
L24_ROOT=$L24_W/eval_l24
L24_PINS=$L24_REPO/tools/l24/PINS.txt
L24_SETS="msv_id unseen_v92 covcheck_v1 new_v9_ext5 new_v9_ext6 new_v9_ext7 m1"

l24_die() { echo "score_l24.sh: REFUSED: $*"; [ -z "${CL:-}" ] || log "REFUSED: $*"; exit 2; }
l24_pin() { sed -n "s/^$1=//p" "$L24_PINS" 2>/dev/null | head -1; }
l24_rewrite() {   # function count old new: the function again, with `old` replaced; `old` must occur exactly count times
  local body rest n
  body=$(declare -f "$1") || return 1
  rest=${body//"$3"/}; n=$(( (${#body} - ${#rest}) / ${#3} ))
  [ "$n" = "$2" ] || { echo "score_l24.sh: $1 holds '$3' $n times, not $2"; return 1; }
  eval "${body//"$3"/$4}"
}

l24_load() {   # mode: the pinned job's functions, with the places of track $L24_T and of the candidate $L24_RUN in $L24_PKG
  [ "$(sha256sum "$L24_JOB" 2>/dev/null | cut -d' ' -f1)" = "$L24_JOB_SHA" ] || l24_die "$L24_JOB is not the job that scored X, X2 and X3"
  unset RES_PID_FILE MOE_LOCK POLL NOT_BEFORE
  SCORE_MOE_TEST=1 source "$L24_JOB" "$1"
  unset SCORE_MOE_TEST
  MOE=$L24_ROOT; JD=$MOE/judge/$L24_T; GD=$MOE/gate/$L24_T
  [ "$L24_T" = T3 ] || MOE_GPU_MEM=0.85                      # the 9B is scored with the harness's own setting, as rc5 was
  CL=$L/score_l24_$1_$L24_T.log
  NOREAD="do not read logs/eval_dev_<run>* or logs/dev_scores/<run>*: only the gate reads them, in its final phase"
  l24_rewrite predict 1 '/home/prachh/work/mmbu/eval_moe)' "$L24_ROOT)" \
    && l24_rewrite look_lines 1 'tools/moe/score_moe.sh' 'tools/l24/score_l24.sh' && l24_rewrite look_lines 1 ' cand=X ' " cand=$L24_T " \
    && l24_rewrite dev_line 1 'tools/moe/score_moe.sh' 'tools/l24/score_l24.sh' \
    && l24_rewrite dev_look 1 '$GD/X/prelook.json' "\$GD/$L24_RUN/prelook.json" && l24_rewrite dev_look 2 'cand=X run=' "cand=$L24_T run=" \
    && l24_rewrite dev_look 6 '"X: ' "\"$L24_T: " && l24_rewrite dev_look 6 'ABORT: X: ' "ABORT: $L24_T: " \
    && l24_rewrite dev_look 3 '$C/$X/export' '$L24_PKG' \
    && l24_rewrite dev_look 1 'dev_line "MOE-DEV-LOOK-START' 'l24_take || { gpu_release; return 1; }; dev_line "MOE-DEV-LOOK-START' \
    && l24_rewrite set_files 1 'new_v9_ext5 | new_v9_ext6 | unseen_v92)' \
         'covcheck_v1) echo "$MSV/$s/items.jsonl $MSV/$s/items_f2.jsonl - - official_$s -" ;; new_v9_ext5 | new_v9_ext6 | new_v9_ext7 | unseen_v92)' \
    || l24_die "the pinned job's functions are not as expected"

  gate() {
    local early=(); [ -z "$L24_EARLY" ] || early=("$L24_EARLY")         # empty with decide (l24_main)
    ( cd "$L24_REPO" && env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TMPDIR=/home/prachh/work/tmp \
        uv run --project "$REPO" --no-sync python "$L24_REPO/tools/l24/l24_gate.py" --track "${L24_T#T}" "${early[@]}" "$@" )
  }
  self_pinned() { [ "$(sha "$L24_SELF")" = "$(l24_pin SCORE_JOB_SHA256)" ]; }
  wait_pins() {   # no waiting: the pins of this stage hold now, or nothing runs
    local s=score; [ "$MODE" != decide ] || s=decide
    self_pinned || l24_die "this file is not the pinned job (SCORE_JOB_SHA256)"
    [ "$(sha "$PINS")" = "$(l24_pin OLD_PINS_SHA256)" ] || l24_die "$PINS is not the pin file of the earlier gates (OLD_PINS_SHA256)"
    gate check-pins --for $s >> "$CL" 2>&1 || l24_die "the gate's check-pins failed for $s (see $CL)"
    log "pins OK for $s"
  }
  l24_take() {   # the last step before the look: the gate checks once more and makes the lock file, once per track
    gate take-look --run "$L24_RUN" >> "$CL" 2>&1 && return 0
    log "ABORT: $L24_T: the gate did not give the look (see $CL and $GD/$L24_RUN/refused_*): no look was started; stop and ask"; return 1
  }
  gpus_ok() {
    local g; [ -n "${GPUS// /}" ] || return 1
    for g in $GPUS; do case $g in [0-7]) ;; *) return 1 ;; esac; done
  }
  dl_of() { echo "${DL0:-0}"; }
  l24_placeholder() {   # the process id of our placeholder on the lent GPUs, or nothing
    local r; r=$(tr -dc 0-9 < "$L24_W/scratch/lift24/loan/loan/reservation.pid" 2>/dev/null)
    [ -n "$r" ] && tr '\0' '\n' < "/proc/$r/cmdline" 2>/dev/null | grep -qx -- --mmbu-27b-reservation && echo "$r"
  }
  L24_WHOLE=""; [ "$L24_T" = T2 ] || L24_WHOLE=1             # 1 = the next GPU steps need a whole GPU
  usable3() {   # GPU $1 empty on 3 checks a minute apart; a failed query counts as not empty
    local g=$1 k u apps m on max
    for k in 1 2 3; do
      m=$(used "$g"); u=$(gpu_uuid "$g"); [ -n "$u" ] || return 1
      apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null) || return 1
      on=$(tr -d ' ' <<< "$apps" | awk -F, -v u="$u" '$1 == u {print $2}'); max=1000
      if [ -n "$on" ]; then
        case $g in [3-6]) [ -z "$L24_WHOLE" ] && [ "$on" = "$(l24_placeholder)" ] || return 1; max=2048 ;; *) return 1 ;; esac
      fi
      [ "${m:-99999}" -lt $max ] || return 1
      [ $k = 3 ] || sleep 60
    done
  }
  L24_FDS=()
  l24_lock() {   # GPU: every lock of it, without waiting; 1 = nothing held
    local g=$1 fd f own
    case $g in
      0) own=$L24_W/eval_moe/locks/gpu0.lock ;;
      1|2|7) own=$L24_W/scratch/larger_models/locks/gpu$g.lock ;;
      *) own=$L24_W/scratch/lift24/full/locks/gpu$g.lock ;;
    esac
    L24_FDS=()
    exec {fd}>>"$own" || return 1
    L24_FDS+=("$fd"); flock -n "$fd" || { gpu_release; return 1; }
    for f in "$L24_W"/{eval_v96,eval_v95,eval_moe,scratch/larger_models,scratch/lift24/full}/locks/gpu"$g".lock; do
      { [ -e "$f" ] && [ "$f" != "$own" ]; } || continue
      exec {fd}<"$f" || { gpu_release; return 1; }
      L24_FDS+=("$fd"); flock -n "$fd" || { gpu_release; return 1; }
    done
  }
  gpu_release() {
    local fd
    for fd in "${L24_FDS[@]}"; do flock -u "$fd"; exec {fd}>&-; done
    L24_FDS=(); GPU=""
  }
  gpu_acquire() {   # label [need]: GPU = the first of GPUS that is locked, empty and has need seconds left; waits; 1 = no time left
    local lab=$1 need=${2:-$MIN_LEFT} g last=0
    while [ "$(left_of any)" -ge "$need" ]; do
      for g in $GPUS; do
        l24_lock "$g" || continue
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

l24_sets() {
  wait_pins
  gate begin >> "$CL" 2>&1 || l24_die "the gate did not open the scoring (see $CL)"
  predict_sets "$L24_RUN" "$L24_PKG" "$MOE_GPU_MEM" $L24_SETS || { log "stopped: predictions incomplete (start again to resume)"; exit 1; }
  judge "$L24_RUN" "$L24_RUN" || { log "stopped: judge incomplete (start again to resume)"; exit 1; }
  gate report 2>&1 | tee -a "$CL"
  [ "${PIPESTATUS[0]}" = 0 ] || { log "stopped: the gate's report failed (see $CL)"; exit 1; }
  log "our own sets are complete; the table stands above"
}
l24_dryrun() { L24_WHOLE=1; mode_dryrun XP "$L24_PKG"; }
l24_never_whole() {   # mode: it needs a whole GPU and none of GPUS can be one, because our placeholder takes part of 3 to 6
  local g
  case $L24_T$1 in T2sets|T2decide) return 1 ;; esac
  [ -n "$(l24_placeholder)" ] || return 1
  for g in $GPUS; do case $g in [3-6]) ;; *) return 1 ;; esac; done
}
l24_status() { jq -r '.status // "unreadable"' "$GD/$L24_RUN/$1.json" 2>/dev/null || echo none; }
l24_decide() {
  local rc
  wait_pins
  if [ ! -e "$GD/$L24_RUN/prelook.json" ]; then
    gate decide --phase prelook >> "$CL" 2>&1; rc=$?
    case $rc in 0|10) ;; *) log "ABORT: prelook exit $rc (refused or failed): stop and ask"; exit 1 ;; esac
  fi
  if [ "$(l24_status prelook)" = LOOK_AUTHORIZED ] && [ ! -e "$GD/$L24_RUN/final.json" ]; then
    # verify refuses any trace of a dev access, so it runs only before the look; a look that has begun is judged by dev_look
    if ! past "$(jq -r .plan.k4_latest "$GD/$L24_RUN/prelook.json")" && [ -z "$(look_lines)" ]; then
      gate verify >> "$CL" 2>&1 || { log "ABORT: the authorization does not stand: stop and ask"; exit 1; }
    fi
    dev_look || exit 1
    gate decide --phase final >> "$CL" 2>&1; rc=$?
    case $rc in 0|10) ;; *) log "ABORT: final exit $rc (refused or failed): stop and ask ($NOREAD)"; exit 1 ;; esac
  fi
  rc=$(l24_status final); [ "$rc" != none ] || rc=$(l24_status prelook)
  log "Track ${L24_T#T} DECIDED for $L24_RUN: $rc"; log "end"
}

l24_main() {
  local mode=${1:-} f why
  case "$*" in
    "sets --track "[32]|"dryrun --track "[32]|"prepare --track "[32]|"decide --track "[32]) L24_EARLY="" ;;
    "sets --track "[32]" --before-approval"|"dryrun --track "[32]" --before-approval"|"prepare --track "[32]" --before-approval") L24_EARLY=--before-approval ;;
    *) echo "usage: GPUS=.. DEADLINE=.. score_l24.sh sets|dryrun|prepare --track 3|2 [--before-approval]  or  decide --track 3|2"; return 2 ;;
  esac
  L24_T=T$3
  GPUS=${GPUS:-}; DEADLINE=${DEADLINE:-}
  [ -n "${GPUS// /}" ] && [ -n "$DEADLINE" ] || { echo "score_l24.sh: GPUS and DEADLINE are required"; return 2; }
  f=$(l24_pin "${L24_T}_CANDIDATE" | sed -n 's/^[0-9a-f]\{64\}  \(\/.*\)$/\1/p')
  case $(readlink -f -- "$f") in "$(readlink -f "$L24_W/scratch/lift24")"/*) ;; *) f="" ;; esac       # jq reads it before the gate's guard has seen it: only from this folder
  L24_RUN=$(jq -r '.run // empty' "$f" 2>/dev/null); L24_PKG=$(jq -r '.package.dir // empty' "$f" 2>/dev/null)     # check-pins checks the file's sha256
  [[ "$L24_RUN" =~ ^l24_t$3_[a-z0-9_]+$ ]] && [ -n "$L24_PKG" ] || { echo "score_l24.sh: REFUSED: ${L24_T}_CANDIDATE in PINS.txt names no candidate file of Track $3"; return 2; }
  l24_load "$mode"
  gpus_ok || { echo "score_l24.sh: GPUS '$GPUS' must name only GPUs 0 to 7"; return 2; }
  ! l24_never_whole "$mode" || { echo "score_l24.sh: $mode needs a whole GPU and our placeholder takes part of GPUs 3 to 6: name also 0, 1, 2 or 7"; return 2; }
  why=$(deadlines_ok); [ -z "$why" ] || { echo "score_l24.sh: $why"; return 2; }
  deadlines_ok > /dev/null                         # sets DL0 in this shell
  mkdir -p "$JD" "$GD"
  exec 9>"$L/score_l24_$L24_T.lock"
  flock -n 9 || { echo "score_l24.sh: another instance holds $L/score_l24_$L24_T.lock"; return 1; }
  log "start $mode of $L24_RUN, Track $3 (package $L24_PKG, GPUs $GPUS, deadline $DEADLINE, pid $$, sha256 $(sha "$L24_SELF")) $L24_EARLY"
  case $mode in
    sets) l24_sets; log "end" ;;
    dryrun) l24_dryrun ;;
    prepare) l24_sets; l24_dryrun ;;
    decide) l24_decide ;;
  esac
}
[ "${SCORE_L24_TEST:-0}" = 1 ] || { l24_main "$@"; exit $?; }
