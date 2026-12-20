#!/bin/bash
# tools/moe/gpus36.sh: take GPUs 3-6 for the Track-3 MoE route and give them back to the user (E7 with U3,
# docs/overhaul_addendum_bases_2026-12-20.md section 5, approved by the user on 2026-12-20 09:35 CET; the user's words
# when lending them the first time, 00:30: "yes, stop the vLLM server on GPUs 3-6 and restart it once our job finished").
# RUN BY THE COORDINATOR ONLY, never by an agent. Procedure, timing rules and the manual fallbacks: tools/moe/README.md.
#   take [why]  Stop the user's qwen3-235b vLLM server with the user's own tool (cd /home/prachh/chipwork &&
#               tools/gpu_model.sh stop), wait until GPUs 3-6 are empty, then start our reservation
#               (tools/moe/gpu_reserve.py: 1 GiB + the CUDA context, about 1.55 GB, on each of GPUs 3-6), so the user's
#               harvest loop (chipwork tools/harvest.sh, which restarts the server through gpu_model.sh start when >= 4
#               of GPUs 3-7 have < 1024 MiB used) sees them busy. Refuses if GPUs 3-6 hold any process that is neither
#               the user's gpu_model.sh server nor ours (it stops nothing else), and after Wed 2026-12-23 18:00 CET
#               (U3's latest release). If the harvest loop restarted the server in the moment between the stop and our
#               reservation, it stops it once more. Records the server spec, the stop and the reservation pid, and what
#               it stopped (taken.env: whether a server ran and its model, so release restarts only that). Starts the
#               release-at watcher for U3's latest release (detached, from a private copy user_vllm/release_at_gpus36.sh;
#               release_at.pid), unless one is running.
#               E7: take them about 3 h before the first MoE GPU job.
#   release     Stop our reservation, only when nothing else is on GPUs 3-6 and no MoE training stage holds the MoE
#               lock; stop the release-at watcher (a manual release supersedes it); then, only if take stopped the
#               user's server, wait for the harvest loop to restart it (it retries every 30 min) and poll
#               tools/gpu_model.sh status until "ready"; if it still says "stopped" after RELEASE_WAIT_MIN (40) minutes,
#               run tools/gpu_model.sh start <the model take stopped> and wait START_WAIT_MIN (30) more minutes for
#               "ready". If take found no server running, none is started. A take-time API process still alive (it
#               keeps port 8011) is reported, never killed. Takes up to about 70 min: run it detached (README). E7:
#               release whenever no MoE GPU job is due within 3 hours; at the latest Wed 2026-12-23 18:00 CET.
#   release-at <ISO time>   The watcher (take starts it for Wed 2026-12-23 18:00 CET): sleeps until the time, then runs
#               release every RETRY_MIN (5) minutes until it succeeds (exit 0, or 6: released but the server needs a
#               look); release's refusals (an MoE stage holds the lock, another process on GPUs 3-6) still apply, and
#               it ends without doing anything when no reservation of ours is running then. So GPUs 3-6 go back at
#               U3's latest even if no agent is there (agent outages of 20-56 h are on record).
#   status      Read-only: the reservation, the compute processes and memory on GPUs 3-6, the MoE lock, the user's
#               server status, the last records.
# State and records (the directory of the first lending, whose README.txt describes it):
#   /home/prachh/work/mmbu/scratch/coordinator/moe/user_vllm/{reservation.pid, reservation.log, gpus36.log,
#   server_spec_<time>.txt}. reservation.pid holds the pid nvidia-smi lists (written by gpu_reserve.py itself); the MoE
#   chains (tools/moe/make_chain_moe.sh) require that pid on each of GPUs 3-6 and nothing else there.
# Exit codes: 0 done; 2 refused (nothing changed); 3 GPUs 3-6 did not empty (nothing of ours is left running); 4 the
# reservation failed; 6 the user's server did not come back (it needs a look).
# GPUS36_TEST=1 with GPUS36_X_* overrides: tests/test_moe_tools.py only (stub nvidia-smi, gpu_model.sh, reservation).
set -uo pipefail
umask 002
TEST=${GPUS36_TEST:-0}
if [ "$TEST" = 1 ]; then
  for v in GPUS36_X_STATE GPUS36_X_CHIPWORK GPUS36_X_GM_RUN GPUS36_X_MOE_LOCK GPUS36_X_RESERVE; do
    [ -n "${!v:-}" ] || { echo "refused: test mode needs $v"; exit 2; }
  done
elif env | grep -q '^GPUS36_X_'; then
  echo "refused: GPUS36_X_* overrides are for tests/test_moe_tools.py only (GPUS36_TEST=1)"; exit 2
fi
U=${GPUS36_X_STATE:-/home/prachh/work/mmbu/scratch/coordinator/moe/user_vllm}
CHIP=${GPUS36_X_CHIPWORK:-/home/prachh/chipwork}
GM_RUN=${GPUS36_X_GM_RUN:-/home/prachh/work/tmp/gpu_model}      # gpu_model.sh's RUN directory (pid, model, server.log)
MOE_LOCK=${GPUS36_X_MOE_LOCK:-/home/prachh/work/mmbu/scratch/coordinator/moe/MOE_TRAINING.lock}
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
RES_PID=$U/reservation.pid
RES_LOG=$U/reservation.log
HIST=$U/gpus36.log
TAKEN=$U/taken.env                                               # what take stopped (release restarts only that)
WATCH_PID=$U/release_at.pid
WATCH_LOG=$U/release_at.log
LATEST_RELEASE_ISO=2026-12-23T18:00:00+01:00
LATEST_RELEASE=$(date -d "$LATEST_RELEASE_ISO" +%s)              # U3: GPUs 3-6 back by Wed Dec 23 18:00 CET
TAKE_WAIT_S=${GPUS36_X_TAKE_WAIT_S:-$(( ${TAKE_WAIT_MIN:-10} * 60 ))}
RES_WAIT_S=${GPUS36_X_RES_WAIT_S:-180}
RELEASE_WAIT_S=${GPUS36_X_RELEASE_WAIT_S:-$(( ${RELEASE_WAIT_MIN:-40} * 60 ))}
START_WAIT_S=${GPUS36_X_START_WAIT_S:-$(( ${START_WAIT_MIN:-30} * 60 ))}
POLL_S=${GPUS36_X_POLL_S:-60}
RETRY_S=${GPUS36_X_RETRY_S:-$(( ${RETRY_MIN:-5} * 60 ))}
now() { if [ "$TEST" = 1 ] && [ -n "${GPUS36_X_NOW:-}" ]; then echo "$GPUS36_X_NOW"; else date +%s; fi; }

say() { echo "$(date -Is) $*" | tee -a "$HIST"; }
# the user's own tool; fd 8 (our gpus36.lock) is closed so a server it starts cannot hold the lock
gm() { ( cd "$CHIP" && tools/gpu_model.sh "$@" ) 2>&1 8>&-; }
gm_status() { gm status | sed -n 1p; }
cmd_of() { tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null | cut -c1-200; }
ppid_of() { ps -o ppid= -p "$1" 2>/dev/null | tr -dc 0-9; }
descends() {   # pid ancestor: the pid is the ancestor or one of its descendants
  local p=$1 n=0
  while [ -n "$p" ] && [ "$p" -gt 1 ] && [ "$n" -lt 64 ]; do
    [ "$p" = "$2" ] && return 0
    p=$(ppid_of "$p"); n=$((n + 1))
  done
  return 1
}
gpu_map() { nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null | awk -F', ' '$1>=3 && $1<=6 {print $1" "$2}'; }
apps36() {   # "gpu pid" for each compute process on GPUs 3-6; fails when nvidia-smi does not list GPUs 3-6
  local map apps u p g
  map=$(gpu_map)
  [ "$(printf '%s\n' "$map" | grep -c .)" = 4 ] || return 1
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null) || return 1
  while IFS=', ' read -r u p; do
    [ -n "$u" ] && [ -n "$p" ] || continue
    g=$(printf '%s\n' "$map" | awk -v u="$u" '$2==u {print $1}')
    [ -n "$g" ] && echo "$g $p"
  done <<< "$apps"
  return 0
}
mem_lines() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null | awk -F', ' '$1>=3 && $1<=6'; }
mem36() { mem_lines | awk -F', ' '{printf "%s:%sMiB ", $1, $2}'; }
empty36() {   # no compute process on GPUs 3-6 and < 1024 MiB used on each
  local a
  a=$(apps36) || return 1
  [ -z "$a" ] && [ "$(mem_lines | awk -F', ' '$2<1024' | grep -c .)" = 4 ]
}
others36() {   # compute processes on GPUs 3-6 other than pid $1, as "gpu:pid(cmdline)"
  local a g p
  a=$(apps36) || { echo "(nvidia-smi did not list GPUs 3-6)"; return 0; }
  while read -r g p; do
    [ -n "$p" ] && [ "$p" != "$1" ] && printf '%s:%s(%s) ' "$g" "$p" "$(cmd_of "$p" | cut -c1-80)"
  done <<< "$a"
}
res_pid() { [ -f "$RES_PID" ] && tr -dc 0-9 < "$RES_PID"; }
# the full command line (cmd_of truncates for display): the marker comes after two long paths
is_res() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null && tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null | grep -q -- '--mmbu-moe-reservation'; }
res_on_all4() {   # pid $1 is listed on each of GPUs 3-6, and each of them has >= 1024 MiB used
  local a
  a=$(apps36) || return 1
  [ "$(awk -v p="$1" '$2==p {print $1}' <<< "$a" | sort -u | grep -c .)" = 4 ] \
    && [ "$(mem_lines | awk -F', ' '$2>=1024' | grep -c .)" = 4 ]
}
server_pid() { [ -f "$GM_RUN/pid" ] && tr -dc 0-9 < "$GM_RUN/pid"; }
moe_lock_held() {   # an MoE training chain holds (or inherited) the MoE lock
  [ -e "$MOE_LOCK" ] || return 1
  ( exec 7>>"$MOE_LOCK"; flock -n 7 ) && return 1
  return 0
}
watcher_pid() { [ -f "$WATCH_PID" ] && tr -dc 0-9 < "$WATCH_PID"; }
is_watcher() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null && tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null | grep -q 'gpus36.sh release-at'; }
start_watcher() {   # the release-at watcher for U3's latest release, detached (it outlives this script and agents)
  local wp
  wp=$(watcher_pid)
  if is_watcher "$wp"; then say "TAKE: the release-at watcher pid $wp is running ($LATEST_RELEASE_ISO)"; return 0; fi
  rm -f "$WATCH_PID"
  # the watcher runs a private copy (bash reads a script as it runs: an edit or merge of the worktree during its days of
  # waiting must not change what it executes); the copy's release needs nothing of the repository
  cp -f "$(readlink -f "$0")" "$U/release_at_gpus36.sh" && chmod 0500 "$U/release_at_gpus36.sh"
  nohup setsid bash "$U/release_at_gpus36.sh" release-at "$LATEST_RELEASE_ISO" >> "$WATCH_LOG" 2>&1 < /dev/null 8>&- &
  for _ in $(seq 1 50); do wp=$(watcher_pid); is_watcher "$wp" && break; sleep 0.2; done   # it writes its own pid
  if is_watcher "$wp"; then
    say "TAKE: started the release-at watcher pid $wp (GPUs 3-6 are released at $LATEST_RELEASE_ISO, U3's latest, if still held then; log $WATCH_LOG)"
  else
    say "TAKE WARNING: the release-at watcher did not start (log $WATCH_LOG): start it by hand, detached: $0 release-at $LATEST_RELEASE_ISO"
  fi
}
stop_watcher() {   # a manual release supersedes the watcher (never kills the watcher that called this release)
  local wp
  [ "${GPUS36_FROM_WATCHER:-0}" = 1 ] && return 0
  wp=$(watcher_pid)
  if is_watcher "$wp"; then kill -TERM "$wp" 2>/dev/null; say "RELEASE: stopped the release-at watcher pid $wp"; fi
  rm -f "$WATCH_PID"
}
taken_get() { [ -f "$TAKEN" ] && sed -n "s/^$1=//p" "$TAKEN" | head -1; }

start_reservation() {
  local t0 rp
  rm -f "$RES_PID"
  # detached (it outlives this script); fd 8, our gpus36.lock, is not inherited
  if [ "$TEST" = 1 ]; then
    nohup setsid "$GPUS36_X_RESERVE" --pidfile "$RES_PID" --gib 1 --expect 4 --mmbu-moe-reservation \
      > "$RES_LOG" 2>&1 < /dev/null 8>&- &
  else
    ( cd "$REPO" && unset VIRTUAL_ENV && export TMPDIR=/home/prachh/work/tmp CUDA_VISIBLE_DEVICES=3,4,5,6 \
        && exec nohup setsid uv run --project "$REPO/envs/train" --no-sync python "$REPO/tools/moe/gpu_reserve.py" \
             --pidfile "$RES_PID" --gib 1 --expect 4 --mmbu-moe-reservation ) > "$RES_LOG" 2>&1 < /dev/null 8>&- &
  fi
  t0=$(date +%s)
  while :; do
    rp=$(res_pid)
    if is_res "$rp" && grep -q '^reserved 4 GPUs' "$RES_LOG" 2>/dev/null && res_on_all4 "$rp"; then
      echo "$(date -Is) reservation pid $rp: $(grep -m1 '^reserved' "$RES_LOG")" >> "$HIST"
      return 0
    fi
    if [ $(( $(date +%s) - t0 )) -ge "$RES_WAIT_S" ]; then
      say "TAKE FAILED: our reservation did not hold GPUs 3-6 within $RES_WAIT_S s (log $RES_LOG: $(tail -n 3 "$RES_LOG" 2>/dev/null | tr '\n' ' '))"
      is_res "$rp" && kill -TERM "$rp"
      return 1
    fi
    sleep 2
  done
}

take() {
  local why=${1:-} rp sp st a foreign="" g p t0 spec stopped=0 model=none
  mkdir -p "$U"
  exec 8>>"$U/gpus36.lock"
  flock -n 8 || { echo "refused: another gpus36.sh holds $U/gpus36.lock"; exit 2; }
  if [ "$(now)" -ge "$LATEST_RELEASE" ]; then
    say "TAKE REFUSED: past Wed 2026-12-23 18:00 CET, U3's latest release of GPUs 3-6"; exit 2
  fi
  rp=$(res_pid)
  if is_res "$rp"; then
    if res_on_all4 "$rp"; then
      say "TAKE: already held: our reservation pid $rp is on GPUs 3-6 ($(mem36))"; start_watcher; return 0
    fi
    say "TAKE STOPPED: our reservation pid $rp runs but is not on each of GPUs 3-6 ($(apps36 | tr '\n' ' ')); see '$0 status'"
    exit 4
  fi
  if [ -f "$RES_PID" ]; then mv -f "$RES_PID" "$RES_PID.stale.$(date +%Y%m%dT%H%M%S)"; fi
  say "TAKE requested${why:+ ($why)}; gpu_model.sh status: $(gm_status); GPUs 3-6: $(mem36)"
  sp=$(server_pid)
  a=$(apps36) || { say "TAKE REFUSED: nvidia-smi did not list GPUs 3-6"; exit 2; }
  while read -r g p; do
    [ -n "$p" ] || continue
    if [ -n "$sp" ] && descends "$p" "$sp"; then continue; fi
    foreign="$foreign $g:$p($(cmd_of "$p" | cut -c1-100))"
  done <<< "$a"
  if [ -n "$foreign" ]; then
    say "TAKE REFUSED: GPUs 3-6 hold processes that are neither the user's gpu_model.sh server (pid ${sp:-none}) nor ours:$foreign"
    exit 2
  fi
  spec=$U/server_spec_$(date +%Y%m%dT%H%M%S).txt
  { echo "recorded $(date -Is) by tools/moe/gpus36.sh take${why:+ ($why)}"
    echo "gpu_model.sh status: $(gm status | tr '\n' ' ')"
    echo "server pid file $GM_RUN/pid: ${sp:-none}; model file: $(cat "$GM_RUN/model" 2>/dev/null)"
    if [ -n "$sp" ]; then echo "server cmdline: $(cmd_of "$sp")"; fi
    echo "compute processes on GPUs 3-6 (gpu pid cmdline):"
    while read -r g p; do [ -n "$p" ] && echo "  $g $p $(cmd_of "$p")"; done <<< "$a"
    echo "memory: $(mem36)"
  } > "$spec"
  stopped=0; model=none
  if [ -n "$sp" ] && kill -0 "$sp" 2>/dev/null; then
    stopped=1; model=$(tr -dc 'a-z0-9.-' < "$GM_RUN/model" 2>/dev/null); model=${model:-qwen3-235b}
    say "TAKE: stopping the user's server with its own tool: cd $CHIP && tools/gpu_model.sh stop (pid $sp, model $model; spec $spec)"
    gm stop | tee -a "$HIST"
  fi
  t0=$(date +%s)
  until empty36; do
    if [ $(( $(date +%s) - t0 )) -ge "$TAKE_WAIT_S" ]; then
      say "TAKE FAILED: GPUs 3-6 not empty $TAKE_WAIT_S s after the stop ($(others36 none)$(mem36)); nothing of ours was started; see tools/moe/README.md"
      exit 3
    fi
    sleep 2
  done
  say "TAKE: GPUs 3-6 empty ($(mem36)); starting our reservation"
  start_reservation || exit 4
  rp=$(res_pid)
  st=$(gm_status)
  if [ "${st%%:*}" != stopped ] || [ -n "$(others36 "$rp")" ]; then
    say "TAKE: the user's server came back before our reservation held the GPUs ($st; $(others36 "$rp")); stopping it once more (our reservation now keeps the harvest loop from restarting it)"
    if [ "$stopped" = 0 ]; then
      stopped=1; model=$(tr -dc 'a-z0-9.-' < "$GM_RUN/model" 2>/dev/null); model=${model:-qwen3-235b}
    fi
    gm stop | tee -a "$HIST"
    t0=$(date +%s)
    while [ -n "$(others36 "$rp")" ]; do
      if [ $(( $(date +%s) - t0 )) -ge "$TAKE_WAIT_S" ]; then
        if is_res "$rp"; then kill -TERM "$rp"; fi
        say "TAKE FAILED: GPUs 3-6 still hold $(others36 "$rp")next to our reservation pid $rp; our reservation was stopped, nothing of ours is left running (see tools/moe/README.md)"
        exit 3
      fi
      sleep 2
    done
  fi
  { echo "TAKE_AT=$(date -Is)"; echo "STOPPED_SERVER=$stopped"; echo "SERVER_MODEL=$model"
    echo "SERVER_API_PID=${sp:-none}"; echo "SPEC=$spec"; } > "$TAKEN.tmp" && mv -f "$TAKEN.tmp" "$TAKEN"
  if [ -n "$sp" ] && kill -0 "$sp" 2>/dev/null; then
    say "TAKE WARNING: the server's API process $sp is still alive after gpu_model.sh stop ($(cmd_of "$sp" | cut -c1-120)); it holds no GPU memory but keeps port 8011 (tools/moe/README.md: the coordinator decides on the force-quit used on Dec 20)"
  fi
  say "TAKEN: our reservation pid $rp holds GPUs 3-6 ($(mem36)); gpu_model.sh status: $(gm_status); server spec $spec"
  start_watcher
}

release() {
  local rp others t0 st started=0 t1=0 el stopped model api
  mkdir -p "$U"
  exec 8>>"$U/gpus36.lock"
  flock -n 8 || { echo "refused: another gpus36.sh holds $U/gpus36.lock"; exit 2; }
  if moe_lock_held; then
    say "RELEASE REFUSED: an MoE training stage holds $MOE_LOCK (a chain is training, exporting or waiting to launch)"; exit 2
  fi
  rp=$(res_pid)
  apps36 > /dev/null || { say "RELEASE REFUSED: nvidia-smi did not list GPUs 3-6"; exit 2; }
  others=$(others36 "${rp:-none}")
  if [ -n "$others" ]; then
    say "RELEASE REFUSED: GPUs 3-6 hold processes other than our reservation: $others(an MoE GPU job still running? E7: release when no MoE GPU job is due within 3 h)"
    exit 2
  fi
  if is_res "$rp"; then
    say "RELEASE: stopping our reservation pid $rp"
    kill -TERM "$rp"
    t0=$(date +%s)
    while kill -0 "$rp" 2>/dev/null; do
      if [ $(( $(date +%s) - t0 )) -ge 60 ]; then
        if is_res "$rp"; then kill -KILL "$rp"; fi
        sleep 2; break
      fi
      sleep 1
    done
    if kill -0 "$rp" 2>/dev/null; then say "RELEASE FAILED: our reservation pid $rp did not exit"; exit 4; fi
  else
    say "RELEASE: no reservation of ours is running (pid file: ${rp:-none})"
  fi
  t0=$(date +%s)
  while [ -n "$rp" ] && apps36 | awk -v p="$rp" '$2==p {f=1} END {exit !f}'; do
    [ $(( $(date +%s) - t0 )) -ge 60 ] && break
    sleep 2
  done
  if [ "$(now)" -gt "$LATEST_RELEASE" ]; then say "RELEASE: note: later than U3's latest release (Wed 2026-12-23 18:00 CET)"; fi
  stop_watcher
  stopped=$(taken_get STOPPED_SERVER); model=$(taken_get SERVER_MODEL); api=$(taken_get SERVER_API_PID)
  if [ ! -f "$TAKEN" ]; then
    stopped=1; model=qwen3-235b        # a lending recorded before taken.env existed: the user's words of Dec 20, 00:30
  fi
  if [ "$stopped" != 1 ]; then
    say "RELEASED: GPUs 3-6 ($(mem36)); take found no server of the user's running, so none is restarted (the harvest loop, if it runs, starts one by itself)"
    return 0
  fi
  model=${model:-qwen3-235b}
  case $api in ''|none) ;; *)
    if kill -0 "$api" 2>/dev/null; then
      say "RELEASE WARNING: the user's server API process $api from before take is still alive ($(cmd_of "$api" | cut -c1-120)); it keeps port 8011, so the restart may fail; killing it is the user's call (tools/moe/README.md)"
    fi ;;
  esac
  say "RELEASED: GPUs 3-6 ($(mem36)); waiting for the user's harvest loop to restart $model (it retries every 30 min); after $((RELEASE_WAIT_S / 60)) min we start it ourselves"
  t0=$(date +%s)
  while :; do
    st=$(gm_status)
    case $st in ready*) say "SERVER READY: $st (gpu_model.sh status); GPUs 3-6: $(mem36)"; return 0 ;; esac
    el=$(( $(date +%s) - t0 ))
    if [ "$started" = 0 ] && [ "$el" -ge "$RELEASE_WAIT_S" ] && [ "${st%%:*}" = stopped ]; then
      say "RELEASE: $model not restarted within $((RELEASE_WAIT_S / 60)) min ($st); starting it: cd $CHIP && tools/gpu_model.sh start $model"
      gm start "$model" | tee -a "$HIST"
      started=1; t1=$(date +%s)
    fi
    if [ "$started" = 1 ] && [ $(( $(date +%s) - t1 )) -ge "$START_WAIT_S" ]; then
      say "RELEASE: $model not ready $((START_WAIT_S / 60)) min after our start ($st; log $GM_RUN/server.log): the user's server needs a look"
      exit 6
    fi
    if [ "$el" -ge $(( RELEASE_WAIT_S + START_WAIT_S + 1800 )) ]; then
      say "RELEASE: gave up waiting for $model ($st): the user's server needs a look"; exit 6
    fi
    sleep "$POLL_S"
  done
}

release_at() {   # ISO time: the watcher (see the header)
  local at=${1:-} at_s rp rc d
  at_s=$(date -d "$at" +%s 2>/dev/null) || { echo "usage: $0 release-at <ISO time>"; exit 2; }
  mkdir -p "$U"
  echo $$ > "$WATCH_PID"
  say "RELEASE-AT: watcher pid $$ waits until $at to release GPUs 3-6 if they are still held (U3)"
  while :; do
    d=$(( at_s - $(now) ))
    [ "$d" -le 0 ] && break
    sleep $(( d < 300 ? d : 300 ))
  done
  while :; do
    rp=$(res_pid)
    if ! is_res "$rp"; then say "RELEASE-AT: no reservation of ours is running at $at: nothing to release"; break; fi
    GPUS36_FROM_WATCHER=1 bash "$(readlink -f "$0")" release; rc=$?
    case $rc in
      0|6) say "RELEASE-AT: release done (exit $rc)"; break ;;
    esac
    say "RELEASE-AT: release exit $rc (refused or failed: see above); retrying in $((RETRY_S / 60)) min"
    sleep "$RETRY_S"
  done
  [ "$(watcher_pid)" = $$ ] && rm -f "$WATCH_PID"
  return 0
}

status() {
  local rp wp
  rp=$(res_pid); wp=$(watcher_pid)
  echo "reservation: pid ${rp:-none}, $(is_res "$rp" && echo "running: $(cmd_of "$rp" | cut -c1-120)" || echo "not running")"
  echo "our reservation on each of GPUs 3-6: $(is_res "$rp" && res_on_all4 "$rp" && echo yes || echo no)"
  echo "GPUs 3-6 memory: $(mem36)"
  echo "compute processes on GPUs 3-6 other than the reservation: $(others36 "${rp:-none}")"
  echo "MoE training lock $MOE_LOCK: $(moe_lock_held && echo held || echo free)"
  echo "release-at watcher: $(is_watcher "$wp" && echo "pid $wp running ($(tr '\0' ' ' < "/proc/$wp/cmdline" | cut -c1-120))" || echo "not running")"
  echo "taken.env: $(tr '\n' ' ' < "$TAKEN" 2>/dev/null || echo none)"
  echo "user's server (gpu_model.sh status): $(gm status | tr '\n' ' ')"
  echo "last records ($HIST):"
  tail -n 6 "$HIST" 2>/dev/null
}

case "${1:-}" in
  take) shift; take "$*" ;;
  release) release ;;
  release-at) release_at "${2:-}" ;;
  status) status ;;
  *) echo "usage: $0 take [why] | release | release-at <ISO time> | status   (coordinator only; tools/moe/README.md)"; exit 2 ;;
esac
