#!/bin/bash
# x3_power.sh: the power control of X3's training, from scratch/v96_prep/n2_start/power/n2_power2.sh (2026-12-23). Started by chain_x3.sh with the
# training (env RUNNAME, GPUS, OWN_W), or by hand:  RUNNAME=<run> GPUS=0,1,2,7 OWN_W=2600 nohup setsid <chain dir>/power/x3_power.sh > /dev/null 2>&1 &
# The server runs on three of its six power supplies. This keeps the average GPU power of the whole server under MAX_W and the hardware power brake off
# by giving this run (its own ranks only) a share of each CYC-second cycle: SIGCONT for share %, SIGSTOP for the rest. After every window of WIN s:
#   braking more than LIMIT_US, or average power over MAX_W  -> share goes down (by the excess; at least 10 points; never under MIN_SHARE)
#   average power under MAX_W - SLACK and no braking         -> share goes up by UP points (at most 100 = never stopped)
# Stops are at most CYC s long, far below every NCCL and heartbeat timeout. Files beside it: beat, pids, lock, OFF (create it to switch this off),
# x3_power.log. x3_guard.sh continues the ranks if this dies. It ends when the ranks are gone or OFF exists, and always leaves the ranks running.
# Test mode: POWER_TEST=1 with POWER_DIR (its files) and POWER_STUBS (a file that replaces pids, brake and watts); tests/test_x3_power.py.
set -u
D=$(dirname "$(readlink -f "$0")"); [ "${POWER_TEST:-}" = 1 ] && D=$POWER_DIR
LOG=$D/x3_power.log; RUNNAME=${RUNNAME:?}; GPUS=${GPUS:?}; [ ${#RUNNAME} -ge 8 ] || { echo "RUNNAME is too short to be safe"; exit 2; }
WIN=${WIN:-60}; CYC=${CYC:-20}; MAX_W=${MAX_W:-4300}; SLACK=${SLACK:-250}; LIMIT_US=${LIMIT_US:-600000}; MIN_SHARE=${MIN_SHARE:-10}; UP=${UP:-15}
OWN_W=${OWN_W:-2600}; START=${START:-100}; TICK=${TICK:-2}
pids() { nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sort -u; }
brake() { nvidia-smi -i 3 --query-gpu=clocks_event_reasons_counters.hw_power_brake_slowdown --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9; }
watts() { nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits 2>/dev/null | awk '{s += $1} END {printf "%d", s}'; }
[ "${POWER_TEST:-}" = 1 ] && . "$POWER_STUBS"                       # tests only
say() { echo "$(date -Is) $*" >> "$LOG"; }
is_mine() { tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null | grep -qE -- "--output_dir [^ ]*/$RUNNAME( |\$)"; }     # the run's own processes, by their output folder
mine() { local p; for p in $(pids); do is_mine "$p" && echo "$p"; done; }
sig() { local p; for p in $P; do is_mine "$p" && kill "-$1" "$p" 2>/dev/null; done; }
exec 9>> "$D/lock"; flock -n 9 || { echo "already running"; exit 1; }
P=$(mine | tr '\n' ' '); [ -n "$P" ] || { say "no rank of $RUNNAME found: nothing to do"; exit 0; }; touch "$D/beat"; echo "$P" > "$D/pids"
trap 'sig CONT; say "ends; the ranks run"; rm -f "$D/beat"' EXIT; trap 'exit 0' TERM INT HUP
over() { [ -e "$D/OFF" ] && { say "OFF"; return 0; }; local p; for p in $P; do kill -0 "$p" 2>/dev/null && return 1; done; say "the ranks are gone"; return 0; }
SUM=0; CNT=0
nap() { local e=$(( $(date +%s%3N) + $1 * 1000 )) l w; while :; do touch "$D/beat"; over && exit 0; w=$(watts); [ -n "$w" ] && [ "$w" -gt 0 ] && { SUM=$((SUM + w)); CNT=$((CNT + 1)); }
  l=$(( e - $(date +%s%3N) )); [ "$l" -le 0 ] && break; [ "$l" -gt $((TICK * 1000)) ] && l=$((TICK * 1000)); sleep "$((l / 1000)).$(printf %03d $((l % 1000)))"; done; }
share=$START; last=-1; k=0; say "start: $RUNNAME on GPUs $GPUS, ranks ${P}; limit $MAX_W W on average, share $share %"
while :; do
  a=$(brake); SUM=0; CNT=0; t=0
  while [ $t -lt "$WIN" ]; do
    r=$((CYC * share / 100)); [ $r -gt 0 ] && { sig CONT; nap $r; }
    [ $r -lt "$CYC" ] && { sig STOP; nap $((CYC - r)); }
    t=$((t + CYC)); done
  b=$(brake); d=$(( ${b:-0} - ${a:-0} )); avg=$(( CNT > 0 ? SUM / CNT : 0 )); old=$share
  if [ "$d" -gt "$LIMIT_US" ] || [ "$avg" -gt "$MAX_W" ]; then
    x=$(( avg > MAX_W ? (avg - MAX_W) * 100 / OWN_W : 0 )); [ $x -lt 10 ] && x=10; share=$((share - x)); [ $share -lt "$MIN_SHARE" ] && share=$MIN_SHARE
  elif [ "$avg" -lt $((MAX_W - SLACK)) ]; then share=$((share + UP)); [ $share -gt 100 ] && share=100; fi
  k=$((k + 1)); if [ $share != "$old" ] && { [ $last -lt 0 ] || [ $(( share > last ? share - last : last - share )) -ge 20 ] || [ $share = 100 ] || [ $share = "$MIN_SHARE" ]; } || [ $((k % 20)) = 0 ]; then
    say "average $avg W, braking $((d / 1000)) ms in $WIN s: share $old -> $share %"; last=$share; fi
done
