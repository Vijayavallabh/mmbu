#!/bin/bash
# x3_guard.sh: continues X3's ranks if x3_power.sh dies without doing so (its beat file older than MAX s). Ends with the ranks. Env RUNNAME.
# Test mode: POWER_TEST=1 and POWER_DIR, as x3_power.sh.
set -u; D=$(dirname "$(readlink -f "$0")"); [ "${POWER_TEST:-}" = 1 ] && D=$POWER_DIR; RUNNAME=${RUNNAME:?}; MAX=${MAX:-60}; STEP=${STEP:-15}
exec 9>> "$D/guard.lock"; flock -n 9 || exit 0
while :; do sleep "$STEP"; P=$(cat "$D/pids" 2>/dev/null); alive=0
  for p in $P; do kill -0 "$p" 2>/dev/null && alive=1; done; [ $alive = 1 ] || exit 0
  if [ ! -e "$D/beat" ] || [ $(( $(date +%s) - $(stat -c %Y "$D/beat" 2>/dev/null || echo 0) )) -gt "$MAX" ]; then
    for p in $P; do case "$(ps -o stat= -p "$p" 2>/dev/null)" in T*) tr '\0' ' ' < "/proc/$p/cmdline" | grep -qE -- "--output_dir [^ ]*/$RUNNAME( |\$)" && kill -CONT "$p" && echo "$(date -Is) guard: continued $p" >> "$D/x3_power.log";; esac; done
  fi; done
