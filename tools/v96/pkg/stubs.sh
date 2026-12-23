#!/bin/bash
# TEST mode only (tools/v96/INTERFACES.md section 9): replaces the clock, sleep, nvidia-smi, pgrep, the trim, vLLM and the
# upload. Everything else of the chain runs as it does for real, on fake data. Switches in the TEST root: clock (seconds
# slept so far), busy (GPU numbers in use), fail/<label> (how many times that part fails), hooks/<label>.sh (run before
# that part; hooks/sleep.sh after each sleep).
[ "${V96_TEST:-0}" = 1 ] || { echo "REFUSED: stubs.sh outside TEST mode" >&2; exit 2; }
now() { echo $(($(date -d "$V96_TEST_NOW" +%s) + $(cat "$ROOT/clock" 2>/dev/null || echo 0))); }
stub_hook() { [ ! -e "$ROOT/hooks/$1.sh" ] || bash "$ROOT/hooks/$1.sh"; }
sleep() { echo $(($(cat "$ROOT/clock" 2>/dev/null || echo 0) + $1)) > "$ROOT/clock"; stub_hook sleep; }
nvidia-smi() {
  local g=""; [ "$1" != -i ] || g=$2
  case "$*" in
    *memory.used*) [[ " $(cat "$ROOT/busy" 2>/dev/null) " == *" $g "* ]] && echo 60000 || echo 0 ;;
    *compute-apps*) ;;
    *uuid*) echo "GPU-$g" ;;
  esac
}
pgrep() { return 1; }
stub_fail() {  # label: true while fail/<label> holds a positive count
  local n; stub_hook "$1"; n=$(cat "$ROOT/fail/$1" 2>/dev/null || echo 0)
  [ "$n" -gt 0 ] && echo $((n - 1)) > "$ROOT/fail/$1"
}
gpu_run() {
  local out=$1 lab; shift; lab=$(basename "$out" .log)
  echo "$lab gpu=$GPU" >> "$ROOT/gpu_runs.txt"
  stub_fail "$lab" && { echo "stub: made to fail" > "$out"; return 1; }
  cpu "$HERE/pkg/stubs.py" "$@" > "$out" 2>&1
}
trim_run() { stub_fail trim && return 1; mkdir -p "$TRIM" && cp "$ROOT"/stub_trim/* "$TRIM/"; }
stub_upload() {  # prints the real command instead of running it; then the fake head holds the package
  log "UPLOAD (TEST, printed, not run): net $((left < 7200 ? left : 7200)) $*"
  cpu "$@" --dry-run | tee -a "$LOG" >> "$W_LOG" || return 1
  stub_fail upload && return 1
  cpu "$HERE/pkg/stubs.py" land "$PKG" "$ROOT/hub/head.json"
}
