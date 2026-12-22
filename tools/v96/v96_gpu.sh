#!/bin/bash
# GPU locks and X's state, shared by every v9.6a script that uses a GPU (tools/v96/INTERFACES.md section 4). Copy the
# functions unchanged into the script, so that its own pin covers them. The caller sets W, X_FINAL and X_PRELOOK and
# creates $W/eval_v96/locks. Never call v96_gpus_take in $( ) or a subshell: it opens the lock descriptors in its caller.
v96_x_state() {      # PASSED | DECIDED | DUE. Reads .status only. PASSED counts only in final.json
  local st=""
  if [ -s "$X_FINAL" ]; then st=$(jq -r '.status // empty' "$X_FINAL" 2>/dev/null)
  elif [ -s "$X_PRELOOK" ]; then st=$(jq -r '.status // empty' "$X_PRELOOK" 2>/dev/null); [ "$st" = PASSED ] && st=""; fi
  case $st in PASSED) echo PASSED ;; NOT_PASSED|DROPPED|NO_MOE|ABANDONED) echo DECIDED ;; *) echo DUE ;; esac
}
v96_x_running() {    # x_after_k3.sh, or score_moe.sh candidate|dryrun|decide, is alive (argv, not a pattern)
  local p a; for p in $(pgrep -f 'x_after_k3\.sh|score_moe\.sh' 2>/dev/null); do
    a=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null) || continue
    [[ $a =~ ^([^ ]*/)?(ba)?sh\ [^\ ]*(x_after_k3\.sh|score_moe\.sh\ (candidate|dryrun|decide))\  ]] && return 0
  done; return 1
}
v96_gpu0_open() { [ "$(v96_x_state)" != DUE ] && ! v96_x_running; }
v96_gpu_empty() {    # < 1000 MiB and no compute process
  local m u; m=$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9)
  u=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader 2>/dev/null | tr -d ' ')
  [ -n "$m" ] && [ -n "$u" ] && [ "$m" -lt 1000 ] || return 1
  ! nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -qxF "$u"
}
V96_FDS=()
v96_gpus_drop() { local fd; for fd in "${V96_FDS[@]}"; do exec {fd}>&-; done; V96_FDS=(); }
v96_gpus_take() {    # g...: every lock of every GPU, then all empty 3 times a minute apart; 1 = nothing held
  local g f fd k; V96_FDS=()
  for g in "$@"; do
    case $g in 0) v96_gpu0_open || { v96_gpus_drop; return 1; } ;; 1|2|7) ;; *) v96_gpus_drop; return 1 ;; esac
    for f in "$W/eval_moe/locks/gpu$g.lock" "$W/eval_v95/locks/gpu$g.lock"; do   # opened read-only, if they exist
      [ -e "$f" ] || continue
      exec {fd}<"$f"; V96_FDS+=("$fd"); flock -n "$fd" || { v96_gpus_drop; return 1; }
    done
    exec {fd}>>"$W/eval_v96/locks/gpu$g.lock"; V96_FDS+=("$fd"); flock -n "$fd" || { v96_gpus_drop; return 1; }
  done
  for k in 1 2 3; do
    for g in "$@"; do v96_gpu_empty "$g" || { v96_gpus_drop; return 1; }; done
    if [ $k -lt 3 ]; then sleep 60; fi
  done
  return 0
}
