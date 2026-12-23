#!/bin/bash
# X3's chain (docs/overhaul_addendum_x3_2026-12-23.md): X2 with K experts per token, trained once more on v9.6a -> five snapshots of the second
# half -> their average, without the start model -> verification. From train/chain_x2.sh. Started by the COORDINATOR only.
#   chain_x3.sh prepare <chain dir> <commit>   archive the code, link the environments, copy the power scripts, write the pins (CPU, a minute)
#   chain_x3.sh check   <chain dir>            every check that needs no GPU, the settings, GO and the disk margin
#   chain_x3.sh start   <chain dir>            launch, detached; needs GO; waits for N2's end, the locks and empty GPUs until the latest start
#   chain_x3.sh status  <chain dir>
# <chain dir>/x3.env holds the settings (train/x3.env.example with K and FORM). After prepare use <chain dir>/chain_x3.sh, never the repo's copy.
# GO, written by the coordinator after the user's yes and the commit of the addendum with its X3-RECIPE line (without it nothing starts):
#   RECIPE_COMMIT=<40 hex, on registry-v1>
#   APPROVED=<when and how the user agreed>
#   LATEST_START=<ISO time: up to Wed 23 Dec 20:00, or for the second window up to Thu 24 Dec 20:00>
# What it guarantees:
#   - The settings are the recipe's and those of the committed X3-RECIPE line, field by field; code, data and start model as pinned.
#   - It starts on free GPUs only: all locks of its GPUs and the MoE lock; if it uses one of N2's GPUs, only after N2's training; each GPU
#     empty on 3 checks a minute apart. The training inherits the locks; they are released when it has ended (export and average need no GPU).
#   - Disk: starts only if /home free - its own peak - what others will still write >= 300 GB. While training it ends the run 60 steps
#     before a save that would leave less than 300 GB, or that would delete a snapshot step's checkpoint before it is linked.
#   - The rate and the loss of every logged step are checked while it trains and again, exactly, at the end.
#   - Three attempts in all: the start, one resume by itself (crash, or 40 min without a log line), one more by hand after a reboot. After
#     STOP or the disk guard: remove the cause and FAILED, then start again; without a reboot this uses the resume "by itself".
#   - Not all steps saved by DROP_AT: dropped. No average of fewer snapshots.
#   - It deletes nothing but its own unfinished files and ends only its own processes.
# End states in <chain dir>: DONE (average verified), or FAILED with the reason; "DROPPED" in it means that the recipe drops X3.
# After FAILED in the export or the average with a repairable cause: remove FAILED and start again; the training is not repeated.
# TEST=1 in x3.env: a run named smoke_x3_* of at most 40 steps on GPU 0 alone, with its own steps, DeepSpeed file and rate curve, without GO.
set -uo pipefail
umask 077
CMD=${1:-}; S=$(readlink -f "${2:-/nonexistent}")
[ -n "$CMD" ] && [ -f "$S/x3.env" ] || { sed -n '2,8p' "$0"; exit 2; }
# shellcheck disable=SC1091
. "$S/x3.env"
TEST=${TEST:-0}; W=/home/prachh/work/mmbu; REG=/home/prachh/v/mmbu; REPO=/home/prachh/v/mmbu/.claude/worktrees/x3-chain
if [ "$TEST" = 1 ]; then W=${X3_TEST_ROOT:-$W}; REG=${X3_TEST_REG:-$REG}; else unset "${!X3_TEST_@}"; fi
C=$W/ckpt; L=$W/logs; CODE=$S/code; ST=$S/state; CL=$S/chain.log; PW=$S/power; mkdir -p "$ST"
MOE_LOCK=$W/scratch/coordinator/moe/MOE_TRAINING.lock; ADDENDUM=docs/overhaul_addendum_x3_2026-12-23.md
AVERAGE="uniform, of the five snapshots: weight 1/5 each; the start model is not in it"       # what the last part of this script does
for v in K FORM RUN START_MODEL START_VERIFY K_CHOSEN PRUNED_BASE SIBLING DATA DATA_SHA GPUS EPOCHS MAX_STEPS LR LR_SCHED LR_KWARGS WARMUP SEED DATA_SEED \
         DEEPSPEED SAVE_STEPS SNAP_STEPS CKPT_GB EXPORT_GB OWN_PEAK_GB OTHER_RESERVE_GB LATEST_START HARD_LATEST DROP_AT N2_STATE N2_RUN POWER OWN_W \
         EXPECT_EXPERTS EXPECT_TOPK EXPECT_TOTAL EXPECT_ACTIVE EXPECT_TRAINED; do
  [ -n "${!v:-}" ] || { echo "x3.env: $v is empty"; exit 2; }
done
R=$C/$RUN; NG=$(tr ',' '\n' <<< "$GPUS" | sort -u | grep -c .)
log() { echo "$(date -Is) $*" | tee -a "$CL"; }
sec() { date -d "$1" +%s 2>/dev/null; }
free_gb() { echo $(( $(df -B1 --output=avail /home | tail -1 | tr -dc 0-9) / 1000000000 )); }
used() { nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9; }
run_pids() { pgrep -f -- "--output_dir $R( |\$)"; }
avg() { ( cd "$CODE" && unset VIRTUAL_ENV && CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_HOME=/home/prachh/work/cache/huggingface TMPDIR=/home/prachh/work/tmp \
            uv run --quiet --no-sync python -m "$@" ); }
snap() { avg train.x3_avg "$1" --run "$R" --steps "$SNAP_STEPS" --world "$NG" "${@:2}"; }
settings_json() {   # the settings as the fields of the X3-RECIPE line
  printf '{"run": "%s", "start_model": "%s", "k": %s, "form": "%s", "teacher": null, "data": "%s", "data_sha256": "%s", "steps": %s, "gpus": "%s", ' \
    "$RUN" "$START_MODEL" "$K" "$FORM" "$DATA" "$DATA_SHA" "$MAX_STEPS" "$GPUS"
  printf '"learning_rate": %s, "lr_scheduler": "%s", "lr_scheduler_kwargs": %s, "warmup_ratio": %s, "seed": %s, "data_seed": %s, "save_steps": %s, "snapshots": [%s], "average": "%s"}\n' \
    "$LR" "$LR_SCHED" "$LR_KWARGS" "$WARMUP" "$SEED" "$DATA_SEED" "$SAVE_STEPS" "$SNAP_STEPS" "$AVERAGE"
}
go_of() { sed -n "s/^$1=//p" "$S/GO" 2>/dev/null | head -1; }
latest_start() { local g; g=$(go_of LATEST_START); echo "${g:-$LATEST_START}"; }
attempts() { ls "$ST"/attempt_[1-9] 2>/dev/null | wc -l; }
boot() { cat "${X3_TEST_BOOT:-/proc/sys/kernel/random/boot_id}"; }
next_kind() {   # what the next attempt would be: start, auto (the one resume by itself), hand (the one after a reboot); nothing if none is left
  local n; n=$(attempts); [ "$n" -gt 0 ] || { echo start; return; }
  if [ "$(sed -n 's/.* boot=//p' "$ST/attempt_$n")" != "$(boot)" ] && ! grep -qs "kind=hand" "$ST"/attempt_[1-9]; then echo hand
  elif ! grep -qs "kind=auto" "$ST"/attempt_[1-9]; then echo auto; fi
}
none_left() { [ "$(attempts)" -ge 3 ] && echo "DROPPED: all three attempts are used" || echo "no attempt is left: the automatic resume is used, and the one by hand needs a reboot. Without one X3 is DROPPED"; }

recipe_ok() {   # the settings are the recipe's; a test may change the run name, GPUs, lengths, steps, curve, DeepSpeed file and data
  local w strict=(--strict)
  [ "$EXPECT_TOPK/$EXPECT_EXPERTS" = "$K/$EXPECT_EXPERTS" ] || { echo "EXPECT_TOPK is not K"; return 1; }
  if [ "$TEST" = 1 ]; then
    strict=()
    [[ $RUN == smoke_x3_* ]] && [ "$MAX_STEPS" -ge 1 ] && [ "$MAX_STEPS" -le 40 ] || { echo "a test needs RUN=smoke_x3_* and MAX_STEPS 1-40"; return 1; }
    [ "$GPUS" = 0 ] || [ -n "${X3_TEST_ROOT:-}" ] || { echo "a test runs on GPU 0 alone"; return 1; }
  else
    [ "$(grep -E '^(K|FORM)=' "$K_CHOSEN" 2>/dev/null | sort | tr '\n' ' ')" = "FORM=$FORM K=$K " ] || { echo "K and FORM are not those of $K_CHOSEN"; return 1; }
    [ "$DEEPSPEED/$EPOCHS/$EXPECT_EXPERTS/$EXPECT_TOTAL/$EXPECT_ACTIVE/$EXPECT_TRAINED" = "zero3/2/72/11939550576/$(( 2879853936 + K * 125829120 ))/6129582080" ] \
      && [ "$(sec "$LATEST_START")/$(sec "$HARD_LATEST")/$(sec "$DROP_AT")" = "$(sec 2026-12-23T20:00:00+01:00)/$(sec 2026-12-24T20:00:00+01:00)/$(sec 2026-12-25T12:00:00+01:00)" ] \
      && [ "$START_VERIFY" = "${START_MODEL}_verify.json" ] && [ "$N2_STATE/$N2_RUN" = "$W/scratch/coordinator/chain_n2/state/sft_t2_9b_v96a_mlp" ] \
      || { echo "the settings are not the recipe's (DeepSpeed, counts, times, start record or N2)"; return 1; }
  fi
  w=$(avg train.x3_avg recipe --settings "$(settings_json)" "${strict[@]}" --start-verify "$START_VERIFY" 2>&1) || { echo "$w"; return 1; }
  echo "$w$([ "$TEST" = 1 ] && echo ' (TEST)')"
}
go_ok() {
  local c t w
  [ "$TEST" = 0 ] || [ -n "${X3_TEST_GO:-}" ] || { echo "TEST: no GO needed"; return 0; }
  [ -f "$S/GO" ] || { echo "no $S/GO (the user's yes and the recipe's commit come first)"; return 1; }
  c=$(go_of RECIPE_COMMIT); grep -qE '^APPROVED=.{10,}' "$S/GO" || { echo "GO has no APPROVED= line"; return 1; }
  [[ $c =~ ^[0-9a-f]{40}$ ]] && git -C "$REG" merge-base --is-ancestor "$c" registry-v1 2>/dev/null || { echo "GO: RECIPE_COMMIT is not a commit on registry-v1"; return 1; }
  t=$(git -C "$REG" show "$c:$ADDENDUM" 2>/dev/null) || { echo "no $ADDENDUM at RECIPE_COMMIT"; return 1; }
  ! grep -qE '^- \*\*Open' <<< "$t" || { echo "the addendum at RECIPE_COMMIT still says that the approval is open"; return 1; }
  w=$(avg train.x3_avg recipe --settings "$(settings_json)" --addendum - <<< "$t" 2>&1) || { echo "$w"; return 1; }
  [ "$(stat -c %Y "$S/GO")" -ge "$(git -C "$REG" show -s --format=%ct "$c")" ] || { echo "GO is older than the recipe's commit"; return 1; }
  [ -n "$(go_of LATEST_START)" ] && t=$(sec "$(latest_start)") || { echo "GO has no LATEST_START, or it is not a time"; return 1; }
  [ "$t" -le "$(sec "$HARD_LATEST")" ] || { echo "GO: LATEST_START is after $HARD_LATEST"; return 1; }
  echo "GO: recipe $c, the committed line is the settings', latest start $(latest_start)$([ "$t" -le "$(sec "$LATEST_START")" ] || echo ' (the second window)')"
}
pins_ok() {   # settings, code, start model and data as pinned
  local w
  ( cd "$S" && sha256sum --quiet -c PINS.env ) > /dev/null 2>&1 || { echo "x3.env, chain_x3.sh or a power script differs from PINS.env"; return 1; }
  ( cd "$CODE" && sha256sum --quiet -c "$S/PINS.code" ) > /dev/null 2>&1 || { echo "the code differs from PINS.code"; return 1; }
  w=$(xargs -P 8 -d '\n' -I{} bash -c 'echo "{}" | sha256sum --quiet -c - 2>&1' < "$S/PINS.files") || { echo "a pinned file differs: $(head -c 300 <<< "$w")"; return 1; }
  echo "settings, code, start model and data as pinned"
}
disk_check() {   # what this run will still write: its peak (one more old checkpoint per resume) less what it has written
  local f m own a=${1:-1}; own=$(( OWN_PEAK_GB + (a - 1) * (CKPT_GB - EXPORT_GB) ))
  [ ! -d "$R" ] || own=$(( own - $(du -s -B1000000000 "$R" 2>/dev/null | cut -f1) )); [ "$own" -ge "$CKPT_GB" ] || own=$CKPT_GB
  f=$(free_gb); m=$(( f - own - OTHER_RESERVE_GB ))
  echo "/home free $f GB - own peak $own - others' reserve $OTHER_RESERVE_GB = $m GB (floor 300)"; [ "$m" -ge 300 ]
}
locks_of() {   # GPU 0 has three; the other GPUs those that exist, and the lock of the larger models' runs
  local d; for d in eval_moe eval_v95 eval_v96; do { [ "$1" = 0 ] || [ -e "$W/$d/locks/gpu$1.lock" ]; } && echo "$W/$d/locks/gpu$1.lock"; done
  echo "$W/scratch/larger_models/locks/gpu$1.lock"
}
busy_gpu() {   # says why GPU $1 is not free; nothing if it is empty, or if only our own placeholder for lent GPUs (RES_PID_FILE) is on it
  local m r p; m=$(used "$1"); [ -n "$m" ] || { echo "GPU $1 holds ? MiB"; return; }
  [ "$m" -ge 100 ] || return
  r=$(tr -dc 0-9 < "${RES_PID_FILE:-/nonexistent}" 2>/dev/null)
  if [ -n "$r" ] && [ "$m" -lt 2048 ] && tr '\0' '\n' < "/proc/$r/cmdline" 2>/dev/null | grep -qx -- --mmbu-27b-reservation; then
    p=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | sort -u | tr '\n' ' ')
    [ "$p" = "$r " ] || echo "GPU $1 holds more than our placeholder $r: ${p:-nothing listed}"
    return
  fi
  echo "GPU $1 holds $m MiB"
}
n2_busy() {   # says why N2's training still counts as running; nothing if it has ended or this run uses none of its GPUs
  [[ ,$GPUS, =~ ,[127], ]] || return 1
  if [ ! -e "$N2_STATE/N2_TRAIN_ENDED" ] && [ ! -e "$N2_STATE/$N2_RUN.exported" ]; then echo "N2's training has not ended (no N2_TRAIN_ENDED or $N2_RUN.exported in $N2_STATE)"
  elif pgrep -f -- "--output_dir $C/$N2_RUN( |\$)" > /dev/null; then echo "processes of N2's training are alive"
  else return 1; fi
}

case $CMD in
prepare)
  [ -n "${3:-}" ] || { echo "prepare needs a commit"; exit 2; }
  [ ! -e "$CODE" ] || { echo "$CODE exists"; exit 1; }
  sha=$(git -C "$REPO" rev-parse --verify "$3^{commit}") || exit 1
  undo() { echo "$*"; chmod -R u+w "$CODE" "$PW"; rm -rf -- "$CODE" "$PW" "$S"/PINS.* "$S/CODE_COMMIT" "$S/chain_x3.sh"; exit 1; }        # prepare can be repeated
  mkdir -p "$CODE" "$PW" && git -C "$REPO" archive "$sha" | tar -x -C "$CODE" && echo "$sha" > "$S/CODE_COMMIT"
  ( cd "$CODE" && find . -type f -print0 | sort -z | xargs -0 sha256sum ) > "$S/PINS.code"
  ln -s /home/prachh/v/mmbu/envs/train/.venv "$CODE/envs/train/.venv"
  ( cd "$CODE" && unset VIRTUAL_ENV && TMPDIR=/home/prachh/work/tmp uv sync --locked --quiet ) || undo "uv sync failed"
  w=$(recipe_ok) || undo "$w"
  { ls "$START_MODEL"/*; ls "$PRUNED_BASE"/{config.json,export_base.json,model.safetensors.index.json}; echo "$DATA"; echo "$START_VERIFY"; } \
    | xargs -P 8 -d '\n' -n 1 sha256sum | sort -k2 > "$S/PINS.files"
  [ "$(grep "  $DATA\$" "$S/PINS.files" | cut -d' ' -f1)" = "$DATA_SHA" ] || undo "the data is not $DATA_SHA"
  while read -r h f; do   # the start model is what its record says
    case $f in "$START_MODEL"/*) grep -q "\"$(basename "$f")\": \"$h\"" "$START_VERIFY" || undo "$f is not the file its record names" ;; esac
  done < "$S/PINS.files"
  cp "$CODE/train/chain_x3.sh" "$S/chain_x3.sh"; cp "$CODE"/train/{x3_power.sh,x3_guard.sh} "$PW/"; chmod 0500 "$S/chain_x3.sh" "$PW"/*.sh
  ( cd "$S" && sha256sum x3.env chain_x3.sh power/x3_power.sh power/x3_guard.sh > PINS.env )
  echo "prepared: code $sha, $(wc -l < "$S/PINS.files") pinned files"; exit 0 ;;
status)
  tail -n 6 "$CL" 2>/dev/null; ls "$ST"; for f in DONE FAILED STOP; do [ -e "$S/$f" ] && echo "$f: $(cat "$S/$f")"; done
  vd=$(ls -d "$R"/v*/ 2>/dev/null | sort -V | tail -1); [ -n "$vd" ] && tail -n 1 "${vd}logging.jsonl" | cut -c1-400
  echo "snapshots: $(ls "$R/snapshots" 2>/dev/null | tr '\n' ' ')"; echo "pids: $(run_pids | tr '\n' ' ')"; tail -n 1 "$PW/x3_power.log" 2>/dev/null; disk_check; exit 0 ;;
check)
  rc=0; echo "settings: $(settings_json)"
  for f in recipe_ok pins_ok disk_check; do w=$($f) && echo "ok   $f: $w" || { echo "FAIL $f: $w"; rc=1; }; done
  w=$(go_ok) && echo "ok   $w" || echo "note not startable yet: $w"
  [ "$(date +%s)" -lt "$(sec "$(latest_start)")" ] && echo "ok   before $(latest_start)" || { echo "FAIL after $(latest_start)"; rc=1; }
  [ -e "$R" ] && [ "$(attempts)" = 0 ] && { echo "FAIL $R exists"; rc=1; }
  w=$(n2_busy) && echo "note it will wait: $w" || echo "ok   N2 does not hold the GPUs"
  for g in ${GPUS//,/ }; do echo "note GPU $g holds $(used "$g") MiB ($(b=$(busy_gpu "$g"); echo "${b:-free for us}")); locks: $(locks_of "$g" | tr '\n' ' ')"; done
  [ $rc = 0 ] && echo "check: passed" || echo "check: FAILED"; exit $rc ;;
start)
  [ "$S/chain_x3.sh" = "$(readlink -f "$0")" ] || { echo "start it as $S/chain_x3.sh"; exit 2; }
  for f in DONE FAILED STOP; do [ ! -e "$S/$f" ] || { echo "$S/$f exists: look at it, remove it to go on"; exit 1; }; done
  [ -e "$ST/trained" ] || w=$(go_ok) || { echo "$w"; exit 1; }
  if [ -n "$(run_pids)" ]; then nohup setsid "$S/chain_x3.sh" _keep "$S" 0 >> "$S/keeper.log" 2>&1 < /dev/null &
    echo "the training still runs (pids $(run_pids | tr '\n' ' ')); its snapshots are kept; start again when it has ended"; exit 1; fi
  nohup setsid "$S/chain_x3.sh" _drive "$S" > "$S/driver.out" 2>&1 < /dev/null &
  echo "started, pid $!; log $CL"; exit 0 ;;
_keep)   # links each complete snapshot save as long as the driver ($3) or the training lives
  exec 7>> "$ST/keeper.lock"; flock -n 7 || exit 0
  while [ ! -e "$ST/trained" ] && { kill -0 "${3:-0}" 2>/dev/null && [ "${3:-0}" -gt 0 ] || [ -n "$(run_pids)" ]; }; do
    w=$(snap link 2>&1); [ -z "$w" ] || [ "$w" = "${o:-}" ] || log "keeper: $w"; o=$w; sleep "${KEEP_S:-20}"
  done; exit 0 ;;
_drive) ;;
*) echo "unknown command $CMD"; exit 2 ;;
esac

# ---- the driver -------------------------------------------------------------------------------------------------------
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0   # as X's chain
export TMPDIR=/home/prachh/work/tmp HF_HOME=/home/prachh/work/cache/huggingface HF_HUB_OFFLINE=1
unset VIRTUAL_ENV TRAINABLE MODEL_TYPE TEMPLATE; export CUDA_VISIBLE_DEVICES=
exec 8>> "$ST/driver.lock"; flock -n 8 || { log "another driver runs"; exit 1; }
fail() { log "FAILED: $*"; echo "$(date -Is) $*" > "$S/FAILED"; exit 1; }
end_run() {   # ends this run's own training processes
  local p; for p in $(run_pids); do kill -TERM "$p" 2>/dev/null; kill -CONT "$p" 2>/dev/null; done       # the power control may have stopped them
  for _ in $(seq 60); do [ -z "$(run_pids)" ] && return; sleep 2; done
  for p in $(run_pids); do kill -KILL "$p" 2>/dev/null; done; sleep 5
}
trap 'log "signal: ending the training"; end_run; snap link; fail "the driver received a signal"' TERM INT
fds=()
apart() {   # log file, command...: detached, without the locks: it must not hold a GPU after the training, nor the driver lock after this driver
  ( for fd in "${fds[@]}" 8; do exec {fd}>&-; done; exec nohup setsid "${@:2}" ) >> "$1" 2>&1 < /dev/null &
}
power_on() {   # the power control ends with the ranks, so a resumed training gets a new one; power/OFF switches it off
  [ "$POWER" = 1 ] && [ ! -e "$PW/OFF" ] || return 0
  flock -n "$PW/lock" true && apart "$PW/out.log" env RUNNAME="$RUN" GPUS="$GPUS" OWN_W="$OWN_W" "$PW/x3_power.sh"
  flock -n "$PW/guard.lock" true && apart "$PW/out.log" env RUNNAME="$RUN" "$PW/x3_guard.sh"
}
log "driver $$: run $RUN, K $K ($FORM), code $(cat "$S/CODE_COMMIT"), GPUs $GPUS, start model $START_MODEL"
w=$(recipe_ok) || fail "$w"; log "$w"
w=$(pins_ok) || fail "$w"; log "$w"
T_DROP=$(sec "$DROP_AT")
judge() {   # 0 trained; 1 not finished ($w says why): the next attempt may go on; a finished run that does not count ends the chain
  w=$(snap trained --settings "$(settings_json)" --not-after "$T_DROP" 2>&1)
  case $? in 0) log "trained: $w"; touch "$ST/trained" ;; 2) return 1 ;; *) fail "the run is finished but does not count: $(tail -c 600 <<< "$w"). If nothing can repair this: DROPPED" ;; esac
}

if [ ! -e "$ST/trained" ]; then
  [ ! -e "$R" ] || [ "$(attempts)" -gt 0 ] || fail "$R exists already"
  w=$(go_ok) || fail "$w"; log "$w"
  if [ "$(attempts)" -gt 0 ]; then w=$(snap link); [ -z "$w" ] || log "$w"; judge; fi   # the driver died, not the training
fi
if [ ! -e "$ST/trained" ]; then
  [ -n "$(next_kind)" ] || fail "$(none_left)"
  deadline=$(sec "$(latest_start)"); said=0
  while :; do   # N2, locks, other MoE work, empty GPUs, disk
    [ "$(attempts)" -gt 0 ] || [ "$(date +%s)" -lt "$deadline" ] || fail "not launched by $(latest_start); last reason: ${why:-none}"
    [ "$(date +%s)" -lt "$T_DROP" ] || fail "DROPPED: not all steps by $DROP_AT"
    [ ! -e "$S/STOP" ] || fail "STOP"
    fds=(); why=$(n2_busy)
    [ -n "$why" ] || for k in "$MOE_LOCK" $(for g in ${GPUS//,/ }; do locks_of "$g"; done); do exec {fd}>>"$k"; fds+=("$fd"); flock -n "$fd" || { why="$k is held"; break; }; done
    if [ -z "$why" ]; then
      o=$(ls -d "$C"/sft_t3_*q36moe*/v*/checkpoint-* 2>/dev/null | grep -v "^$R/" | tr '\n' ' ')$(pgrep -f "output_dir $C/sft_[^ ]*q36moe" | tr '\n' ' ')
      [ -z "$o" ] || why="another MoE checkpoint or training: $o"
    fi
    [ -n "$why" ] || for k in 1 2 3; do
      for g in ${GPUS//,/ }; do m=$(busy_gpu "$g"); [ -z "$m" ] || why=$m; done
      [ -z "$why" ] || break; [ $k = 3 ] || sleep "${CONFIRM_S:-60}"
    done
    [ -n "$why" ] || w=$(disk_check $(( $(attempts) + 1 ))) || why=$w
    [ -z "$why" ] && { log "launch conditions hold: $w"; break; }
    for fd in "${fds[@]}"; do exec {fd}>&-; done; fds=()
    if [ $(( $(date +%s) - said )) -ge 1800 ]; then log "waiting: $why"; said=$(date +%s); fi
    sleep "${POLL_S:-30}"
  done
  # the wait may have been long: GO, time and settings once more
  w=$(go_ok) || fail "$w"; ( cd "$S" && sha256sum --quiet -c PINS.env ) > /dev/null 2>&1 || fail "x3.env, chain_x3.sh or a power script changed"
  [ "$(attempts)" -gt 0 ] || [ "$(date +%s)" -lt "$(sec "$(latest_start)")" ] || fail "not launched by $(latest_start)"

  STOPPED=""
  step_line() { local vd; vd=$(ls -d "$R"/v*/ 2>/dev/null | sort -V | tail -1); tail -n 1 "${vd:-/nonexistent/}logging.jsonl" 2>/dev/null | grep -oE '"global_step/max_steps": "[0-9]+/[0-9]+' | grep -oE '[0-9]+/[0-9]+$'; }
  train_once() {   # [checkpoint]
    local p rc s m next need last f="$L/sft_$RUN.log" alert=0 seen=0 old; last=$(date +%s); old=$(ls -d "$R"/v*/ 2>/dev/null | wc -l)
    [ -f "$f" ] && mv "$f" "$L/sft_$RUN.before_$(date +%m%d%H%M%S).log"
    ( exec 8>&-; cd "$CODE" && export SEED="$SEED" DATA_SEED="$DATA_SEED" TRAINABLE=moe_heal SAVE_STEPS="$SAVE_STEPS" MODEL_TYPE=qwen3_5_moe \
        && exec train/sft.sh "$START_MODEL" "$GPUS" "$DATA" "$RUN" "$EPOCHS" "$LR" "$DEEPSPEED" "$MAX_STEPS" --router_aux_loss_coef 0.001 \
          --lr_scheduler_type "$LR_SCHED" --lr_scheduler_kwargs "$LR_KWARGS" ${1:+--resume_from_checkpoint "$1"} ) > "$S/sft.outer.log" 2>&1 &
    p=$!; log "training pid $p${1:+, resumed from $1} ($f)"
    while kill -0 "$p" 2>/dev/null; do
      sleep "${WATCH_S:-15}"; flock -n "$ST/keeper.lock" true && apart "$S/keeper.log" "$S/chain_x3.sh" _keep "$S" $$
      [ -f "$f" ] && last=$(stat -c %Y "$f")
      if [ $(( $(date +%s) - last )) -ge 2400 ] && [ -n "$(run_pids)" ]; then log "no log line for 40 min: ending the training"; end_run; fi
      if [ -e "$S/STOP" ] && [ -z "$STOPPED" ]; then STOPPED="STOP at step $(step_line)"; end_run; fi
      if [ "$(date +%s)" -ge "$T_DROP" ] && [ -z "$STOPPED" ]; then STOPPED="DROPPED: not all steps by $DROP_AT (at step $(step_line))"; end_run; fi
      [ "$(ls -d "$R"/v*/ 2>/dev/null | wc -l)" -gt "$old" ] || continue       # this attempt has no log of its own yet
      s=$(step_line); m=${s#*/}; s=${s%/*}; [ -n "$s" ] || continue
      if [ "$m" != "$MAX_STEPS" ] && [ -z "$STOPPED" ]; then STOPPED="DROPPED: the trainer plans $m steps, the recipe $MAX_STEPS"; end_run; fi
      [ -z "$(run_pids)" ] || power_on
      if [ $(( $(date +%s) - seen )) -ge "${LIVE_S:-300}" ] && [ -z "$STOPPED" ]; then
        w=$(snap live --settings "$(settings_json)" 2>&1); rc=$?; seen=$(date +%s)
        if [ $rc = 1 ] && [ -n "$w" ]; then
          case $w in *Traceback*) log "ALERT: the check of the logged steps failed: $(tail -n 1 <<< "$w")" ;; *) STOPPED="DROPPED: $w"; end_run ;; esac
        fi
      fi
      next=$(( (s / SAVE_STEPS + 1) * SAVE_STEPS - s )); need=$(( s / SAVE_STEPS * SAVE_STEPS )); why=""
      [ $(( $(free_gb) - CKPT_GB )) -ge 300 ] || why="$(free_gb) GB free, the next save ($CKPT_GB GB) would leave less than 300"
      [[ ,$SNAP_STEPS, != *,$need,* ]] || [ -d "$R/snapshots/checkpoint-$need" ] || why="the snapshot of step $need is missing"     # none is due before the second half
      if [ -n "$why" ] && [ -n "$(run_pids)" ] && [ "$(( s % SAVE_STEPS ))" -ge "${GRACE_STEPS:-60}" ]; then     # right after a save, the save itself may still be on
        [ $(( $(date +%s) - alert )) -lt 600 ] || { log "ALERT: $why (next save in $next steps)"; alert=$(date +%s); }
        [ "$next" -gt "${GUARD_STEPS:-60}" ] || { STOPPED="$why, ended at step $s before the save"; end_run; }
      fi
    done
    wait "$p"; rc=$?; log "train/sft.sh exit $rc (its fp32_from_zero epilogue may fail on Qwen3.6's BF16 tensors, as in X's run; judged below)"
  }
  while [ ! -e "$ST/trained" ]; do
    a=$(( $(attempts) + 1 )); kind=$(next_kind); [ -n "$kind" ] || break
    [ "$(date +%s)" -lt "$T_DROP" ] || fail "DROPPED: not all steps by $DROP_AT"
    k=""; if [ $a -gt 1 ]; then w=$(snap link); [ -z "$w" ] || log "$w"; k=$(snap resume) || fail "DROPPED: no resume: $k"; fi
    w=$(disk_check $a) || fail "disk before attempt $a: $w"
    log "attempt $a ($kind)"; echo "$(date -Is) kind=$kind boot=$(boot)" > "$ST/attempt_$a"; train_once "$k"
    end_run; w=$(snap link 2>&1); [ -z "$w" ] || log "$w"
    judge && break
    log "attempt $a did not finish: $w"
    [ -z "$STOPPED" ] || fail "$STOPPED"
    sleep "${CONFIRM_S:-60}"
  done
  for fd in "${fds[@]}"; do exec {fd}>&-; done; fds=(); touch "$ST/gpus_free"; log "GPUs $GPUS released"
  [ -e "$ST/trained" ] || fail "$(none_left)"
fi

# ---- export, average, verify (CPU) --------------------------------------------------------------------------------------
n=$(tr ',' '\n' <<< "$SNAP_STEPS" | grep -c .)
[ $(( $(free_gb) - (n + 1) * EXPORT_GB )) -ge 300 ] || [ -e "$R/export" ] || fail "disk: $(free_gb) GB free, the exports and the average need $(( (n + 1) * EXPORT_GB )) above 300"
common=(--x "$START_MODEL" --base "$PRUNED_BASE" --experts "$EXPECT_EXPERTS" --top-k "$EXPECT_TOPK" --total "$EXPECT_TOTAL" --active "$EXPECT_ACTIVE" --trained "$EXPECT_TRAINED")
running() { local p n=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && n=$((n + 1)); done; echo $n; }
export OMP_NUM_THREADS=4; mkdir -p "$R/snapshot_exports"; parts=(); pids=(); log "exporting $n snapshots"
for s in ${SNAP_STEPS//,/ }; do
  parts+=("$R/snapshot_exports/checkpoint-$s")
  while [ "$(running)" -ge "${EXPORT_JOBS:-3}" ]; do sleep 1; done
  avg train.x3_avg export --snapshot "$R/snapshots/checkpoint-$s" --out "$R/snapshot_exports/checkpoint-$s" --sibling "$SIBLING" "${common[@]}" > "$S/export_$s.log" 2>&1 & pids+=($!)
done
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
for s in ${SNAP_STEPS//,/ }; do log "export $s: $(tail -n 1 "$S/export_$s.log" | cut -c1-300)"; done
[ $bad = 0 ] || fail "a snapshot's export or its verification failed ($S/export_*.log)"
if [ ! -e "$R/export" ]; then
  tmp=$R/export.unverified; rm -rf -- "$tmp"; log "averaging the $n snapshots (without the start model)"
  avg package.soup --out "$tmp" "${parts[@]}" > "$S/average.log" 2>&1 || fail "the average was refused or failed ($S/average.log); if the refusal is about the snapshots themselves: DROPPED"
  avg train.x3_avg verify "${common[@]}" --avg "$tmp" --final "$R/export" --x-verify "$START_VERIFY" --checkpoint "$(ls -d "$R"/v*/checkpoint-"$MAX_STEPS" | sort -V | tail -1)" \
    --steps "$SNAP_STEPS" --json "$R/export_verify.json" "${parts[@]}" > "$S/verify.log" 2>&1 || fail "DROPPED: the average did not verify ($S/verify.log, $R/export_verify.json)"
fi
log "average: $(tail -n 1 "$S/verify.log")"
( cd "$R/export" && sha256sum -- * ) > "$S/EXPORT_SHA256SUMS"
echo "$(date -Is) $RUN trained; $R/export is the verified average of $n snapshots, without the start model. To make room (coordinator): $R/v*/checkpoint-* and the *.safetensors files in $R/snapshots and $R/snapshot_exports can go; keep every other file, the gate reads them" > "$S/DONE"
log "DONE: $R/export verified"
