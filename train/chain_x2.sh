#!/bin/bash
# X2's chain (docs/overhaul_addendum_larger_2026-12-22.md section 9; recipe: option C): one more epoch from X at a constant low
# rate -> six snapshots -> their average with X -> verification. No teacher. Started by the COORDINATOR only.
#   chain_x2.sh prepare <chain dir> <commit>   archive the code, link the environments, write the pins (CPU, a minute)
#   chain_x2.sh check   <chain dir>            every check that needs no GPU, the settings and the disk margin
#   chain_x2.sh start   <chain dir>            launch, detached; needs GO; waits for the locks and empty GPUs until the latest start
#   chain_x2.sh status  <chain dir>
# <chain dir>/x2.env holds the settings (train/x2.env.example). After prepare use <chain dir>/chain_x2.sh, never the repo's copy.
# GO, written by the coordinator after the user's yes and the recipe's commit on registry-v1 (without it nothing starts):
#   RECIPE_COMMIT=<40 hex>      APPROVED=<when and how the user agreed>      LATEST_START=<ISO time, optional, at most HARD_LATEST>
# What it guarantees:
#   - The recipe's settings, code, data (sha256) and start model (the files X's own verification recorded).
#   - GPUs 1, 2 and 7 only, each empty on 3 checks a minute apart, their locks and the MoE lock held from the launch; the
#     training inherits them. The GPU locks are released when the training has ended: export and averaging need no GPU.
#   - Disk: launches only if /home free - its own peak - what other runs will still write >= 300 GB. While training it ends the
#     run 60 steps before a save that would leave less than 300 GB, or that would delete a checkpoint without its snapshot.
#   - Snapshots by hard link (train/x2_avg.py): a separate keeper process links each complete save, also if this driver dies.
#   - One second attempt by itself after a crash or 40 min without a log line, from the last complete checkpoint (from the start
#     if there is none). Not after STOP or the disk guard: remove the cause and FAILED, then start again (counts as the second).
#   - It deletes nothing but its own unfinished files and ends only its own processes.
# End states in <chain dir>: DONE (average verified), or FAILED with the reason; "DROPPED" in it means that the recipe drops X2.
# After FAILED in the export or the average with a repairable cause: remove FAILED and start again; the training is not repeated.
set -uo pipefail
umask 077
CMD=${1:-}; S=$(readlink -f "${2:-/nonexistent}")
[ -n "$CMD" ] && [ -f "$S/x2.env" ] || { sed -n '2,11p' "$0"; exit 2; }
# shellcheck disable=SC1091
. "$S/x2.env"
TEST=${TEST:-0}; W=/home/prachh/work/mmbu; REG=/home/prachh/v/mmbu; REPO=/home/prachh/v/mmbu/.claude/worktrees/x2-avg
if [ "$TEST" = 1 ]; then W=${X2_TEST_ROOT:-$W}; REG=${X2_TEST_REG:-$REG}; fi
C=$W/ckpt; L=$W/logs; CODE=$S/code; ST=$S/state; CL=$S/chain.log; mkdir -p "$ST"
MOE_LOCK=$W/scratch/coordinator/moe/MOE_TRAINING.lock
for v in RUN START_MODEL START_VERIFY PRUNED_BASE SIBLING DATA DATA_SHA GPUS EPOCHS LR SEED DATA_SEED SAVE_STEPS SNAP_STEPS MAX_STEPS TOTAL_STEPS \
         OWN_PEAK_GB CKPT_GB EXPORT_GB OTHER_RESERVE_GB LATEST_START HARD_LATEST EXPECT_TOTAL EXPECT_ACTIVE EXPECT_EXPERTS EXPECT_TOPK EXPECT_TRAINED; do
  [ -n "${!v:-}" ] || { echo "x2.env: $v is empty"; exit 2; }
done
R=$C/$RUN; NG=$(tr ',' '\n' <<< "$GPUS" | sort -u | grep -c .)
log() { echo "$(date -Is) $*" | tee -a "$CL"; }
free_gb() { echo $(( $(df -B1 --output=avail /home | tail -1 | tr -dc 0-9) / 1000000000 )); }
used() { nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9; }
run_pids() { pgrep -f -- "--output_dir $R( |\$)"; }
avg() { ( cd "$CODE" && unset VIRTUAL_ENV && CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_HOME=/home/prachh/work/cache/huggingface TMPDIR=/home/prachh/work/tmp \
            uv run --quiet --no-sync python -m "$@" ); }
snap() { avg train.x2_avg "$1" --run "$R" --steps "$SNAP_STEPS" --world "$NG" "${@:2}"; }
latest_start() { local g; g=$(sed -n 's/^LATEST_START=//p' "$S/GO" 2>/dev/null | head -1); echo "${g:-$LATEST_START}"; }

recipe_ok() {   # the settings are the recipe's; a test may only change the length, the run name and the GPUs
  local g
  for g in ${GPUS//,/ }; do case $g in 1|2|7) ;; *) echo "GPU $g is not ours"; return 1 ;; esac; done
  [ "$EPOCHS/$LR/$SEED/$DATA_SEED" = "1/4.33e-6/43/43" ] || { echo "not the recipe's epochs, rate or seeds"; return 1; }
  if [ "$TEST" = 1 ]; then
    [[ $RUN == smoke_x2avg_* ]] && [ "$MAX_STEPS" -ge 1 ] && [ "$MAX_STEPS" -le 40 ] && [ "$TOTAL_STEPS" = "$MAX_STEPS" ] || { echo "a test needs RUN=smoke_x2avg_* and MAX_STEPS 1-40"; return 1; }
  else
    [[ $RUN == sft_t3_* ]] && [ "$GPUS/$MAX_STEPS/$TOTAL_STEPS/$SAVE_STEPS/$SNAP_STEPS" = "1,2,7/-1/6750/1125/1125,2250,3375,4500,5625,6750" ] \
      && [ "$START_MODEL" = "$C/sft_t3_q36moe72_v94_heal/export" ] && [ "$DATA" = "$W/sft/v94/full.jsonl" ] || { echo "the settings are not the recipe's"; return 1; }
  fi
  echo "settings are the recipe's$([ "$TEST" = 1 ] && echo ' (TEST length)')"
}
go_ok() {
  local c t
  [ "$TEST" = 0 ] || { echo "TEST: no GO needed"; return 0; }
  [ -f "$S/GO" ] || { echo "no $S/GO (the user's yes and the recipe's commit come first)"; return 1; }
  c=$(sed -n 's/^RECIPE_COMMIT=//p' "$S/GO"); grep -qE '^APPROVED=.{10,}' "$S/GO" || { echo "GO has no APPROVED= line"; return 1; }
  [[ $c =~ ^[0-9a-f]{40}$ ]] && git -C "$REG" merge-base --is-ancestor "$c" registry-v1 2>/dev/null || { echo "GO: RECIPE_COMMIT is not a commit on registry-v1"; return 1; }
  t=$(git -C "$REG" show "$c:docs/overhaul_addendum_larger_2026-12-22.md" 2>/dev/null)
  grep -q "4.33e-6" <<< "$t" && grep -q "6,750 steps" <<< "$t" || { echo "the addendum at RECIPE_COMMIT does not state the recipe"; return 1; }
  [ "$(stat -c %Y "$S/GO")" -ge "$(git -C "$REG" show -s --format=%ct "$c")" ] || { echo "GO is older than the recipe's commit"; return 1; }
  [ "$(date -d "$(latest_start)" +%s 2>/dev/null || echo 9999999999)" -le "$(date -d "$HARD_LATEST" +%s)" ] || { echo "GO: LATEST_START is after $HARD_LATEST"; return 1; }
  echo "GO: recipe $c, latest start $(latest_start)"
}
pins_ok() {   # settings, code, start model and data as pinned
  local w
  ( cd "$S" && sha256sum --quiet -c PINS.env ) > /dev/null 2>&1 || { echo "x2.env or chain_x2.sh differs from PINS.env"; return 1; }
  ( cd "$CODE" && sha256sum --quiet -c "$S/PINS.code" ) > /dev/null 2>&1 || { echo "the code differs from PINS.code"; return 1; }
  w=$(xargs -P 8 -d '\n' -I{} bash -c 'echo "{}" | sha256sum --quiet -c - 2>&1' < "$S/PINS.files") || { echo "a pinned file differs: $(head -c 300 <<< "$w")"; return 1; }
  echo "settings, code, start model and data as pinned"
}
disk_check() {   # [own peak GB]
  local f m own=${1:-$OWN_PEAK_GB}; f=$(free_gb); m=$(( f - own - OTHER_RESERVE_GB ))
  echo "/home free $f GB - own peak $own - others' reserve $OTHER_RESERVE_GB = $m GB (floor 300)"; [ "$m" -ge 300 ]
}
locks_of() { echo "$W/scratch/larger_models/locks/gpu$1.lock"; ls "$W/eval_v96/locks/gpu$1.lock" "$W/eval_moe/locks/gpu$1.lock" 2>/dev/null; }

case $CMD in
prepare)
  [ -n "${3:-}" ] || { echo "prepare needs a commit"; exit 2; }
  [ ! -e "$CODE" ] || { echo "$CODE exists"; exit 1; }
  w=$(recipe_ok) || { echo "$w"; exit 1; }
  sha=$(git -C "$REPO" rev-parse --verify "$3^{commit}") || exit 1
  mkdir -p "$CODE" && git -C "$REPO" archive "$sha" | tar -x -C "$CODE" && echo "$sha" > "$S/CODE_COMMIT"
  ( cd "$CODE" && find . -type f -print0 | sort -z | xargs -0 sha256sum ) > "$S/PINS.code"
  ln -s /home/prachh/v/mmbu/envs/train/.venv "$CODE/envs/train/.venv"
  ( cd "$CODE" && unset VIRTUAL_ENV && TMPDIR=/home/prachh/work/tmp uv sync --locked --quiet ) || { echo "uv sync failed"; exit 1; }
  { ls "$START_MODEL"/*; ls "$PRUNED_BASE"/{config.json,export_base.json,model.safetensors.index.json}; echo "$DATA"; echo "$START_VERIFY"; } \
    | xargs -P 12 -d '\n' -n 1 sha256sum | sort -k2 > "$S/PINS.files"
  [ "$(grep "  $DATA\$" "$S/PINS.files" | cut -d' ' -f1)" = "$DATA_SHA" ] || { echo "the data is not $DATA_SHA"; exit 1; }
  while read -r h f; do   # the start model is what X's own verification recorded
    case $f in "$START_MODEL"/*) grep -q "\"$(basename "$f")\": \"$h\"" "$START_VERIFY" || { echo "$f is not the file X's verification recorded"; exit 1; } ;; esac
  done < "$S/PINS.files" || exit 1
  cp "$CODE/train/chain_x2.sh" "$S/chain_x2.sh"; chmod 0500 "$S/chain_x2.sh"
  ( cd "$S" && sha256sum x2.env chain_x2.sh > PINS.env )
  echo "prepared: code $sha, $(wc -l < "$S/PINS.files") pinned files"; exit 0 ;;
status)
  tail -n 6 "$CL" 2>/dev/null; ls "$ST"; for f in DONE FAILED STOP; do [ -e "$S/$f" ] && echo "$f: $(cat "$S/$f")"; done
  vd=$(ls -d "$R"/v*/ 2>/dev/null | sort -V | tail -1); [ -n "$vd" ] && tail -n 1 "${vd}logging.jsonl" | cut -c1-400
  echo "snapshots: $(ls "$R/snapshots" 2>/dev/null | tr '\n' ' ')"; echo "pids: $(run_pids | tr '\n' ' ')"; disk_check; exit 0 ;;
check)
  rc=0; echo "settings: $(grep -E '^[A-Z_0-9]+=' "$S/x2.env" | sed 's/ *#.*//' | tr '\n' ' ')"
  for f in recipe_ok pins_ok disk_check; do w=$($f) && echo "ok   $f: $w" || { echo "FAIL $f: $w"; rc=1; }; done
  w=$(go_ok) && echo "ok   $w" || echo "note not startable yet: $w"
  [ "$(date +%s)" -lt "$(date -d "$(latest_start)" +%s)" ] && echo "ok   before $(latest_start)" || { echo "FAIL after $(latest_start)"; rc=1; }
  [ -e "$R" ] && [ ! -e "$ST/attempt_1" ] && { echo "FAIL $R exists"; rc=1; }
  for g in ${GPUS//,/ }; do echo "note GPU $g holds $(used "$g") MiB"; done
  [ $rc = 0 ] && echo "check: passed" || echo "check: FAILED"; exit $rc ;;
start)
  [ "$S/chain_x2.sh" = "$(readlink -f "$0")" ] || { echo "start it as $S/chain_x2.sh"; exit 2; }
  for f in DONE FAILED STOP; do [ ! -e "$S/$f" ] || { echo "$S/$f exists: look at it, remove it to go on"; exit 1; }; done
  [ -e "$ST/trained" ] || w=$(go_ok) || { echo "$w"; exit 1; }
  if [ -n "$(run_pids)" ]; then nohup setsid "$S/chain_x2.sh" _keep "$S" 0 >> "$S/keeper.log" 2>&1 < /dev/null &
    echo "the training still runs (pids $(run_pids | tr '\n' ' ')); its snapshots are kept; start again when it has ended"; exit 1; fi
  nohup setsid "$S/chain_x2.sh" _drive "$S" > "$S/driver.out" 2>&1 < /dev/null &
  echo "started, pid $!; log $CL"; exit 0 ;;
_keep)   # links each complete save as long as the driver ($3) or the training lives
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
  local p; for p in $(run_pids); do kill -TERM "$p" 2>/dev/null; done
  for _ in $(seq 60); do [ -z "$(run_pids)" ] && return; sleep 2; done
  for p in $(run_pids); do kill -KILL "$p" 2>/dev/null; done; sleep 5
}
trap 'log "signal: ending the training"; end_run; snap link; fail "the driver received a signal"' TERM INT
fds=()
keeper() {   # without the locks: it must not hold a GPU after the training, nor the driver lock after this driver
  ( for fd in "${fds[@]}" 8; do exec {fd}>&-; done; exec nohup setsid "$S/chain_x2.sh" _keep "$S" $$ ) >> "$S/keeper.log" 2>&1 < /dev/null &
}
log "driver $$: run $RUN, code $(cat "$S/CODE_COMMIT"), GPUs $GPUS, start model $START_MODEL"
w=$(recipe_ok) || fail "$w"; log "$w"
w=$(pins_ok) || fail "$w"; log "$w"
is_trained() { snap trained --total-steps "$TOTAL_STEPS" --lr "$LR"; }

if [ ! -e "$ST/trained" ]; then
  [ ! -e "$R" ] || [ -e "$ST/attempt_1" ] || fail "$R exists already"
  w=$(go_ok) || fail "$w"; log "$w"
  if [ -e "$ST/attempt_1" ]; then snap link; if w=$(is_trained); then log "trained: $w"; touch "$ST/trained"; fi; fi   # the driver died, not the training
fi
if [ ! -e "$ST/trained" ]; then
  [ ! -e "$ST/attempt_2" ] || fail "DROPPED: both attempts are used"
  deadline=$(date -d "$(latest_start)" +%s); said=0
  while :; do   # locks, other MoE work, empty GPUs, disk
    [ -e "$ST/attempt_1" ] || [ "$(date +%s)" -lt "$deadline" ] || fail "not launched by $(latest_start); last reason: ${why:-none}"
    [ ! -e "$S/STOP" ] || fail "STOP"
    why=""; fds=()
    for k in "$MOE_LOCK" $(for g in ${GPUS//,/ }; do locks_of "$g"; done); do exec {fd}>>"$k"; fds+=("$fd"); flock -n "$fd" || { why="$k is held"; break; }; done
    if [ -z "$why" ]; then
      o=$(ls -d "$C"/sft_t3_*q36moe*/v*/checkpoint-* 2>/dev/null | grep -v "^$R/" | tr '\n' ' ')$(pgrep -f "output_dir $C/sft_[^ ]*q36moe" | tr '\n' ' ')
      [ -z "$o" ] || why="another MoE checkpoint or training: $o"
    fi
    [ -n "$why" ] || for k in 1 2 3; do
      for g in ${GPUS//,/ }; do m=$(used "$g"); [ -n "$m" ] && [ "$m" -lt 100 ] || why="GPU $g holds ${m:-?} MiB"; done
      [ -z "$why" ] || break; [ $k = 3 ] || sleep "${CONFIRM_S:-60}"
    done
    [ -n "$why" ] || w=$(disk_check) || why=$w
    [ -z "$why" ] && { log "launch conditions hold: $w"; break; }
    for fd in "${fds[@]}"; do exec {fd}>&-; done; fds=()
    if [ $(( $(date +%s) - said )) -ge 1800 ]; then log "waiting: $why"; said=$(date +%s); fi
    sleep "${POLL_S:-30}"
  done
  # the wait may have been long: GO, time and settings once more
  w=$(go_ok) || fail "$w"; ( cd "$S" && sha256sum --quiet -c PINS.env ) > /dev/null 2>&1 || fail "x2.env or chain_x2.sh changed"
  [ -e "$ST/attempt_1" ] || [ "$(date +%s)" -lt "$(date -d "$(latest_start)" +%s)" ] || fail "not launched by $(latest_start)"

  STOPPED=""
  step_line() { local vd; vd=$(ls -d "$R"/v*/ 2>/dev/null | sort -V | tail -1); tail -n 1 "${vd:-/nonexistent/}logging.jsonl" 2>/dev/null | grep -oE '"global_step/max_steps": "[0-9]+/[0-9]+' | grep -oE '[0-9]+/[0-9]+$'; }
  train_once() {   # [checkpoint]
    local p rc s m next need last f="$L/sft_$RUN.log" alert=0; last=$(date +%s)
    [ -f "$f" ] && mv "$f" "$L/sft_$RUN.before_$(date +%m%d%H%M%S).log"
    ( exec 8>&-; cd "$CODE" && export SEED="$SEED" DATA_SEED="$DATA_SEED" TRAINABLE=moe_heal SAVE_STEPS="$SAVE_STEPS" MODEL_TYPE=qwen3_5_moe HF_DATASETS_CACHE="$S/hf_datasets" \
        && exec train/sft.sh "$START_MODEL" "$GPUS" "$DATA" "$RUN" "$EPOCHS" "$LR" zero3 "$MAX_STEPS" --router_aux_loss_coef 0.001 \
          --lr_scheduler_type constant_with_warmup ${1:+--resume_from_checkpoint "$1"} ) > "$S/sft.outer.log" 2>&1 &
    p=$!; log "training pid $p${1:+, resumed from $1} ($f)"
    while kill -0 "$p" 2>/dev/null; do
      sleep "${WATCH_S:-15}"; flock -n "$ST/keeper.lock" true && keeper
      [ -f "$f" ] && last=$(stat -c %Y "$f")
      s=$(step_line); m=${s#*/}; s=${s%/*}; [ -n "$s" ] || { [ $(( $(date +%s) - last )) -ge 2400 ] && [ -n "$(run_pids)" ] && { log "no log line for 40 min"; end_run; }; continue; }
      if [ "$m" != "$TOTAL_STEPS" ] && [ -z "$STOPPED" ]; then STOPPED="DROPPED: the trainer plans $m steps, the recipe $TOTAL_STEPS"; end_run; fi
      if [ $(( $(date +%s) - last )) -ge 2400 ] && [ -n "$(run_pids)" ]; then log "no log line for 40 min: ending the training"; end_run; fi
      next=$(( (s / SAVE_STEPS + 1) * SAVE_STEPS - s )); need=$(( s / SAVE_STEPS * SAVE_STEPS )); why=""
      [ $(( $(free_gb) - CKPT_GB )) -ge 300 ] || why="$(free_gb) GB free, the next save ($CKPT_GB GB) would leave less than 300"
      [ "$need" = 0 ] || [ -d "$R/snapshots/checkpoint-$need" ] || why="the snapshot of step $need is missing"
      if [ -n "$why" ] && [ -n "$(run_pids)" ] && [ "$(( s % SAVE_STEPS ))" -ge "${GRACE_STEPS:-60}" ]; then     # right after a save, the save itself may still be on
        [ $(( $(date +%s) - alert )) -lt 600 ] || { log "ALERT: $why (next save in $next steps)"; alert=$(date +%s); }
        [ "$next" -gt "${GUARD_STEPS:-60}" ] || { STOPPED="$why, ended at step $s before the save"; end_run; }
      fi
      if [ -e "$S/STOP" ] && [ -z "$STOPPED" ]; then STOPPED="STOP at step $s"; end_run; fi
    done
    wait "$p"; rc=$?; log "train/sft.sh exit $rc (its fp32_from_zero epilogue may fail on Qwen3.6's BF16 tensors, as in X's run; judged below)"
  }
  for a in 1 2; do
    [ -e "$ST/attempt_$a" ] && continue
    k=""; if [ $a = 2 ]; then w=$(snap link); [ -z "$w" ] || log "$w"; k=$(snap resume) || fail "DROPPED: no second attempt: $k"; fi
    w=$(disk_check $(( OWN_PEAK_GB * (a == 1) + a / 2 * (OWN_PEAK_GB + CKPT_GB - EXPORT_GB) ))) || [ $a = 1 ] || fail "disk before the second attempt: $w"
    date -Is > "$ST/attempt_$a"; train_once "$k"
    end_run; w=$(snap link 2>&1); [ -z "$w" ] || log "$w"
    if w=$(is_trained); then log "trained: $w"; touch "$ST/trained"; break; fi
    log "attempt $a did not finish: $w"
    [ -z "$STOPPED" ] || fail "$STOPPED"
    sleep "${CONFIRM_S:-60}"
  done
  for fd in "${fds[@]}"; do exec {fd}>&-; done; fds=(); touch "$ST/gpus_free"; log "GPUs $GPUS released"
  [ -e "$ST/trained" ] || fail "DROPPED: the training did not complete in two attempts"
fi

# ---- export, average, verify (CPU) --------------------------------------------------------------------------------------
n=$(tr ',' '\n' <<< "$SNAP_STEPS" | grep -c .)
[ $(( $(free_gb) - (n + 1) * EXPORT_GB )) -ge 300 ] || fail "disk: $(free_gb) GB free, the exports and the average need $(( (n + 1) * EXPORT_GB )) above 300"
common=(--x "$START_MODEL" --base "$PRUNED_BASE" --experts "$EXPECT_EXPERTS" --top-k "$EXPECT_TOPK" --total "$EXPECT_TOTAL" --active "$EXPECT_ACTIVE" --trained "$EXPECT_TRAINED")
export OMP_NUM_THREADS=4; mkdir -p "$R/snapshot_exports"; parts=(); pids=(); log "exporting $n snapshots"
for s in ${SNAP_STEPS//,/ }; do
  parts+=("$R/snapshot_exports/checkpoint-$s")
  while [ "$(jobs -rp | wc -l)" -ge "${EXPORT_JOBS:-3}" ]; do sleep 1; done
  avg train.x2_avg export --snapshot "$R/snapshots/checkpoint-$s" --out "$R/snapshot_exports/checkpoint-$s" --sibling "$SIBLING" "${common[@]}" > "$S/export_$s.log" 2>&1 & pids+=($!)
done
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
for s in ${SNAP_STEPS//,/ }; do log "export $s: $(tail -n 1 "$S/export_$s.log" | cut -c1-300)"; done
[ $bad = 0 ] || fail "a snapshot's export or its verification failed ($S/export_*.log)"
if [ ! -e "$R/export" ]; then
  tmp=$R/export.unverified; rm -rf -- "$tmp"; log "averaging X and $n snapshots"
  avg package.soup --out "$tmp" "$START_MODEL" "${parts[@]}" > "$S/average.log" 2>&1 || fail "the average was refused or failed ($S/average.log); if the refusal is about X and the snapshots themselves: DROPPED"
  avg train.x2_avg verify "${common[@]}" --avg "$tmp" --final "$R/export" --x-verify "$START_VERIFY" --checkpoint "$(ls -d "$R"/v*/checkpoint-"$TOTAL_STEPS" | sort -V | tail -1)" \
    --json "$R/export_verify.json" "${parts[@]}" > "$S/verify.log" 2>&1 || fail "DROPPED: the average did not verify ($S/verify.log, $R/export_verify.json)"
fi
log "average: $(tail -n 1 "$S/verify.log")"
( cd "$R/export" && sha256sum -- * ) > "$S/EXPORT_SHA256SUMS"
echo "$(date -Is) $RUN trained; $R/export is the verified average of X and $n snapshots. The checkpoints and $R/snapshot_exports can go (coordinator)" > "$S/DONE"
log "DONE: $R/export verified"
