#!/bin/bash
# make_chain_v96.sh n2|n3: generates the detached training chain of one v9.6a candidate and starts nothing. Contract:
# tools/v96/INTERFACES.md sections 3, 4, 7 and 9; rules: addendum 4.2, 4.3, 5.4, NA-3, NA-12 and NA-14 as pinned in
# PINS.txt. Adapted from the coordinator's make_chain_v95c.sh (rc5's 9B recipe), make_chain_fill.sh (F1's 0.8B recipe) and
# resume_stage_v94.sh (one resume from the last checkpoint). Run it in the newdata-v96 worktree, after the freeze and after
# V96A_VERIFIED.json (the data's sha256 and row count are written into the chain):
#   bash tools/v96/make_chain_v96.sh n2        (make_chain_n2.sh and make_chain_n3.sh call this)
# It writes $C/chain_n2/{chain_n2.sh (0400), code/ (git archive of HEAD), CODE_COMMIT, state/} and prints the chain's
# sha256 (pin N2_TRAIN_CHAIN) and the arm command. Exit 0; 2 = refused: no or failing marker, manifest or data mismatch,
# uncommitted code, a recipe blob or text that differs from the pins, or an existing folder or run.
# TEST mode (INTERFACES section 9): V96_TEST=1 V96_TEST_ROOT=<folder under /home/prachh/work/tmp/>; the stubs lie in
# $V96_TEST_ROOT/bin, the data and outputs under $V96_TEST_ROOT itself, the fake MAIN in $V96_TEST_ROOT/main. V96_TEST_NOW is
# here the path of a clock file (epoch seconds), which the sleep stub advances.
set -euo pipefail
umask 077
refuse() { echo "refused: $*" >&2; exit 2; }
trap 'echo "refused: unexpected error at line $LINENO" >&2; exit 2' ERR
case "${1:-}" in n2) LC=n2; UC=N2 ;; n3) LC=n3; UC=N3 ;; *) echo "usage: $0 n2|n3" >&2; exit 2 ;; esac
REPO=$(cd "$(dirname "$0")/../.." && pwd -P)
export GIT_OPTIONAL_LOCKS=0

# --- paths, TEST mode ------------------------------------------------------------------------------------------------
if [ "${V96_TEST:-0}" = 1 ]; then
  ROOT=$(realpath -e "${V96_TEST_ROOT:?}") || refuse "V96_TEST_ROOT does not exist"
  case $ROOT in /home/prachh/work/tmp/?*) ;; *) refuse "V96_TEST_ROOT is not under /home/prachh/work/tmp/" ;; esac
  W=$ROOT; MAIN=$ROOT/main; PATH=$ROOT/bin:$PATH
  RECIPE_BASE=${V96_TEST_RECIPE_BASE:?}
else
  [ "${V96_TEST:-0}" = 0 ] && [ -z "$(compgen -v V96_TEST_ || true)" ] || refuse "V96_TEST_* is set without V96_TEST=1"
  W=/home/prachh/work/mmbu; MAIN=/home/prachh/v/mmbu
  RECIPE_BASE=b408653f7fe4df0ad187db8488563c826105f66d   # chain_v95c/CODE_COMMIT: recipe code = rc5's, F1's and G5's runs'
  [ "$REPO" = "$MAIN/.claude/worktrees/newdata-v96" ] || refuse "run it in the newdata-v96 worktree, not in $REPO"
  [ "$(git -C "$REPO" branch --show-current)" = newdata-v96 ] || refuse "$REPO is not on branch newdata-v96"
fi
C=$W/scratch/coordinator; S=$C/chain_$LC
VERIFIED=$W/scratch/v96_prep/round/V96A_VERIFIED.json
DATA=$W/sft/v96a/full.jsonl; GO=$W/sft/v96a/V96A_TRAIN_GO; MANIFEST=$W/sft/v96a/FREEZE_MANIFEST.json
for p in "$S" "$W/ckpt" "$W/logs" "$W/eval_v96"; do
  [ "${V96_TEST:-0}" = 0 ] || [[ $(realpath -m "$p") == "$ROOT"/* ]] || refuse "$p leaves V96_TEST_ROOT"
done
[ ! -e "$S" ] || refuse "$S exists (an earlier make?)"

# --- code and pins, as committed -------------------------------------------------------------------------------------
[ -z "$(git -C "$REPO" status --porcelain)" ] || refuse "uncommitted changes in $REPO"
COMMIT=$(git -C "$REPO" rev-parse HEAD)
PINS=$(git -C "$REPO" show HEAD:tools/v96/PINS.txt)
pin() {
  local v; v=$(grep -E "^$1=" <<< "$PINS") || refuse "PINS.txt has no $1"
  [ "$(wc -l <<< "$v")" = 1 ] && [ "${v#*=}" != TO_FILL ] || refuse "PINS.txt: $1 is repeated or TO_FILL"
  echo "${v#*=}"
}
BLOBS=
for k in RECIPE_SFT_SH RECIPE_TRAINABLE_ARGS CODE_EXPORT CODE_GUARD CODE_SAFETENSORS_IO CODE_PARAM_COUNT CODE_ENV_TRAIN_SH CODE_ENV_TRAIN_LOCK; do
  v=$(pin "$k"); [ "$(git -C "$REPO" rev-parse "HEAD:${v#*  }")" = "${v%%  *}" ] || refuse "$k: ${v#*  } is not the pinned blob"
  BLOBS+="$v"$'\n'
done
v=package/fp32_from_zero.py; BLOBS+="$(git -C "$REPO" rev-parse "HEAD:$v")  $v"       # not pinned: covered by the next check
git -C "$REPO" diff --quiet "$RECIPE_BASE" HEAD -- train/sft.sh train/trainable_args.sh envs/train/ package/export.py \
  package/fp32_from_zero.py package/safetensors_io.py package/param_count.py pyproject.toml uv.lock \
  || refuse "the recipe code differs from $RECIPE_BASE (rc5's and F1's recipe)"
v=$(pin CODE_ENV_TRAIN_LOCK)
[ "$(git hash-object "$MAIN/envs/train/uv.lock")" = "${v%%  *}" ] || refuse "$MAIN/envs/train/uv.lock is not the pinned one"
[ -d "$MAIN/envs/train/.venv" ] || refuse "$MAIN/envs/train/.venv is missing"

# the recipe text of the pins must be the one that the arguments below implement
if [ $UC = N2 ]; then
  RUNS=$(pin N2_RUN); SEEDS=$(pin N2_SEED)
  [ "$(pin N2_GPUS) $(pin N2_GPU_COUNT)" = "1,2,7 3" ] || refuse "N2_GPUS / N2_GPU_COUNT are not 1,2,7 / 3"
  [ "$(pin N2_RECIPE)" = "train/sft.sh Qwen/Qwen3.5-9B, TRAINABLE=mlp_gate_up: LR 1e-5, cosine, 3% warmup, weight decay 0, packing 16384, 2 epochs, zero3, SAVE_STEPS=500; served non-thinking" ] \
    || refuse "N2_RECIPE is not the recipe of this generator"
  RECIPE='MODEL=Qwen/Qwen3.5-9B; EPOCHS=2; LR=1e-5; ZERO=zero3; SAVE=500; TRACK=2; NEED_GB=180; TRAIN_SET=mlp_gate_up; PORT0=29760'
  SLOTS='SLOTS=("1 2 7")'
  FREEZE=CUTOFF_FREEZE_N2_ALONE; EXPORT_LATEST=CUTOFF_N2
else
  RUNS=$(pin N3_RUNS); SEEDS=$(pin N3_SEEDS)
  [ "$(pin N3_GPUS) $(pin N3_GPUS_PER_RUN)" = "0,1,2,7 1" ] || refuse "N3_GPUS / N3_GPUS_PER_RUN are not 0,1,2,7 / 1"
  [ "$(pin N3_RECIPE)" = "train/sft.sh Qwen/Qwen3.5-0.8B, TRAINABLE=all: LR 2e-5 (ViT 2e-6, projector 1e-5), cosine, 3% warmup, weight decay 0, packing 16384, 2 epochs, zero2, SAVE_STEPS=1000" ] \
    || refuse "N3_RECIPE is not the recipe of this generator"
  RECIPE='MODEL=Qwen/Qwen3.5-0.8B; EPOCHS=2; LR=2e-5; ZERO=zero2; SAVE=1000; TRACK=3; NEED_GB=40; TRAIN_SET=all; PORT0=29761'
  SLOTS='SLOTS=(0 2 7 1)'
  FREEZE=CUTOFF_FREEZE_N2_N3; EXPORT_LATEST=CUTOFF_N3_FOURTH_EXPORT
fi
read -ra r <<< "$RUNS"; read -ra s <<< "$SEEDS"
[ ${#r[@]} = ${#s[@]} ] || refuse "$UC: ${#r[@]} runs but ${#s[@]} seeds"
for i in "${!r[@]}"; do
  case ${r[i]} in *_d"${s[i]}") ;; *_d[0-9]*) refuse "run ${r[i]} does not carry seed ${s[i]}" ;; *) [ "${s[i]}" = 42 ] || refuse "run ${r[i]}: seed ${s[i]}, not 42" ;; esac
  [ ! -e "$W/ckpt/${r[i]}" ] || refuse "$W/ckpt/${r[i]} exists"
done

# --- the frozen, verified data ---------------------------------------------------------------------------------------
for f in "$VERIFIED" "$GO" "$MANIFEST" "$DATA"; do [ -s "$f" ] || refuse "$f is missing"; done
D_ROWS=$(jq -er .rows "$MANIFEST") && D_SHA=$(jq -er '.verify["frozen_full.jsonl_sha256"]' "$MANIFEST") || refuse "$MANIFEST: no rows or sha256"
[[ $D_SHA =~ ^[0-9a-f]{64}$ && $D_ROWS =~ ^[0-9]+$ ]] || refuse "$MANIFEST: rows or sha256 malformed"
MANIFEST_SHA=$(sha256sum "$MANIFEST" | cut -d' ' -f1)
jq -e --arg m "$MANIFEST_SHA" --arg d "$D_SHA" --argjson n "$D_ROWS" --argjson t "${V96_TEST:-0}" \
  '.verdict == "PASS" and .minimum_wave_ok == true and .manifest_sha256 == $m and .d_sha == $d and .rows == $n
   and ((.test // false) == false or $t == 1)' "$VERIFIED" > /dev/null || refuse "$VERIFIED: not PASS, no minimum wave, or not this freeze"
REP=$(jq -r '.report // empty' "$VERIFIED"); RSHA=$(jq -r '.report_sha256 // empty' "$VERIFIED")
[ -n "$RSHA" ] && [ -f "$REP" ] && [ "$(sha256sum "$REP" | cut -d' ' -f1)" = "$RSHA" ] || refuse "$VERIFIED: its report is missing or has another sha256"
[ "$(tr -dc 0-9 < "$GO")" = "$D_ROWS" ] && [ "$(wc -l < "$DATA")" = "$D_ROWS" ] || refuse "row counts differ: manifest $D_ROWS, GO marker or data file"
[ "$(sha256sum "$DATA" | cut -d' ' -f1)" = "$D_SHA" ] || refuse "$DATA is not the manifest's file"

# every pin that goes into the chain, read before anything is written
FREEZE_CUT=$(pin $FREEZE); LAST_START=$(pin CUTOFF_LAST_TRAIN_START); EXPORT_LATEST=$(pin $EXPORT_LATEST)
N3_CUT=$(pin CUTOFF_N3); N3_4TH=$(pin CUTOFF_N3_FOURTH_EXPORT); N3_MIN=$(pin N3_MIN_RUNS); HOURS=$(pin N3_GPUS36_LAUNCH_PLUS_HOURS)
X_FINAL=$(pin X_FINAL); X_PRELOOK=$(pin X_PRELOOK); XP=$(pin X_PASS_WORD)
[ "$XP" = PASSED ] || refuse "X_PASS_WORD is not PASSED"
[ "${V96_TEST:-0}" = 0 ] || [[ $X_FINAL == "$ROOT"/* && $X_PRELOOK == "$ROOT"/* ]] || refuse "X's record paths leave V96_TEST_ROOT"
NEED_S=$(awk -v h="$HOURS" 'BEGIN { printf "%d", h * 3600 }')

# --- the folder ------------------------------------------------------------------------------------------------------
mkdir -p "$C"; mkdir "$S"
trap 'rc=$?; [ $rc = 0 ] || { mv "$S" "$S.refused.$(date +%Y%m%dT%H%M%S).$$"; echo "refused: generation failed; the partial folder was renamed" >&2; exit 2; }' EXIT
mkdir "$S/code" "$S/state"
git -C "$REPO" archive "$COMMIT" | tar -x -C "$S/code"
echo "$COMMIT" > "$S/CODE_COMMIT"
ln -s "$MAIN/envs/train/.venv" "$S/code/envs/train/.venv"
( cd "$S/code" && unset VIRTUAL_ENV && TMPDIR=/home/prachh/work/tmp uv sync --frozen --quiet )
OUT=$S/chain_$LC.sh
{
cat <<EOF
#!/bin/bash
# GENERATED $(date -Is) by tools/v96/make_chain_v96.sh $LC (commit $COMMIT): $UC's training chain on sft/v96a. The rules and
# the names are those of tools/v96/INTERFACES.md sections 3, 4 and 7.
# Arm: nohup setsid bash $OUT > $W/logs/chain_$LC.outer.log 2>&1 < /dev/null &
# Never edit this file: its sha256 is the pin ${UC}_TRAIN_CHAIN, and bash reads it while it runs.
CAND=$UC
W=$W
S=$S
D=$DATA
D_SHA=$D_SHA
D_ROWS=$D_ROWS
MANIFEST_SHA=$MANIFEST_SHA
RUNS="$RUNS"
SEEDS="$SEEDS"
$RECIPE
$SLOTS
FREEZE_CUT='$FREEZE_CUT'; LAST_START='$LAST_START'; EXPORT_LATEST='$EXPORT_LATEST'
N3_CUT='$N3_CUT'; N3_4TH='$N3_4TH'; N3_MIN=$N3_MIN; NEED_S=$NEED_S
X_FINAL=$X_FINAL
X_PRELOOK=$X_PRELOOK
RECIPE_BLOBS='$BLOBS'
# --- tools/v96/v96_gpu.sh, unchanged ----------------------------------------------------------------------------------
EOF
git -C "$REPO" show HEAD:tools/v96/v96_gpu.sh | tail -n +2
cat <<'EOF'
# --- the chain --------------------------------------------------------------------------------------------------------
# One driver starts every stage (= one run: training, FP32 masters, export). A stage runs in its own session, holds the
# GPU locks through inherited descriptors, and carries V96_STAGE=<id> in its environment: that is how the driver finds a
# stage's processes, also torchrun's workers (own sessions), and how it never touches another process. The driver holds no
# result in memory: after an outage, arm it again. It adopts a stage that still runs; a stage that died has failed.
# state/: <run>.started, .stage (id, start, seconds needed, GPUs), .failed1 (first failure), <run>_resumed (written before
#   the only second attempt), .failed (final), .exported, .ended; gpu0_open_since; N?_TRAIN_ENDED; driver.lock.
# state/STOP (coordinator): nothing more is launched; running stages finish, then exit 4. Remove it and arm again.
# Exit: 0 every launched stage exported, 1 a stage failed for good, 2 refused, 3 abandoned (X, wave, cutoffs), 4 STOP.
set -u
umask 077
LC=${CAND,,}; SELF=$S/chain_$LC.sh
refuse() { echo "chain_$LC: refused: $*" >&2; exit 2; }
if [ "${V96_TEST:-0}" = 1 ]; then
  ROOT=$(realpath -e "${V96_TEST_ROOT:-/nonexistent}") || refuse "no V96_TEST_ROOT"
  case $ROOT in /home/prachh/work/tmp/?*) ;; *) refuse "V96_TEST_ROOT is not under /home/prachh/work/tmp/" ;; esac
  for p in "$S" "$W/ckpt" "$W/logs" "$W/eval_v96"; do [[ $(realpath -m "$p") == "$ROOT"/* ]] || refuse "$p leaves V96_TEST_ROOT"; done
  TEST=1; TAG=' "test": true'; PATH=$ROOT/bin:$PATH
else
  [ "${V96_TEST:-0}" = 0 ] && [ -z "$(compgen -v V96_TEST_)" ] || refuse "V96_TEST_* is set without V96_TEST=1"
  [ "$W" = /home/prachh/work/mmbu ] || refuse "a chain generated in TEST mode"
  TEST=0; TAG=
fi
[ "$(realpath "$0")" = "$SELF" ] || refuse "run $SELF, not a copy"
CODE=$S/code; ST=$S/state; L=$W/logs; CKPT=$W/ckpt; E=$W/eval_v96; CL=$L/chain_$LC.log
GO=$W/sft/v96a/V96A_TRAIN_GO; MANIFEST=$W/sft/v96a/FREEZE_MANIFEST.json
VERIFIED=$W/scratch/v96_prep/round/V96A_VERIFIED.json; CANCELLED=$W/scratch/v96_prep/round/WAVE_CANCELLED
N2_ST=$W/scratch/coordinator/chain_n2/state; MOE_LOCK=$W/scratch/coordinator/moe/MOE_TRAINING.lock
MIN_FREE_GB=300
sec() { date -d "$1" +%s; }
T_FREEZE=$(sec "$FREEZE_CUT") && T_START=$(sec "$LAST_START") && T_EXPORT=$(sec "$EXPORT_LATEST") \
  && T_N3=$(sec "$N3_CUT") && T_N3_4TH=$(sec "$N3_4TH") || refuse "a cutoff is not a time"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0
export TMPDIR=/home/prachh/work/tmp HF_HOME=/home/prachh/work/cache/huggingface HF_HUB_OFFLINE=1
unset VIRTUAL_ENV TRAINABLE SEED DATA_SEED MASTER_PORT SAVE_STEPS MODEL_TYPE TEMPLATE
export CUDA_VISIBLE_DEVICES=            # only train/sft.sh pins GPUs

now_s() { if [ $TEST = 1 ] && [ -n "${V96_TEST_NOW:-}" ]; then cat "$V96_TEST_NOW"; else date +%s; fi; }
iso() { date -d "@$1" -Is; }
log() { echo "$(iso "$(now_s)") $*" >> "$CL"; }
SAID=; SAID_AT=0
say() {              # a waiting line: logged when it changes, else every 30 minutes
  local t; t=$(now_s); [ "$*" = "$SAID" ] && [ $((t - SAID_AT)) -lt 1800 ] && return; SAID=$*; SAID_AT=$t; log "$*"
}
mark() { echo "$(iso "$(now_s)") ${*:2}$TAG" > "$ST/.$1.tmp" && mv "$ST/.$1.tmp" "$ST/$1"; }
free_gb() { df -BG --output=avail /home | tail -1 | tr -dc 0-9; }

# --- one stage --------------------------------------------------------------------------------------------------------
last_ckpt() { ls -d "$CKPT/$1"/v*/checkpoint-* 2>/dev/null | sort -V | tail -1; }
resume_ckpt() {      # the newest complete checkpoint (trainer_state.json is written last; ZeRO state), or nothing
  local k; while read -r k; do
    [ -s "$k/trainer_state.json" ] && ls -d "$k"/global_step* > /dev/null 2>&1 && { echo "$k"; return; }
  done < <(ls -d "$CKPT/$1"/v*/checkpoint-* 2>/dev/null | sort -rV)
}
steps_done() {       # the newest run folder logged its final summary at max_steps, and the last checkpoint is that step
  local vd gs last; vd=$(ls -d "$CKPT/$1"/v*/ 2>/dev/null | sort -V | tail -1); [ -f "${vd}logging.jsonl" ] || return 1
  gs=$(grep '^{"train_runtime"' "${vd}logging.jsonl" | tail -1 | grep -oE '"global_step/max_steps": "[0-9]+/[0-9]+"' | grep -oE '[0-9]+/[0-9]+')
  [ -n "$gs" ] && [ "${gs%/*}" = "${gs#*/}" ] || return 1
  last=$(last_ckpt "$1"); [[ $last == "$vd"* ]] && [ "${last##*-}" = "${gs%/*}" ]
}
run_tool() {         # sft.sh | fp32 | export, from the code copy; TEST mode: the dummy of the same name
  local t=$1; shift; cd "$CODE" || exit 1
  [ $TEST = 1 ] && exec "$ROOT/bin/$t" "$@"
  case $t in
    sft.sh) exec train/sft.sh "$@" ;;
    fp32) exec uv run --project envs/train --no-sync python -m package.fp32_from_zero "$@" ;;
    export) exec uv run --quiet --no-sync python -m package.export "$@" ;;
  esac
}
stage_end() { log "$1: $2"; mark "$1.ended" "$V96_STAGE $2"; exit "$3"; }
stage_main() {       # run gpus train|export checkpoint|-
  local R=$1 G=$2 MODE=$3 FROM=$4 rc i=0 r seeds extra=(); read -ra seeds <<< "$SEEDS"
  [ -n "${V96_STAGE:-}" ] && [ "$V96_STAGE" = "$(cut -d' ' -f1 "$ST/$R.stage" 2>/dev/null)" ] || refuse "stages are started by the driver only"
  for r in $RUNS; do [ "$r" = "$R" ] && break; i=$((i + 1)); done
  if [ "$MODE" = train ]; then
    [ "$FROM" = - ] || extra=(-1 --resume_from_checkpoint "$FROM")
    ( export SEED=${seeds[i]} DATA_SEED=${seeds[i]} TRAINABLE=$TRAIN_SET MASTER_PORT=$((PORT0 + i)) SAVE_STEPS=$SAVE
      run_tool sft.sh "$MODEL" "$G" "$D" "$R" "$EPOCHS" "$LR" "$ZERO" "${extra[@]}" ); rc=$?
    log "$R: SFT exit $rc"
  fi
  steps_done "$R" || stage_end "$R" "the training did not complete ($L/sft_$R.log)" 1
  FROM=$(last_ckpt "$R")
  if [ ! -f "$FROM/fp32_overrides.safetensors" ]; then     # sft.sh's last step did not run or failed
    ( run_tool fp32 "$FROM" ); [ -f "$FROM/fp32_overrides.safetensors" ] || stage_end "$R" "no FP32 masters in $FROM" 1
  fi
  if ( run_tool export --checkpoint "$FROM" --out "$CKPT/$R/export" --sibling "$MODEL" --track "$TRACK" ) > "$L/export_$R.log" 2>&1 \
      && grep -q '"ok": true' "$L/export_$R.log" && [ -s "$CKPT/$R/export/config.json" ]; then
    mark "$R.exported" "$CKPT/$R/export from $FROM"; stage_end "$R" "EXPORTED $CKPT/$R/export" 0
  fi
  stage_end "$R" "the export failed ($L/export_$R.log)" 1
}

# --- the driver's view of its stages ---------------------------------------------------------------------------------
stage_pids() { local f; for f in $(grep -lzxF -- "V96_STAGE=$1" /proc/[0-9]*/environ 2>/dev/null); do f=${f#/proc/}; echo "${f%/environ}"; done; }
stop_stage() {       # id: TERM, then KILL after 2 minutes; only processes that carry this stage's id
  local p k; p=$(stage_pids "$1"); [ -z "$p" ] && return 0
  kill -TERM $p 2>/dev/null
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do sleep 10; [ -z "$(stage_pids "$1")" ] && return 0; done
  p=$(stage_pids "$1"); [ -n "$p" ] && kill -KILL $p 2>/dev/null; sleep 10; [ -z "$(stage_pids "$1")" ]
}
STATUS=
look() {             # run -> STATUS NEW | RUNNING | RETRY | DONE | FAILED; closes a stage that has ended
  local R=$1 id="" why; STATUS=
  read -r id _ 2>/dev/null < "$ST/$R.stage"
  if [ -n "$id" ] && [ -n "$(stage_pids "$id")" ]; then
    grep -qsF " $id " "$ST/$R.ended" || { STATUS=RUNNING; return; }
    sleep 10; stop_stage "$id" || { say "$R: ended, but processes of stage $id do not stop"; STATUS=RUNNING; return; }
  fi
  if [ -e "$ST/$R.exported" ]; then STATUS=DONE
  elif [ -e "$ST/$R.failed" ]; then STATUS=FAILED
  elif [ ! -e "$ST/$R.started" ]; then STATUS=NEW
  else
    why=$(grep -sF " $id " "$ST/$R.ended" | sed "s/^.* $id //"); why=${why:-its processes ended without a result}
    if [ -e "$ST/${R}_resumed" ]; then
      log "FAIL: $R: $why, after its resume (final)"; mark "$R.failed" "after its resume: $why"; STATUS=FAILED
    else
      [ -e "$ST/$R.failed1" ] || { log "FAIL: $R: $why (first attempt)"; mark "$R.failed1" "$why"; }
      STATUS=RETRY
    fi
  fi
}

# --- may a stage start? ----------------------------------------------------------------------------------------------
# V = OK | WAIT | OVER | REFUSED, WHY = the reason
verdict() { V=$1; WHY=${*:2}; }
wave_check() {       # the freeze, its independent verification and the wave
  local t a b m n d at tst va; t=$(now_s)
  [ -e "$CANCELLED" ] && { verdict OVER "WAVE_CANCELLED exists"; return; }
  if [ ! -s "$GO" ] || [ ! -s "$VERIFIED" ]; then
    [ "$t" -gt "$T_FREEZE" ] && verdict OVER "no verified freeze by $FREEZE_CUT" || verdict WAIT "waiting for V96A_TRAIN_GO and V96A_VERIFIED.json"
    return
  fi
  IFS='|' read -r a b m n d at tst < <(jq -r '[.verdict, .minimum_wave_ok, .manifest_sha256, .rows, .d_sha, .verified_at, (.test // false)] | map(tostring) | join("|")' "$VERIFIED" 2>/dev/null)
  [ "${a:-}" = PASS ] && [ "$b" = true ] || { verdict REFUSED "V96A_VERIFIED.json is not PASS with minimum_wave_ok"; return; }
  [ "$tst" = false ] || [ $TEST = 1 ] || { verdict REFUSED "V96A_VERIFIED.json is a test record"; return; }
  [ "$m" = "$MANIFEST_SHA" ] && [ "$n" = "$D_ROWS" ] && [ "$d" = "$D_SHA" ] || { verdict REFUSED "V96A_VERIFIED.json names another freeze"; return; }
  [[ $at =~ ^2026-12-[0-9]{2}T[0-9:.]+(Z|[+-][0-9]{2}:?[0-9]{2})$ ]] && va=$(sec "$at") && [ "$va" -le $((t + 60)) ] \
    || { verdict REFUSED "verified_at '$at' is not a past time with an offset"; return; }
  [ "$va" -le "$T_FREEZE" ] && verdict OK || verdict OVER "verified at $at, after the freeze cutoff $FREEZE_CUT"
}
MODE=; FROM=; NEED=0
run_check() {        # run status: sets MODE (train | export), FROM (checkpoint | -) and NEED (seconds), then V
  local R=$1 t s m r id st0 need n=0; t=$(now_s); MODE=train; FROM=-; NEED=$NEED_S
  if [ "$2" = NEW ]; then
    [ ! -e "$CKPT/$R" ] || { verdict REFUSED "$CKPT/$R exists without a state of this chain"; return; }
  elif steps_done "$R"; then MODE=export; NEED=1800
  else
    FROM=$(resume_ckpt "$R"); FROM=${FROM:--}
    if [ "$FROM" != - ]; then       # the training left, plus 30 minutes for the start and the export
      IFS=' ' read -r s m < <(jq -r '"\(.global_step) \(.max_steps)"' "$FROM/trainer_state.json" 2>/dev/null)
      [[ ${s:-} =~ ^[0-9]+$ && ${m:-} =~ ^[1-9][0-9]*$ ]] && [ "$s" -le "$m" ] && NEED=$((NEED_S * (m - s) / m + 1800))
      [ "$NEED" -le "$NEED_S" ] || NEED=$NEED_S
    fi
  fi
  if [ $MODE = export ]; then       # no training stage: only the last useful export time binds
    [ "$t" -le "$T_EXPORT" ] || { verdict OVER "past $EXPORT_LATEST"; return; }
  else
    [ "$t" -le "$T_START" ] || { verdict OVER "past the last training start $LAST_START"; return; }
    if [ $CAND = N3 ] && [ $((t + NEED)) -gt "$T_N3" ]; then
      for r in $RUNS; do            # the runs exported, or on the way to an export by N3's decision time
        if [ -e "$ST/$r.exported" ]; then n=$((n + 1)); continue; fi
        read -r id st0 need _ 2>/dev/null < "$ST/$r.stage" || continue
        [ $((st0 + need)) -le "$T_N3" ] && [ -n "$(stage_pids "$id")" ] && n=$((n + 1))
      done
      [ $n -lt "$N3_MIN" ] && [ $((t + NEED)) -le "$T_N3_4TH" ] \
        || { verdict OVER "8.8-hour rule: no export by $N3_CUT ($n runs can export by then), or none by $N3_4TH"; return; }
    fi
  fi
  [ "$(free_gb)" -ge $((MIN_FREE_GB + NEED_GB)) ] || { verdict WAIT "less than $((MIN_FREE_GB + NEED_GB)) GB free on /home"; return; }
  verdict OK
}
data_check() {       # the code copy's recipe files and the frozen data, just before a launch
  local b f n g s
  while read -r b f; do [ "$(git hash-object --no-filters "$CODE/$f" 2>/dev/null)" = "$b" ] || { verdict REFUSED "$CODE/$f is not the pinned blob"; return; }; done <<< "$RECIPE_BLOBS"
  [ "$(sha256sum "$MANIFEST" | cut -d' ' -f1)" = "$MANIFEST_SHA" ] || { verdict REFUSED "$MANIFEST changed"; return; }
  n=$(wc -l < "$D"); g=$(tr -dc 0-9 < "$GO"); s=$(sha256sum "$D" | cut -d' ' -f1)
  [ "$n" = "$D_ROWS" ] && [ "$g" = "$D_ROWS" ] && [ "$s" = "$D_SHA" ] \
    || { verdict REFUSED "frozen data check failed: rows $n, V96A_TRAIN_GO $g, expected $D_ROWS; sha256 $s, expected $D_SHA"; return; }
  log "v96a data ok: $D_ROWS rows, sha256 $D_SHA"; verdict OK
}
x_passed() { [ $CAND = N3 ] && [ "$(v96_x_state)" = PASSED ]; }
word() { jq -r '.status // empty' "$1" 2>/dev/null; }
n2_decided() {
  case $(word "$E/gate/N2/final.json") in ADOPTED|NOT_ADOPTED|ABANDONED) return 0 ;; esac
  case $(word "$E/gate/N2/prelook.json") in NOT_ADOPTED|ABANDONED) return 0 ;; *) return 1 ;; esac
}
track_gpu0() {       # when GPU 0 opened (N3 waits up to 2 hours for the comparators' scoring there)
  if v96_gpu0_open; then [ -e "$ST/gpu0_open_since" ] || now_s > "$ST/gpu0_open_since"; else rm -f "$ST/gpu0_open_since"; fi
}
slot_open() {        # N3's GPUs in the order of the addendum: 0 after X and the comparators, 2 and 7 after N2's training, 1 after N2
  [ $CAND = N2 ] && return 0
  case $1 in
    0) track_gpu0; [ -e "$ST/gpu0_open_since" ] || return 1
       [ ! -e "$MOE_LOCK" ] || ( exec 7< "$MOE_LOCK" && flock -n 7 ) || return 1
       [ -e "$E/state/COMPARATORS_DONE" ] || [ $(($(now_s) - $(cat "$ST/gpu0_open_since"))) -ge 7200 ] ;;
    2|7) [ -e "$N2_ST/N2_TRAIN_ENDED" ] ;;
    1) [ -e "$N2_ST/N2_TRAIN_ENDED" ] && n2_decided ;;
    *) return 1 ;;
  esac
}

launch() {           # run status slot: MODE, FROM, NEED as run_check left them; the locks are held for a training
  local R=$1 G=${3// /,} id f p
  id=$R.$(now_s).$$.$RANDOM
  if [ "$2" = RETRY ]; then
    mark "${R}_resumed" "$MODE from $FROM on GPUs $G"
    for f in $([ $MODE = train ] && echo "sft_$R.log sft_$R.outer.log") "export_$R.log"; do [ ! -e "$L/$f" ] || mv "$L/$f" "$L/$f.attempt1"; done
    [ ! -e "$CKPT/$R/export" ] || mv "$CKPT/$R/export" "$CKPT/$R/export.attempt1"
    log "RESUME $R: $MODE from $FROM"
  else mark "$R.started" "on GPUs $G"; fi
  echo "$id $(now_s) $NEED $G" > "$ST/$R.stage"
  V96_STAGE=$id setsid bash "$SELF" stage "$R" "$G" "$MODE" "$FROM" >> "$L/sft_$R.outer.log" 2>&1 < /dev/null 9>&- &
  p=$!
  while [ -z "$(stage_pids "$id")" ] && kill -0 "$p" 2>/dev/null; do sleep 1; done
  log "$R: $MODE on GPUs $G, pid $p, stage $id (/home free $(free_gb) GB)"
}
try_launch() {       # sets HALT (0, or the exit code that ends the launches) and CAN (1 = something may still start)
  local R st slot nogpu=0 started; HALT=0; CAN=0; LAST=
  for R in $RUNS; do
    look "$R"; st=$STATUS
    case $st in NEW|RETRY) ;; *) continue ;; esac
    wave_check
    if [ $V = OK ]; then run_check "$R" "$st"; else R=$CAND; fi
    case $V in
      REFUSED) HALT=2; LAST="$R: $WHY"; return ;;
      OVER) LAST="$R: $WHY"; [ "$R" = $CAND ] && { HALT=3; return; }; continue ;;
      WAIT) CAN=1; say "$R: $WHY"; [ "$R" = $CAND ] && return; continue ;;
    esac
    CAN=1
    if [ $MODE = export ]; then launch "$R" "$st" -; continue; fi
    [ $nogpu = 0 ] || continue
    started=0
    for slot in "${SLOTS[@]}"; do
      slot_open "$slot" && v96_gpus_take $slot || continue
      # minutes have passed: everything again, the data last
      if [ ! -e "$ST/STOP" ] && ! x_passed && slot_open "$slot"; then
        wave_check; [ $V != OK ] || run_check "$R" "$st"; [ $V != OK ] || data_check
        if [ $V = OK ] && [ $MODE = train ]; then launch "$R" "$st" "$slot"; started=1
        elif [ $V = REFUSED ]; then HALT=2; LAST="$R: $WHY"; fi
      fi
      v96_gpus_drop
      [ $started$HALT = 00 ] || break
    done
    [ $HALT = 0 ] || return
    [ $started = 1 ] || { nogpu=1; say "$R: waiting for a GPU (${SLOTS[*]})"; }
  done
}
finish() {           # code reason; a first failure that cannot be resumed any more is final
  local R code=$1 done=0 failed=0
  for R in $RUNS; do
    look "$R"
    if [ "$STATUS" = RETRY ] && [ "$code" != 2 ] && [ "$code" != 4 ]; then
      mark "$R.failed" "no resume: ${*:2}"; log "FAIL: $R: no resume: ${*:2} (final)"; STATUS=FAILED
    fi
    case $STATUS in DONE) done=$((done + 1)) ;; FAILED) failed=$((failed + 1)) ;; esac
  done
  if [ "$code" = auto ]; then code=3; [ $done = 0 ] || code=0; [ $failed = 0 ] || code=1; fi
  case $code in 0|1|3) [ -e "$ST/${CAND}_TRAIN_ENDED" ] || mark "${CAND}_TRAIN_ENDED" "exit $code: $done exported, $failed failed. ${*:2}" ;; esac
  log "chain $LC ends with exit $code: $done exported, $failed failed. ${*:2}"
  exit "$code"
}

if [ "${1:-}" = stage ]; then stage_main "${@:2}"; fi
[ $# = 0 ] || refuse "no arguments"
unset V96_STAGE
mkdir -p "$ST" "$L" "$CKPT" "$E/locks"
exec 9>> "$ST/driver.lock"; flock -n 9 || refuse "another driver of this chain runs"
log "chain $LC started (driver pid $$, code $(cat "$S/CODE_COMMIT"), runs: $RUNS)$TAG"
while :; do
  if x_passed; then
    for R in $RUNS; do
      look "$R"; [ "$STATUS" = RUNNING ] || continue
      read -r id _ < "$ST/$R.stage"; log "$R: X is PASSED: stopping stage $id"
      stop_stage "$id" || log "$R: processes of stage $id are still alive: $(stage_pids "$id" | tr '\n' ' ')"
      [ -e "$ST/$R.exported" ] || mark "$R.failed" "stopped: X is PASSED"
    done
    finish 3 "X is PASSED: $CAND is abandoned"
  fi
  [ $CAND = N2 ] || track_gpu0
  HALT=0; CAN=0; LAST=
  if [ -e "$ST/STOP" ]; then HALT=4; LAST="STOP file"; else try_launch; fi
  x_passed && continue
  running=0; open=0
  for R in $RUNS; do look "$R"; case $STATUS in RUNNING) running=1 ;; NEW|RETRY) open=1 ;; esac; done
  if [ $running = 0 ]; then
    [ $open = 1 ] || finish auto "every run has ended"
    [ $HALT = 0 ] || finish $HALT "$LAST"
    # a stage that ended during this pass may change what can start: only a pass that found nothing running ends the chain
    [ $CAN = 1 ] || [ "${IDLE:-0}" = 0 ] || finish auto "nothing more can start: $LAST"
    IDLE=1
  else
    IDLE=0; [ $HALT = 0 ] || say "nothing more is launched: $LAST"
  fi
  sleep 300 9>&-         # the waiting sleep never keeps the driver's lock
done
EOF
} > "$OUT"
bash -n "$OUT"
for k in "D=$DATA" "D_SHA=$D_SHA" "D_ROWS=$D_ROWS"; do [ "$(grep -cE "^${k%%=*}=" "$OUT")" = 1 ] && grep -qxF -- "$k" "$OUT"; done
chmod 0400 "$OUT"
trap - EXIT
echo "generated $OUT"
echo "pin: ${UC}_TRAIN_CHAIN=$(sha256sum "$OUT" | cut -d' ' -f1)  $OUT"
echo "pin: ${UC}_TRAIN_LOG=$W/logs/chain_$LC.log"
echo "arm: nohup setsid bash $OUT > $W/logs/chain_$LC.outer.log 2>&1 < /dev/null &"
