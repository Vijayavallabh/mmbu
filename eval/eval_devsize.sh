#!/bin/bash
# Dev-size MSV gate (eval/devsize.py has the why and the caveats): official-protocol Pass 1 of one export on the
# low-resolution copies of OUR MSV items (default set v1cu_f2: v1cu items_f_f2 at 299 and 224 px longest side; the
# public-dev image-size design statistic has median 512 and 25th percentile 299 px), strict scoring with the local judge
# for prompts never judged before, and a report against the original size (and against DEVSIZE_VS if set).
# Filtered items only (eval.msv): plan refuses a set that was not built from an unchanged filtered MSV file.
#   1. eval.devsize plan lists the missing Pass-1 jobs: every <set>_<px> item file, plus the original-size items when
#      the run has no original-size predictions yet (v1cu_f2 reuses eval/eval_official.sh's official_v1cu_f, so run
#      this script after that one); eval.harness_replica.run_official runs them; finished predictions are skipped on
#      re-runs.
#   2. eval.devsize score (strict) -> pending prompts -> eval.judge.run_local_judge -> eval.devsize score again.
# OUR MSV items only: this script never touches the public dev set (no sanity step).
# Usage: eval/eval_devsize.sh <run> <gpu> [gpu_mem]
#   gpu_mem  vLLM memory share for the policy model (default 0.85; e.g. 0.25 next to a training job)
#   env      DEVSIZE_SETS (default "v1cu_f2"; build other sets first with python -m eval.devsize build),
#            DEVSIZE_PX (default "299 224"), DEVSIZE_MODEL (default /home/prachh/work/mmbu/ckpt/<run>/export),
#            DEVSIZE_VS (another run for paired comparisons; it needs its own dev-size predictions),
#            DEVSIZE_JUDGE_GPU_MEM (default 0.85; the FP8 judge needs >= 55% of the GPU free, otherwise its prompts stay
#            pending, count as wrong, and a later re-run judges them)
# Outputs: /home/prachh/work/mmbu/eval/<run>/devsize/ (<set>_<px>/preds.jsonl + items.sha256, judge/, pending.jsonl,
# report[_vs_<run>].{json,txt}); log /home/prachh/work/mmbu/logs/eval_devsize_<run>.log.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1    # no vLLM usage statistics (stats.vllm.ai); see envs/train/env.sh
R=$1; G=$2; GM=${3:-0.85}
[ -n "$R" ] && [ -n "$G" ] || { echo "usage: eval/eval_devsize.sh <run> <gpu> [gpu_mem]"; exit 2; }
MODEL=${DEVSIZE_MODEL:-/home/prachh/work/mmbu/ckpt/$R/export}
SETS=${DEVSIZE_SETS:-v1cu_f2}; PX=${DEVSIZE_PX:-299 224}; JGM=${DEVSIZE_JUDGE_GPU_MEM:-0.85}
VS=(); [ -n "$DEVSIZE_VS" ] && VS=(--vs "$DEVSIZE_VS")
source envs/train/env.sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
  NUMPY_MADVISE_HUGEPAGE=0
D=/home/prachh/work/mmbu/eval/$R/devsize; L=/home/prachh/work/mmbu/logs/eval_devsize_$R.log
J=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-35B-A3B-FP8/snapshots/* | head -1)
gpu() { CUDA_VISIBLE_DEVICES=$G uv run --project envs/train --no-sync python -m "$@" < /dev/null; }
cpu() { CUDA_VISIBLE_DEVICES="" uv run --project envs/train --no-sync python -m "$@" < /dev/null; }
log() { echo "$(date -Is) $*" | tee -a "$L"; }
FAILS=0
fail() { log "FAILED $*"; FAILS=$((FAILS + 1)); }
mkdir -p "$D/judge" "$(dirname "$L")"
log "start $R on GPU $G (gpu_mem $GM; sets $SETS; px $PX; model $MODEL;" \
    "GPU memory $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader -i "$G"))"
# SETS and PX are word lists: unquoted on purpose
cpu eval.devsize plan --run "$R" --sets $SETS --px $PX > "$D/plan.tsv" 2>> "$L" \
  || { log "FAILED plan (are the sets built? python -m eval.devsize build --sets ...)"; exit 1; }
mapfile -t JOBS < "$D/plan.tsv"
if [ "${#JOBS[@]}" -gt 0 ] && [ ! -d "$MODEL" ]; then log "FAILED: no model at $MODEL"; exit 1; fi
for JOB in "${JOBS[@]}"; do
  ITEMS=${JOB%%$'\t'*}; OUT=${JOB#*$'\t'}
  mkdir -p "$(dirname "$OUT")"
  log "pass 1: $ITEMS -> $OUT"
  if gpu eval.harness_replica.run_official --model "$MODEL" --items "$ITEMS" --out "$OUT.part" --gpu-mem "$GM" \
       >> "$L" 2>&1; then
    sha256sum "$ITEMS" | cut -d' ' -f1 > "$(dirname "$OUT")/items.sha256" && mv "$OUT.part" "$OUT"
  else
    fail "run_official on $ITEMS"; rm -f "$OUT.part"
  fi
done
if ! cpu eval.devsize score --run "$R" --sets $SETS --px $PX "${VS[@]}" > "$D/score_pass_a.txt" 2>> "$L"; then
  fail "score (pass a)"                                 # its pending.jsonl may be stale: judge nothing
elif [ -s "$D/pending.jsonl" ]; then
  N=judge_$(date +%Y%m%d_%H%M%S)
  cp "$D/pending.jsonl" "$D/judge/${N}_requests.jsonl"
  if gpu eval.judge.run_local_judge --model "$J" --requests "$D/judge/${N}_requests.jsonl" \
       --out "$D/judge/${N}_verdicts.jsonl" --gpu-mem "$JGM" >> "$L" 2>&1; then
    log "judged $(wc -l < "$D/judge/${N}_requests.jsonl") prompts ($N)"
  else
    fail "judge: its prompts stay pending (counted wrong); re-run this script with >= 55% of a GPU free"
    rm -f "$D/judge/${N}_requests.jsonl" "$D/judge/${N}_verdicts.jsonl"
  fi
fi
cpu eval.devsize score --run "$R" --sets $SETS --px $PX "${VS[@]}" > /dev/null 2>> "$L" || { fail "score"; exit 1; }
log "EVAL-DEVSIZE-DONE $R ($FAILS failed steps): $D/report${DEVSIZE_VS:+_vs_$DEVSIZE_VS}.txt"
[ "$FAILS" -eq 0 ]
