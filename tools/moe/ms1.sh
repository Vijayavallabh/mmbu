#!/bin/bash
# tools/moe/ms1.sh: the MS1 checks of the X_P build (docs/overhaul_addendum_moe_2026-12-20.md section 4; any failure
# drops X_P). GPUs 3-6 only; no evaluation-set statistic is read.
#   tools/moe/ms1.sh <gpus: a subset of 3,4,5,6> <X_U export dir> <pruned dir> <work dir of calibrate.sh>
# 1. static (CPU, Env A): census (11,939,550,576 total / 3,886,486,896 active untrimmed for K = 72, routed [72, ...],
#    router [72, 2048], no mtp.*), config, byte equality with the X_U export, real-layer slice equivalence (first and
#    last layer, FP32 and BF16), sibling files
# 2. hf (CPU, Env A): transformers 5.16.1 loads with no missing, unexpected or mismatched keys (about 24 GB of RAM)
# 3. vllm (the first GPU, vLLM 0.32.0 = envs/compat-vllm032 of the main checkout): TP 1, trust_remote_code false,
#    greedy replies on the 20 MS1 training rows of rows.json must parse; the log is kept for the MoE kernel line
# 4. smoke (every GPU given, ZeRO-3): train/sft.sh for 20 steps on <work>/smoke.jsonl with the heal's trainable set
#    (TRAINABLE=moe_heal when train/trainable_args.sh has it, else mlp_gate_up with the heal regex),
#    --router_aux_loss_coef 0.001 and --save_strategy no (no checkpoint is written)
# 5. report: <work>/ms1/ms1_report.json; exit 0 = MS1 passed, 1 = failed.
# Steps 3-4 are skipped when 1 or 2 failed (MS1 has failed then). The GPU checks are those of calibrate.sh; as the
# smoke is a 20-step training run, ms1.sh holds the MoE training lock throughout (E10(i): one MoE training job at a
# time) and refuses to start (exit 2, nothing written) while a chain holds it. VLLM_ENV must be the vLLM 0.32.0 env: the report records the versions, and the MoE gate
# refuses an MS1 report not run with transformers 5.16.1 and vLLM 0.32.0 at TP 1.
# Guards (both scripts; V3's review): GPUs 3-6 only, each carrying the MoE route's reservation (tools/moe/gpu_reserve.py,
# --mmbu-moe-reservation, started by tools/moe/gpus36.sh take) and no other compute process, so the user's harvest loop
# cannot restart its server under us and nothing runs next to a training run; eval_moe/locks/gpu<g>.lock of each GPU
# held for the whole run (score_moe.sh takes the same locks); never after Wed 2026-12-23 18:00 CET (U3's latest
# release); the work directory under /home/prachh/work/mmbu/eval_moe/ (checked before anything is written).
set -uo pipefail
umask 077
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT" || exit 2
if [ $# -ne 4 ]; then sed -n '2,/^set -uo pipefail/p' "$0" | sed '$d'; exit 2; fi
GPUS=$1; SOURCE=$2; PRUNED=$3; WORK=$4
VLLM_ENV=${VLLM_ENV:-/home/prachh/v/mmbu/envs/compat-vllm032}     # vLLM 0.32.0, the organizers' runner version
MIN_FREE_MIB=${MIN_FREE_MIB:-76000}
IFS=, read -ra G <<< "$GPUS"
[ "${#G[@]}" -ge 1 ] || { echo "refused: no GPU given"; exit 2; }
for g in "${G[@]}"; do case "$g" in 3|4|5|6) ;; *) echo "refused: GPU '$g' (only 3, 4, 5, 6)"; exit 2 ;; esac; done
[ "$(printf '%s\n' "${G[@]}" | sort -u | wc -l)" -eq "${#G[@]}" ] || { echo "refused: a GPU is listed twice"; exit 2; }
LATEST_RELEASE=$(date -d 2026-12-23T18:00:00+01:00 +%s)        # U3: GPUs 3-6 back by Wed Dec 23 18:00 CET
[ "$(date +%s)" -lt "$LATEST_RELEASE" ] || { echo "refused: past Wed 2026-12-23 18:00 CET (U3's latest release of GPUs 3-6)"; exit 2; }
case $(readlink -m "$WORK") in
  /home/prachh/work/mmbu/eval_moe/?*) ;;
  *) echo "refused: work dir $WORK must be under /home/prachh/work/mmbu/eval_moe/ (MoE outputs; never eval/ or eval_v95/)"; exit 2 ;;
esac
GLK=/home/prachh/work/mmbu/eval_moe/locks
mkdir -p "$GLK" || exit 2
for g in "${G[@]}"; do      # held until this script exits (score_moe.sh and probe-style blocks take the same locks)
  exec {lfd}>>"$GLK/gpu$g.lock"
  flock -n "$lfd" || { echo "refused: GPU $g is held by another MoE block ($GLK/gpu$g.lock)"; exit 2; }
done
# the smoke is a training run: hold the MoE training lock for the whole MS1 run (E10(i)), or refuse before anything is
# written (a refusal is no MS1 result: rerun when the chain is done; a smoke that could not run would fail MS1)
exec {mlk}>>/home/prachh/work/mmbu/scratch/coordinator/moe/MOE_TRAINING.lock
flock -n "$mlk" || { echo "refused: an MoE training chain holds the MoE training lock (E10(i)); rerun ms1.sh when it is free"; exit 2; }
OUT="$WORK/ms1"
mkdir -p "$OUT" || exit 2
LOG="$OUT/ms1.log"
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
for f in "$WORK/rows.json" "$WORK/smoke.jsonl" "$WORK/keep_experts.json"; do
  [ -f "$f" ] || { log "refused: $f missing (run tools/moe/calibrate.sh first)"; exit 2; }
done

gpu_check() {  # every GPU of G: our reservation and no other compute process, at least MIN_FREE_MIB free
  local g uuid u pid cmd free seen
  for g in "${G[@]}"; do
    uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g="$g" '$1==g {print $2}')
    [ -n "$uuid" ] || { log "refused: GPU $g not found"; return 1; }
    seen=0
    while IFS=', ' read -r u pid; do
      [ "$u" = "$uuid" ] || continue
      cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)
      case "$cmd" in *--mmbu-moe-reservation*) seen=1 ;; *) log "refused: GPU $g runs pid $pid (${cmd:-unreadable})"; return 1 ;; esac
    done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader)
    [ "$seen" = 1 ] || { log "refused: GPU $g does not carry the MoE route's reservation (tools/moe/gpus36.sh take first)"; return 1; }
    free=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v g="$g" '$1==g {print $2}')
    [ "${free:-0}" -ge "$MIN_FREE_MIB" ] || { log "refused: GPU $g has ${free:-?} MiB free (< $MIN_FREE_MIB)"; return 1; }
  done
}

export TMPDIR=/home/prachh/work/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export NUMPY_MADVISE_HUGEPAGE=0
unset VIRTUAL_ENV
PY=(uv run --project envs/train --no-sync python -m tools.moe.prune_experts)
cpu() { ( source envs/train/env.sh; CUDA_VISIBLE_DEVICES= "${PY[@]}" "$@" ) 2>&1 | tee -a "$LOG"; return "${PIPESTATUS[0]}"; }

log "ms1.sh start: GPUs $GPUS, source $SOURCE, pruned $PRUNED, work $WORK, code $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null)"
cpu ms1 --part static --source "$SOURCE" --pruned "$PRUNED" --keep "$WORK/keep_experts.json" --out "$OUT"; st=$?
cpu ms1 --part hf --pruned "$PRUNED" --out "$OUT"; hf=$?
RUN="ms1smoke_$(basename "$PRUNED")"
if [ $st -eq 0 ] && [ $hf -eq 0 ]; then
  if gpu_check; then
    log "vllm: GPU ${G[0]}, env $VLLM_ENV (log $OUT/vllm.log)"
    ( # shellcheck disable=SC1091
      source "$VLLM_ENV/env.sh"
      CUDA_VISIBLE_DEVICES=${G[0]} uv run --project "$VLLM_ENV" --no-sync python -m tools.moe.prune_experts ms1 \
        --part vllm --pruned "$PRUNED" --work "$WORK" --out "$OUT" ) > "$OUT/vllm.log" 2>&1
    log "vllm exit $? ($(grep -o 'Using [A-Za-z_]* Unquantized MoE backend' "$OUT/vllm.log" | tail -1))"
    if grep -q 'moe_heal)' train/trainable_args.sh; then TR=${SMOKE_TRAINABLE:-moe_heal}; EXTRA=()
    else
      TR=${SMOKE_TRAINABLE:-mlp_gate_up}
      EXTRA=(--trainable_parameters_regex '^model\.language_model\.layers\.[0-9]+\.mlp\.(experts\.gate_up_proj|gate\.weight|shared_expert\.(gate_proj|up_proj)\.weight)$')
    fi
    gpu_check && {
      log "smoke: TRAINABLE=$TR, 20 steps on GPUs $GPUS, run $RUN (log /home/prachh/work/mmbu/logs/sft_$RUN.log)"
      # one CPU thread per library: the pruned model stores experts per expert, transformers stacks them on load with
      # OpenMP threads, and the forked datasets.map workers then deadlock in the image processor (diagnosed 2026-12-20)
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      MODEL_TYPE=qwen3_5_moe TRAINABLE=$TR SEED=42 DATA_SEED=42 SAVE_STEPS=1000 \
        train/sft.sh "$PRUNED" "$GPUS" "$WORK/smoke.jsonl" "$RUN" 1 1e-5 zero3 20 "${EXTRA[@]}" \
        --router_aux_loss_coef 0.001 --save_strategy no > "$OUT/smoke.outer.log" 2>&1
      log "smoke exit $?"
    }
  fi
else
  log "static or hf failed: MS1 has failed; the GPU parts are skipped"
fi
cpu ms1 --part report --out "$OUT" --vllm-log "$OUT/vllm.log" --smoke-run "/home/prachh/work/mmbu/ckpt/$RUN"; rc=$?
log "MS1 $([ $rc -eq 0 ] && echo PASSED || echo FAILED): $OUT/ms1_report.json; GPUs $GPUS are free again"
exit $rc
