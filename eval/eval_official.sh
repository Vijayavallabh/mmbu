#!/bin/bash
# Official-protocol evaluation of one export (Submission Guide "Inference settings" + "Output parsing"):
#   1. MSV proxy items: v1cu items_f (Pass 1 JSON prompt + official Pass 2) and MSV-OOD, via run_official, always as
#      their FILTERED files (eval.msv: <stem>_f2.jsonl, reference-hit items and their groups removed; compliance.md §1
#      forbids selecting on denylisted benchmarks); a missing filtered file stops the script before any GPU work;
#   2. strict scoring (official_parse) with the local judge for prompts not judged before (strict_rescore twice);
#   3. public-dev scoring for checkpoint/data selection (compliance.md §2 (e)): infer, judge, judge-meta, score;
#      only aggregates leave the quarantine (logs/dev_scores/<run>.json).
# Usage: eval/eval_official.sh <run> <gpu> [model_dir]     (model_dir defaults to ckpt/<run>/export)
set -o pipefail
cd "$(dirname "$0")/.."
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1    # no vLLM usage statistics (stats.vllm.ai); see envs/train/env.sh
R=$1; G=$2; MODEL=${3:-/home/prachh/work/mmbu/ckpt/$R/export}
[ -n "$R" ] && [ -n "$G" ] || { echo "usage: eval/eval_official.sh <run> <gpu> [model_dir]"; exit 2; }
source envs/train/env.sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0
E=/home/prachh/work/mmbu/eval; M=/home/prachh/work/mmbu/msv; L=/home/prachh/work/mmbu/logs/eval_official_$R.log
J=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-35B-A3B-FP8/snapshots/* | head -1)
gpu() { CUDA_VISIBLE_DEVICES=$G uv run --project envs/train --no-sync python -m "$@"; }
cpu() { CUDA_VISIBLE_DEVICES="" uv run --project envs/train --no-sync python -m "$@"; }
log() { echo "$(date -Is) $*" >> "$L"; }
mkdir -p "$E/$R"/{official_v1cu_f,official_v1cu_meta,official_ood_v1,official_ood_meta,strict}
log "start $R on GPU $G ($MODEL)"
P1=$M/v1cu/items_f_f2.jsonl; P2=$M/v1cu/metadata_items_f2.jsonl
O1=$M/ood_v1/items_f2.jsonl; O2=$M/ood_v1/metadata_items_f2.jsonl
cpu eval.msv resolve "$P1" "$P2" "$O1" "$O2" >> "$L" 2>&1 \
  || { log "REFUSED: an MSV set without its filtered file (eval.msv; see $L); nothing evaluated"; exit 1; }
[ -s "$E/$R/official_v1cu_f/preds.jsonl" ] || gpu eval.harness_replica.run_official --model "$MODEL" \
  --items "$P1" --out "$E/$R/official_v1cu_f/preds.jsonl" \
  --meta-items "$P2" --meta-out "$E/$R/official_v1cu_meta/preds.jsonl" >> "$L" 2>&1 || log "FAILED msv v1cu"
[ -s "$E/$R/official_ood_v1/preds.jsonl" ] || gpu eval.harness_replica.run_official --model "$MODEL" \
  --items "$O1" --out "$E/$R/official_ood_v1/preds.jsonl" \
  --meta-items "$O2" --meta-out "$E/$R/official_ood_meta/preds.jsonl" >> "$L" 2>&1 || log "FAILED msv ood"
S=$E/$R/strict
cpu eval.strict_rescore --models "$R" --out "$S/pass_a.json" --pending "$S/pending.jsonl" > "$S/pass_a.txt" 2>&1 || log "FAILED strict pass a"
EXTRA=()
if [ -s "$S/pending.jsonl" ]; then
  gpu eval.judge.run_local_judge --model "$J" --requests "$S/pending.jsonl" --out "$S/verdicts.jsonl" >> "$L" 2>&1 || log "FAILED judge"
  [ -s "$S/verdicts.jsonl" ] && EXTRA=(--extra-verdicts "$S/pending.jsonl,$S/verdicts.jsonl")
fi
cpu eval.strict_rescore --models "$R" --out "$S/report.json" --pending "$S/pending_left.jsonl" "${EXTRA[@]}" > "$S/report.txt" 2>&1 || log "FAILED strict report"
log "msv strict done: $S/report.txt"
gpu eval.harness_replica.sanity.dev_score infer --model "$MODEL" --run "$R" >> "$L" 2>&1 || log "FAILED dev infer"
gpu eval.harness_replica.sanity.dev_score judge --run "$R" --model "$J" >> "$L" 2>&1 || log "FAILED dev judge"
gpu eval.harness_replica.sanity.dev_score judge-meta --run "$R" --model "$J" >> "$L" 2>&1 || log "FAILED dev judge-meta"
cpu eval.harness_replica.sanity.dev_score score --run "$R" >> "$L" 2>&1 || log "FAILED dev score"
log "EVAL-OFFICIAL-DONE $R"
