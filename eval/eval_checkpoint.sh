#!/bin/bash
# Evaluate one SFT run on MSV items (feat-018/019): export its latest checkpoint (FP32 masters from the ZeRO state),
# run harness V (vLLM), score, and judge the label answers with the local v3 judge. Usage:
#   eval/eval_checkpoint.sh <run_name> <gpu> [items.jsonl] [instruct sibling for tokenizer/template files] [tag]
# Outputs under /home/prachh/work/mmbu/eval/<run_name>/[<tag>/]: preds.jsonl, score.json, judge_requests.jsonl,
# verdicts.jsonl (give each item set its own tag, e.g. 'unseen').
# Compare runs with: uv run python -m eval.pilot_report --items <items> --run a=<preds>,<verdicts> --run b=...
# MSV items are read only as their filtered file (eval.msv; default v1cu items_f_f2); a set without one stops the script
# before the export.
set -eo pipefail
cd "$(dirname "$0")/.."
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1    # no vLLM usage statistics (stats.vllm.ai); see envs/train/env.sh
RUN=$1; GPU=$2; ITEMS=${3:-/home/prachh/work/mmbu/msv/v1cu/items_f_f2.jsonl}; SIBLING=${4:-Qwen/Qwen3.5-2B}
CK=/home/prachh/work/mmbu/ckpt/$RUN
OUT=/home/prachh/work/mmbu/eval/$RUN${5:+/$5}
uv run python -m eval.msv resolve "$ITEMS" > /dev/null
mkdir -p "$OUT"
if [ ! -d "$CK/export" ]; then
  LAST=$(ls -d "$CK"/v*/checkpoint-* | sort -V | tail -1)
  uv run python -m package.export --checkpoint "$LAST" --out "$CK/export" --sibling "$SIBLING" --track 3
fi
source envs/train/env.sh
[ -f "$OUT/preds.jsonl" ] || CUDA_VISIBLE_DEVICES=$GPU uv run --project envs/train --no-sync python -m eval.harness_replica.run_vllm \
  --model "$CK/export" --items "$ITEMS" --out "$OUT/preds.jsonl"
uv run python -m eval.harness_replica.score --items "$ITEMS" --preds "$OUT/preds.jsonl" \
  --judge-out "$OUT/judge_requests.jsonl" > "$OUT/score.json"
[ -f "$OUT/verdicts.jsonl" ] || CUDA_VISIBLE_DEVICES=$GPU uv run --project envs/train --no-sync python -m eval.judge.run_local_judge \
  --requests "$OUT/judge_requests.jsonl" --out "$OUT/verdicts.jsonl"
echo "done: $OUT"
