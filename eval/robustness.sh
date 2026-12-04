#!/bin/bash
# Harness-robustness matrix (feat-028): one exported checkpoint under prompt / decoding variants of harness V, to find
# format failures (parse, truncation) and accuracy drops before the official harness is known. Usage:
#   eval/robustness.sh <run_name> <gpu> <items.jsonl> <tag> [variant ...]
# Variants (default: all): nosys (no system prompt), json_ra (rationale_answer JSON), json_far_nosys
# (final_answer_rationale JSON, no system prompt), json_ar (answer_reasoning JSON), think (enable_thinking=true),
# cap1024 (max_new_tokens 1024). Outputs: /home/prachh/work/mmbu/eval/<run>/<tag>_<variant>/ with preds.jsonl,
# score.json, judge_requests.jsonl, verdicts.jsonl. Compare with the baseline (tags + system, 2048 tokens) via
#   uv run python -m eval.pilot_report --items <items> --run base=<preds>,<verdicts> --run nosys=... ...
# MSV items are read only as their filtered file (eval.msv); a set without one stops the script before any variant runs.
set -eo pipefail
cd "$(dirname "$0")/.."
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1    # no vLLM usage statistics (stats.vllm.ai); see envs/train/env.sh
RUN=$1; GPU=$2; ITEMS=$3; TAG=$4; shift 4
uv run python -m eval.msv resolve "$ITEMS" > /dev/null
VARIANTS=${*:-nosys json_ra json_far_nosys json_ar think cap1024}
CK=/home/prachh/work/mmbu/ckpt/$RUN/export
source envs/train/env.sh
for V in $VARIANTS; do
  case $V in
    nosys) ARGS=(--no-system) ;;
    json_ra) ARGS=(--container rationale_answer) ;;
    json_far_nosys) ARGS=(--container final_answer_rationale --no-system) ;;
    json_ar) ARGS=(--container answer_reasoning) ;;
    think) ARGS=(--enable-thinking true) ;;
    cap1024) ARGS=(--max-tokens 1024) ;;
    *) echo "unknown variant $V" >&2; exit 1 ;;
  esac
  OUT=/home/prachh/work/mmbu/eval/$RUN/${TAG}_$V
  mkdir -p "$OUT"
  [ -f "$OUT/preds.jsonl" ] || CUDA_VISIBLE_DEVICES=$GPU uv run --project envs/train --no-sync python -m eval.harness_replica.run_vllm \
    --model "$CK" --items "$ITEMS" --out "$OUT/preds.jsonl" "${ARGS[@]}"
  uv run python -m eval.harness_replica.score --items "$ITEMS" --preds "$OUT/preds.jsonl" \
    --judge-out "$OUT/judge_requests.jsonl" > "$OUT/score.json"
  [ -f "$OUT/verdicts.jsonl" ] || CUDA_VISIBLE_DEVICES=$GPU uv run --project envs/train --no-sync python -m eval.judge.run_local_judge \
    --requests "$OUT/judge_requests.jsonl" --out "$OUT/verdicts.jsonl"
  echo "done: $OUT"
done
