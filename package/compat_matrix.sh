#!/bin/bash
# Compatibility matrix for a (private) HF model repo: fresh download, then harness H/V in each env.
#   package/compat_matrix.sh <hf_repo_or_dir> <gpu_index> [items.jsonl] [dtype bfloat16|float16]
# Writes predictions + logs under /home/prachh/work/mmbu/compat/<name>/ (OUT=<dir> overrides) and prints a summary
# table. An engine-compatibility run selects no checkpoint and no data, so its items need no MSV provenance (eval.msv):
# every runner and scorer below gets --non-selection compat, which reads the default smoke items as they are. A raw MSV
# name is still read only as its filtered copy, and one without that copy stops the script before any environment runs.
set -u
cd "$(dirname "$0")/.."
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1    # no vLLM usage statistics (stats.vllm.ai); see envs/train/env.sh
MODEL=$1; GPU=$2; ITEMS=${3:-/home/prachh/work/mmbu/scratch/harness_smoke/items.jsonl}; DTYPE=${4:-bfloat16}
NAME=$(basename "$MODEL")_$DTYPE
OUT=${OUT:-/home/prachh/work/mmbu/compat/$NAME}
export HF_TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token 2>/dev/null)}"
export HF_HOME=/home/prachh/work/mmbu/cache/fresh_hf_$NAME      # fresh cache = clean-machine download
export TMPDIR=/home/prachh/work/tmp
unset VIRTUAL_ENV
NS="--non-selection compat"                    # eval.msv: a compat use, never for selection
uv run --no-sync python -m eval.msv resolve $NS "$ITEMS" > /dev/null \
  || { echo "REFUSED: $ITEMS (eval.msv; see above); nothing run"; exit 1; }
mkdir -p "$OUT"
run() {  # env variant suffix extra-args...
  local env=$1 variant=$2 suffix=$3; shift 3
  local tag=${env}_${variant}${suffix}
  local mod=eval.harness_replica.run_vllm; [ "$variant" = H ] && mod=eval.harness_replica.run_hf
  local envsh=""; [ -f "envs/$env/env.sh" ] && envsh="source envs/$env/env.sh &&"
  bash -c "$envsh CUDA_VISIBLE_DEVICES=$GPU HF_HOME=$HF_HOME HF_TOKEN=$HF_TOKEN timeout 2400 uv run --project envs/$env --no-sync python -m $mod --model $MODEL --items $ITEMS --out $OUT/preds_$tag.jsonl --dtype $DTYPE $NS $*" > "$OUT/$tag.log" 2>&1
  local rc=$?
  if [ -f "$OUT/preds_$tag.jsonl" ]; then
    local s=$(uv run --no-sync python -m eval.harness_replica.score --items "$ITEMS" --preds "$OUT/preds_$tag.jsonl" $NS | uv run --no-sync python -c "import sys,json; d=json.load(sys.stdin); print(f\"parse={d['parse_rate']:.3f} trunc={d['truncation_rate']:.3f} grader={d['grader_directed_outputs']}\")")
    printf "%-22s %-2s %-10s rc=%-3s %s\n" "$env" "$variant" "$suffix" "$rc" "$s"
  else
    printf "%-22s %-2s %-10s rc=%-3s FAILED (see %s)\n" "$env" "$variant" "$suffix" "$rc" "$OUT/$tag.log"
  fi
}
echo "compat matrix for $MODEL ($DTYPE) on GPU $GPU"
if [ -n "${ONLY:-}" ]; then   # e.g. ONLY=compat-vllm030 to rerun one environment
  for e in $ONLY; do case $e in compat-vllm*) run $e V "" --gpu-mem 0.6; run $e V _gdnauto --gpu-mem 0.6 --gdn-prefill-backend auto;; *) run $e H "" --max-new-tokens 1024;; esac; done
  exit 0
fi
run train H "" --max-new-tokens 1024
run train V "" --gpu-mem 0.6
run compat-hf52 H "" --max-new-tokens 1024
run compat-hf518 H "" --max-new-tokens 1024
run compat-vllm017 V "" --gpu-mem 0.6
run compat-vllm030 V "" --gpu-mem 0.6
run compat-vllm030 V _gdnauto --gpu-mem 0.6 --gdn-prefill-backend auto
