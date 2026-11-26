#!/bin/bash
# GRPO with deterministic rewards (feat-022; MMBU_PLAN.md WS4). Usage:
#   train/grpo.sh <model_dir_or_id> <cuda_devices> <rl.jsonl> <run_name> [max_steps] [lr]
# G=8, temperature 1.0, beta 0 (no KL), sequence-level importance sampling, colocated vLLM (sleeps during the
# optimizer step), rewards from train/grpo_plugin.py (never the LLM judge). The multimodal processor cache is off:
# with sleep mode the engine drops its image cache while the processor-side cache still claims the item, and
# vLLM 0.19 then asserts 'Expected a cached item for mm_hash' (GRPO pilot crash at step 58, 2026-10-18).
set -eo pipefail
cd "$(dirname "$0")/.."
MODEL=$1; DEVICES=$2; DATA=$3; RUN=$4; MAX_STEPS=${5:-200}; LR=${6:-1e-6}
NPROC=$(echo "$DEVICES" | tr ',' '\n' | wc -l)
OUT=/home/prachh/work/mmbu/ckpt/$RUN
LOG=/home/prachh/work/mmbu/logs/grpo_$RUN.log
mkdir -p "$OUT" "$(dirname "$LOG")"
source envs/train/env.sh
# Cap per-process BLAS/OpenMP threads (callers may override): data-map workers x default 192 threads oversubscribed the
# node (load ~560, 150x slower preprocessing) on 2026-11-26.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4} NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-4}
# NumPy madvises transparent huge pages for large arrays; with THP defrag 'madvise' that forces synchronous memory
# compaction, which stalled the whole node (memory PSI 'full' 50-60%) on 2026-11-26.
export NUMPY_MADVISE_HUGEPAGE=${NUMPY_MADVISE_HUGEPAGE:-0}
uv run --project envs/train --no-sync python -c "
from data_engine.guard import assert_not_quarantined; assert_not_quarantined('$DATA')"
CUDA_VISIBLE_DEVICES=$DEVICES NPROC_PER_NODE=$NPROC IMAGE_MIN_TOKEN_NUM=64 IMAGE_MAX_TOKEN_NUM=16384 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run --project envs/train --no-sync swift rlhf --rlhf_type grpo \
  --model "$MODEL" --model_type "${MODEL_TYPE:-qwen3_5}" --template "${TEMPLATE:-qwen3_5}" --tuner_type full --torch_dtype bfloat16 \
  --external_plugins train/grpo_plugin.py --reward_funcs mmbu \
  --dataset "$DATA" --split_dataset_ratio 0 \
  --use_vllm true --vllm_mode colocate --vllm_gpu_memory_utilization 0.35 --vllm_max_model_len 8192 --sleep_level 1 \
  --vllm_mm_processor_cache_gb 0 \
  --num_generations 8 --max_completion_length 768 --temperature 1.0 --beta 0.0 --importance_sampling_level sequence \
  --learning_rate "$LR" --per_device_train_batch_size 8 --gradient_accumulation_steps 1 --max_steps "$MAX_STEPS" \
  --deepspeed zero2 --gradient_checkpointing true --attn_impl flash_attn \
  --norm_bbox none --add_non_thinking_prefix true \
  --logging_steps 1 --log_completions true --save_strategy steps --save_steps 100 --save_total_limit 1 \
  --report_to none --dataset_num_proc 8 --dataloader_num_workers 4 --seed 42 \
  --output_dir "$OUT" "${@:7}" 2>&1 | tee "$LOG"
