#!/bin/bash
# Packed full-FT throughput benchmark (feat-006). Usage:
#   train/bench_throughput.sh <hf_model_id> <cuda_devices e.g. 2,3,4,5> [max_steps] [zero2|zero3] [grad_ckpt true|false]
set -e
cd "$(dirname "$0")/.."
MODEL=$1; DEVICES=$2; STEPS=${3:-40}; ZERO=${4:-zero2}; GC=${5:-true}
NPROC=$(echo "$DEVICES" | tr ',' '\n' | wc -l)
TAG=$(basename "$MODEL")_${NPROC}gpu_${ZERO}_gc${GC}
OUT=/home/prachh/work/mmbu/ckpt/bench/$TAG
LOG=/home/prachh/work/mmbu/logs/bench_$TAG.log
mkdir -p "$OUT" "$(dirname "$LOG")"
source envs/train/env.sh
uv run --project envs/train --no-sync python -c "from data_engine.guard import assert_allowed_hf_repo; assert_allowed_hf_repo('$MODEL', purpose='train')"
CUDA_VISIBLE_DEVICES=$DEVICES NPROC_PER_NODE=$NPROC IMAGE_MIN_TOKEN_NUM=64 IMAGE_MAX_TOKEN_NUM=16384 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run --project envs/train --no-sync swift sft \
  --model "$MODEL" --use_hf true --tuner_type full --torch_dtype bfloat16 \
  --dataset /home/prachh/work/mmbu/cache/bench/bench.jsonl \
  --packing true --padding_free true --max_length 16384 --attn_impl flash_attn --use_liger_kernel true \
  --deepspeed "$ZERO" --gradient_checkpointing "$GC" \
  --freeze_vit false --freeze_aligner false --vit_lr 2e-6 --aligner_lr 1e-5 --learning_rate 1e-5 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --max_steps "$STEPS" --logging_steps 5 \
  --save_strategy no --report_to none --dataset_num_proc 16 --dataloader_num_workers 8 \
  --add_non_thinking_prefix true --output_dir "$OUT" 2>&1 | tee "$LOG"
