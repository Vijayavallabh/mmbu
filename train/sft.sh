#!/bin/bash
# Full-parameter SFT with ms-swift (feat-018/019; MMBU_PLAN.md WS4). Usage:
#   train/sft.sh <hf_model_id> <cuda_devices e.g. 0,1,2,5> <train.jsonl> <run_name> [epochs] [llm_lr] [zero2|zero3] [max_steps]
# MODEL_TYPE (optional env, e.g. qwen3_5) is passed as --model_type, needed when MODEL is a local export directory.
# TRAINABLE (optional env, train/trainable_args.sh): all (default, the recipe below) or mlp_gate_up (only the language
# model's MLP gate_proj/up_proj weights train; strategy update 2026-12-04 rows A2(a)/A4).
# SEED sets --seed; DATA_SEED sets --data_seed (default 42), which alone decides the shuffle and batch order: runs that
# change only SEED see identical batches (progress.md 2026-12-01), so a replicate with a different data order needs DATA_SEED.
# Settings: packing 16k + padding_free, ViT unfrozen (vit_lr 2e-6, aligner 1e-5), cosine with 3% warmup,
# IMAGE_MIN/MAX_TOKEN_NUM matched to the shipped processor, norm_bbox none (our boxes are plain pixel text),
# non-thinking prefix on (empty think block in the labels, as the shipped template renders it), checkpoints
# about hourly with only the latest kept (resumable via --resume_from_checkpoint). After training, the FP32 masters
# of the linear-attention tensors are extracted from the final ZeRO checkpoint (package/fp32_from_zero.py; frozen ones,
# e.g. under TRAINABLE=mlp_gate_up, keep the base model's FP32 values).
set -eo pipefail
cd "$(dirname "$0")/.."
source train/trainable_args.sh
MODEL=$1; DEVICES=$2; DATA=$3; RUN=$4; EPOCHS=${5:-2}; LR=${6:-1e-5}; ZERO=${7:-zero2}; MAX_STEPS=${8:--1}
NPROC=$(echo "$DEVICES" | tr ',' '\n' | wc -l)
OUT=/home/prachh/work/mmbu/ckpt/$RUN
LOG=/home/prachh/work/mmbu/logs/sft_$RUN.log
SAVE_STEPS=${SAVE_STEPS:-1000}
mkdir -p "$OUT" "$(dirname "$LOG")"
source envs/train/env.sh
echo "TRAINABLE=${TRAINABLE:-all}: ${TRAINABLE_ARGS[*]}"
# Cap per-process BLAS/OpenMP threads (callers may override): data-map workers x default 192 threads oversubscribed the
# node (load ~560, 150x slower preprocessing) on 2026-11-26.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4} NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-4}
# NumPy madvises transparent huge pages for large arrays; with THP defrag 'madvise' that forces synchronous memory
# compaction, which stalled the whole node (memory PSI 'full' 50-60%) on 2026-11-26.
export NUMPY_MADVISE_HUGEPAGE=${NUMPY_MADVISE_HUGEPAGE:-0}
export MASTER_PORT=${MASTER_PORT:-$((29500 + RANDOM % 1000))}   # concurrent runs must not share torchrun's port
uv run --project envs/train --no-sync python -c "
from data_engine.guard import assert_allowed_hf_repo, assert_not_quarantined
assert_allowed_hf_repo('$MODEL', purpose='train'); assert_not_quarantined('$DATA')"
CUDA_VISIBLE_DEVICES=$DEVICES NPROC_PER_NODE=$NPROC IMAGE_MIN_TOKEN_NUM=64 IMAGE_MAX_TOKEN_NUM=16384 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run --project envs/train --no-sync swift sft \
  --model "$MODEL" ${MODEL_TYPE:+--model_type "$MODEL_TYPE"} --use_hf true --template "${TEMPLATE:-qwen3_5}" --tuner_type full --torch_dtype bfloat16 \
  --dataset "$DATA" --split_dataset_ratio 0 \
  --packing true --padding_free true --max_length 16384 --attn_impl flash_attn --use_liger_kernel true \
  --deepspeed "$ZERO" --gradient_checkpointing true \
  "${TRAINABLE_ARGS[@]}" --learning_rate "$LR" \
  --lr_scheduler_type cosine --warmup_ratio 0.03 --weight_decay 0.0 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --num_train_epochs "$EPOCHS" --max_steps "$MAX_STEPS" \
  --norm_bbox none --add_non_thinking_prefix true \
  --logging_steps 10 --save_strategy steps --save_steps "$SAVE_STEPS" --save_total_limit 1 \
  --report_to none --dataset_num_proc 16 --dataloader_num_workers 8 --seed "${SEED:-42}" --data_seed "${DATA_SEED:-42}" \
  --output_dir "$OUT" "${@:9}" 2>&1 | tee "$LOG"
# DeepSpeed bf16 saves linear_attn.A_log / norm.weight in BF16; recover their FP32 masters for package.export.
LAST=$(ls -d "$OUT"/v*/checkpoint-* 2>/dev/null | sort -V | tail -1)
if [ -n "$LAST" ] && ls -d "$LAST"/global_step* >/dev/null 2>&1; then
  CUDA_VISIBLE_DEVICES="" uv run --project envs/train --no-sync python -m package.fp32_from_zero "$LAST" 2>&1 | tee -a "$LOG"
fi
