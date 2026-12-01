#!/bin/bash
# Logit knowledge distillation of the FFN-pruned Track 3 student (feat-023, T3-L2; MMBU_PLAN.md WS4 "4B line"). Usage:
#   train/kd.sh <student_dir> <cuda_devices e.g. 1,2,7> <train.jsonl> <run_name> [epochs] [llm_lr] [zero2|zero2_offload|zero3] [max_steps]
# Student: the output of train/prune_ffn.py (e.g. /home/prachh/work/mmbu/ckpt/prune_t3_4b_v2b_6912).
# Environment overrides: TEACHER (default: the unpruned SFT'd 4.54B export below), SFT_ALPHA (CE weight, default 1.0),
# KD_BETA (0 = forward KL(teacher||student), 1 = reverse KL, in between = generalized JSD; default 0),
# KD_TEMPERATURE (default 1.0), BATCH (samples per GPU per step; default 32), SAVE_STEPS (default 500).
#
# KD mode (ms-swift 4.5.3 in envs/train, checked 2026-10-18): `swift sft` has no teacher / distillation loss; logit KD
# is `swift rlhf --rlhf_type gkd` (swift/rlhf_trainers/gkd_trainer.py) with a local frozen --teacher_model. With
# --lmbda 0 every step takes the dataset responses (never student generations, so no vLLM and no on-policy
# sampling): off-policy, supervised KD. Student and teacher are teacher-forced on the same encoding (images included;
# the teacher shares the tokenizer, so no vocabulary alignment), and
#   loss = mean over response tokens of KL(teacher || student) at KD_TEMPERATURE + SFT_ALPHA * CE on the same tokens
# (loss_scale last_round: only the assistant response; gkd_loss.jsd_loss with beta 0 is the forward KL).
# Logits are computed only at response positions (logits_to_keep under padding_free), so the full-vocabulary KL is
# cheap. Liger is off: ms-swift's fused Liger JSD loss requires sft_alpha 0. Sequence-level KD (--seq_kd, teacher
# generations) is not implemented in 4.5.3 and is not needed.
# Same as train/sft.sh: qwen3_5 template, non-thinking prefix, norm_bbox none, IMAGE_MIN/MAX_TOKEN_NUM 64/16384,
# max_length 16384, flash-attn, full fine-tune with ViT 2e-6 / aligner 1e-5, cosine with 3% warmup, ZeRO-2, gradient
# checkpointing, latest checkpoint only, and FP32 masters of linear_attn.A_log / norm.weight extracted from the final
# ZeRO checkpoint (package/fp32_from_zero.py). Differences:
#   - GKD encodes raw rows on the fly, so dataset-level --packing does not apply: --padding_free concatenates the
#     BATCH samples of a GPU step into one varlen row (~BATCH x 390 tokens; sft.sh packs ~41 samples into 16k);
#   - the frozen teacher (bf16, ZeRO stage 0, ~9 GB per GPU) runs one extra forward per step;
#   - default 1 epoch.
# One-GPU smoke test: use zero2_offload (Adam states on CPU; DeepSpeed JIT-builds cpu_adam on first use). Plain
# ZeRO-2 on one GPU needs ~64 GB for the student's weights, grads and Adam states plus ~9 GB for the teacher.
# After training: package.export --checkpoint <last checkpoint> --out <dir> --sibling Qwen/Qwen3.5-4B --track 3.
set -eo pipefail
cd "$(dirname "$0")/.."
STUDENT=$1; DEVICES=$2; DATA=$3; RUN=$4; EPOCHS=${5:-1}; LR=${6:-1e-5}; ZERO=${7:-zero2}; MAX_STEPS=${8:--1}
TEACHER=${TEACHER:-/home/prachh/work/mmbu/ckpt/sft_t3_4b_v2b/export}
SFT_ALPHA=${SFT_ALPHA:-1.0}; KD_BETA=${KD_BETA:-0}; KD_TEMPERATURE=${KD_TEMPERATURE:-1.0}; BATCH=${BATCH:-32}
NPROC=$(echo "$DEVICES" | tr ',' '\n' | wc -l)
OUT=/home/prachh/work/mmbu/ckpt/$RUN
LOG=/home/prachh/work/mmbu/logs/kd_$RUN.log
SAVE_STEPS=${SAVE_STEPS:-500}
mkdir -p "$OUT" "$(dirname "$LOG")"
source envs/train/env.sh
# Cap per-process BLAS/OpenMP threads (callers may override): data-map workers x default 192 threads oversubscribed the
# node (load ~560, 150x slower preprocessing) on 2026-11-26.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4} NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-4}
# NumPy madvises transparent huge pages for large arrays; with THP defrag 'madvise' that forces synchronous memory
# compaction, which stalled the whole node (memory PSI 'full' 50-60%) on 2026-11-26.
export NUMPY_MADVISE_HUGEPAGE=${NUMPY_MADVISE_HUGEPAGE:-0}
export MASTER_PORT=${MASTER_PORT:-$((29500 + RANDOM % 1000))}   # concurrent runs must not share torchrun's port
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/home/prachh/work/cache/torch_extensions}   # cpu_adam JIT build
uv run --project envs/train --no-sync python -c "
from data_engine.guard import assert_not_quarantined
for p in ('$STUDENT', '$TEACHER', '$DATA'):
    assert_not_quarantined(p)"
CUDA_VISIBLE_DEVICES=$DEVICES NPROC_PER_NODE=$NPROC IMAGE_MIN_TOKEN_NUM=64 IMAGE_MAX_TOKEN_NUM=16384 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run --project envs/train --no-sync swift rlhf --rlhf_type gkd \
  --model "$STUDENT" --model_type qwen3_5 --template "${TEMPLATE:-qwen3_5}" --tuner_type full --torch_dtype bfloat16 \
  --teacher_model "$TEACHER" --teacher_model_type qwen3_5 --teacher_deepspeed zero0 \
  --lmbda 0 --beta "$KD_BETA" --temperature "$KD_TEMPERATURE" --sft_alpha "$SFT_ALPHA" --use_vllm false \
  --dataset "$DATA" --split_dataset_ratio 0 \
  --padding_free true --max_length 16384 --attn_impl flash_attn --use_liger_kernel false \
  --deepspeed "$ZERO" --gradient_checkpointing true \
  --freeze_vit false --freeze_aligner false --vit_lr 2e-6 --aligner_lr 1e-5 --learning_rate "$LR" \
  --lr_scheduler_type cosine --warmup_ratio 0.03 --weight_decay 0.0 \
  --per_device_train_batch_size "$BATCH" --gradient_accumulation_steps 1 --num_train_epochs "$EPOCHS" --max_steps "$MAX_STEPS" \
  --norm_bbox none --add_non_thinking_prefix true \
  --logging_steps "${LOGGING_STEPS:-10}" --save_strategy steps --save_steps "$SAVE_STEPS" --save_total_limit 1 \
  --report_to none --dataset_num_proc 16 --dataloader_num_workers 8 --seed "${SEED:-42}" \
  --output_dir "$OUT" "${@:9}" 2>&1 | tee "$LOG"
# DeepSpeed bf16 saves linear_attn.A_log / norm.weight in BF16; recover their FP32 masters for package.export.
LAST=$(ls -d "$OUT"/v*/checkpoint-* 2>/dev/null | sort -V | tail -1)
if [ -n "$LAST" ] && ls -d "$LAST"/global_step* >/dev/null 2>&1; then
  CUDA_VISIBLE_DEVICES="" uv run --project envs/train --no-sync python -m package.fp32_from_zero "$LAST" 2>&1 | tee -a "$LOG"
fi
