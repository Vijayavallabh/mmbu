# Source before any Env A (training) run:  source envs/train/env.sh
# CUDA_HOME -> the venv's CUDA 13 nvcc (nvidia-cuda-nvcc wheel) so TileLang JIT matches torch's CUDA 13 runtime.
# FLA needs TileLang on Hopper because Triton 3.6 (pinned by torch 2.10) miscomputes gated chunk_bwd_dqkwg (fla #640).
_ENV_A_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_HOME="$_ENV_A_DIR/.venv/lib/python3.12/site-packages/nvidia/cu13"
export TMPDIR="${TMPDIR:-/home/prachh/work/tmp}"
export HF_HOME="${HF_HOME:-/home/prachh/work/cache/huggingface}"
export TRITON_CACHE_DIR=/home/prachh/work/cache/triton
export VLLM_CACHE_ROOT=/home/prachh/work/cache/vllm
unset VIRTUAL_ENV
# No vLLM usage statistics: otherwise every engine start is recorded in ~/.config/vllm/usage_stats.json and sent to
# stats.vllm.ai. Environment variables only; ~/.config/vllm/do_not_track would change every job on this shared account.
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
