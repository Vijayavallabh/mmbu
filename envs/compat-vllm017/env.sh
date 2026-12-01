# Source before running this env: CUDA_HOME -> the venv's own nvcc so JIT-compiled kernels (flashinfer, etc.)
# match the env's CUDA runtime instead of the old system toolkit in /usr/local/cuda.
_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -x "$_ENV_DIR/.venv/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc" ]; then
  export CUDA_HOME="$_ENV_DIR/.venv/lib/python3.12/site-packages/nvidia/cu13"
  export PATH="$CUDA_HOME/bin:$PATH"
fi
export TMPDIR="${TMPDIR:-/home/prachh/work/tmp}"
export VLLM_CACHE_ROOT=/home/prachh/work/cache/vllm
export FLASHINFER_WORKSPACE_BASE=/home/prachh/work/cache/flashinfer
unset VIRTUAL_ENV
# Greedy decoding needs no fused sampler; flashinfer's JIT sampler fails to compile here (bundled CCCL vs venv nvcc
# version mismatch). PyTorch-native sampling avoids any JIT build.
export VLLM_USE_FLASHINFER_SAMPLER=0
# No vLLM usage statistics: otherwise every engine start is recorded in ~/.config/vllm/usage_stats.json and sent to
# stats.vllm.ai. Environment variables only; ~/.config/vllm/do_not_track would change every job on this shared account.
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
