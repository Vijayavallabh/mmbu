# vLLM 0.32.0 compat env: FlashInfer 0.7.0.post1 JIT-compiles kernels (e.g. sampling) at engine start with
# $CUDA_HOME/bin/nvcc. The host's /usr/local/cuda is 12.3, whose nvcc rejects --compress-mode=size, so point CUDA_HOME at
# the CUDA 13 toolkit this env already carries (site-packages/nvidia/cu13, pulled in with torch 2.13.0+cu130), matching
# the CUDA 13 build of an official vLLM 0.32.0 image. (2026-12-04)
_mmbu_cu13="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.venv/lib/python3.12/site-packages/nvidia/cu13"
export CUDA_HOME="$_mmbu_cu13" PATH="$_mmbu_cu13/bin:$PATH"
unset _mmbu_cu13
