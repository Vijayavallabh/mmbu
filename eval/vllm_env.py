"""vLLM usage statistics off, for every process that loads vLLM. Import it before vLLM:

    from eval import vllm_env  # noqa: F401  (vLLM usage statistics off; before vLLM is imported)

vLLM records every engine start in ~/.config/vllm/usage_stats.json and sends it to stats.vllm.ai unless
VLLM_NO_USAGE_STATS=1 or DO_NOT_TRACK=1 is set (or ~/.config/vllm/do_not_track exists, which we never create: it would
change every job on this shared account). Importing this module sets both variables in the importing process, which
covers every vLLM engine it starts, and the engine subprocesses inherit them. Every repo module that imports vllm imports
this module at module level, before its first vllm import (tests/test_vllm_telemetry.py finds them by a static scan),
so a module run without env.sh (e.g. `uv run --project envs/train python -m eval.harness_replica.run_vllm`) is covered
too. The env.sh files of the uv envs and the eval/ and package/ shell scripts export the same variables.
"""
from __future__ import annotations

import os

USAGE_STATS_OFF = {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}

os.environ.update(USAGE_STATS_OFF)
