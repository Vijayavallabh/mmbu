"""ms-swift reward plugin: registers our deterministic reward as `--reward_funcs mmbu` (feat-022).

Loaded with `--external_plugins train/grpo_plugin.py`; the dataset column `gold` (JSON string per row) carries the
answer spec consumed by train.rewards.reward. The LLM judge is never used here (docs/compliance.md section 7).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root, for train.rewards / data_engine

from eval import vllm_env  # noqa: E402,F401  (vLLM usage statistics off; before swift or vLLM is imported)
from swift.rewards.orm import ORM, orms  # noqa: E402

from train.rewards import reward  # noqa: E402


class MMBUReward(ORM):
    def __call__(self, completions, gold=None, **kwargs):
        golds = gold if gold is not None else kwargs.get("solution")
        return [reward(c, json.loads(g) if isinstance(g, str) else g) for c, g in zip(completions, golds)]


orms["mmbu"] = MMBUReward

# vLLM 0.19.1 defaults Qwen3.5's GDN prefill to the FlashInfer kernel, which crashed for us on Hopper (progress.md
# finding 2); ms-swift builds the colocated vLLM engine in-process without exposing gdn_prefill_backend, so pin the
# Triton/FLA kernel here (MMBU_GDN_BACKEND=auto keeps vLLM's choice).
if os.environ.get("MMBU_GDN_BACKEND", "triton") == "triton":
    try:
        from vllm.model_executor.layers.mamba import gdn_linear_attn as _gdn

        _orig_init = _gdn.ChunkGatedDeltaRule.__init__

        def _triton_init(self, *a, **k):
            _orig_init(self, *a, **k)
            self._forward_method = self.forward_native          # Triton/FLA path

        _gdn.ChunkGatedDeltaRule.__init__ = _triton_init
    except ImportError:
        pass
