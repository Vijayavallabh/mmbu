"""package.fp32_from_zero with frozen tensors (train/sft.sh TRAINABLE=mlp_gate_up; Env A, CPU).

A tensor DeepSpeed lists as frozen has no optimizer state, hence no FP32 master (zero_to_fp32 would return its BF16
module copy, which rounded the norm weights in the 2026-12-06 smoke run); its override is the base model's FP32 value,
checked to round to the BF16 tensor the trainer saved. Trained tensors keep the FP32-master path.
  source envs/train/env.sh && CUDA_VISIBLE_DEVICES="" uv run --project envs/train --no-sync pytest -q tests/test_fp32_from_zero.py
"""
from __future__ import annotations

import json
import sys

import pytest

torch = pytest.importorskip("torch")
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from package.fp32_from_zero import extract  # noqa: E402

P = "model.language_model.layers.{}.linear_attn.{}"
NAMES = [P.format(i, t) for i in (0, 1) for t in ("A_log", "norm.weight")]


def _ckpt(tmp_path, frozen, base_override=None):
    """Checkpoint dir as ms-swift + DeepSpeed write it, and the base model dir its args.json points to."""
    g = torch.Generator().manual_seed(0)
    base_vals = {n: torch.rand(8, generator=g, dtype=torch.float32) + 0.5 for n in NAMES}   # FP32, beyond BF16
    base = tmp_path / "base"
    base.mkdir()
    save_file({**base_vals, **(base_override or {}), "lm_head.weight": torch.zeros(2, 2)}, str(base / "model.safetensors"))
    ck = tmp_path / "checkpoint-7"
    (ck / "global_step7").mkdir(parents=True)
    save_file({n: v.to(torch.bfloat16) for n, v in base_vals.items()}, str(ck / "model.safetensors"))
    (ck / "latest").write_text("global_step7")
    (ck / "args.json").write_text(json.dumps({"model": "Qwen/Qwen3.5-0.8B", "model_dir": str(base)}))
    torch.save({"frozen_param_shapes": {n: torch.Size([8]) for n in frozen}},
               str(ck / "global_step7" / "zero_pp_rank_0_mp_rank_00_model_states.pt"))
    return ck, base_vals


def _read(p):
    with safe_open(str(p), "pt") as h:
        return {k: h.get_tensor(k) for k in h.keys()}, h.metadata()


def test_all_frozen_take_the_base_fp32_values_without_deepspeed(tmp_path, monkeypatch):
    ck, base_vals = _ckpt(tmp_path, frozen=NAMES)
    monkeypatch.setitem(sys.modules, "deepspeed.utils.zero_to_fp32", None)     # importing it would fail
    got, meta = _read(extract(ck))
    assert set(got) == set(NAMES)
    assert all(got[n].dtype == torch.float32 and torch.equal(got[n], base_vals[n]) for n in NAMES)
    assert not all(torch.equal(got[n], base_vals[n].to(torch.bfloat16).float()) for n in NAMES)   # not the BF16 copy
    assert meta["source"].endswith(f"4 frozen tensors from the base {tmp_path / 'base'}")


def test_frozen_tensor_that_is_not_the_base_value_is_refused(tmp_path):
    ck, _ = _ckpt(tmp_path, frozen=NAMES, base_override={NAMES[1]: torch.full((8,), 9.0)})
    with pytest.raises(RuntimeError, match="does not round to the saved weights"):
        extract(ck)
    assert not (ck / "fp32_overrides.safetensors").exists()


def test_frozen_tensor_missing_from_the_base_is_refused(tmp_path):
    ck, _ = _ckpt(tmp_path, frozen=NAMES)
    save_file({"lm_head.weight": torch.zeros(2, 2)}, str(tmp_path / "base" / "model.safetensors"))
    with pytest.raises(RuntimeError, match="was frozen, but the base"):
        extract(ck)


def test_trained_tensors_keep_the_fp32_masters(tmp_path, monkeypatch):
    zf = pytest.importorskip("deepspeed.utils.zero_to_fp32")
    frozen = [n for n in NAMES if ".0." in n]
    ck, base_vals = _ckpt(tmp_path, frozen=frozen)
    masters = {n: base_vals[n].to(torch.bfloat16).float() + 1e-4 for n in NAMES if n not in frozen}   # rounds back
    calls = []
    monkeypatch.setattr(zf, "get_fp32_state_dict_from_zero_checkpoint",
                        lambda d, tag=None, lazy_mode=False: calls.append(tag) or masters)
    got, meta = _read(extract(ck))
    assert calls == ["global_step7"]
    assert all(torch.equal(got[n], base_vals[n]) for n in frozen)
    assert all(torch.equal(got[n], masters[n]) for n in masters)
    assert meta["source"].startswith("deepspeed fp32 masters (global_step7); 2 frozen tensors from the base")
