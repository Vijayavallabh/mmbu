"""package.fp32_from_zero with frozen tensors (train/sft.sh TRAINABLE=mlp_gate_up; Env A, CPU), and its dtype-aware rule
(2026-12-20): no override for tensors the base stores in BF16 (Qwen/Qwen3.6-35B-A3B).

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


# ---- dtype-aware (2026-12-20): a base that stores these tensors in BF16 (Qwen/Qwen3.6-35B-A3B) gets no override ------
def _ckpt_bf16_base(tmp_path, frozen, f32_in_base=(), saved_shift=None):
    """As _ckpt, but the base stores the tensors in BF16 except those named in f32_in_base; saved_shift moves the
    saved value of the named tensor away from the base's (a frozen tensor that is not the base's value)."""
    g = torch.Generator().manual_seed(1)
    vals = {n: torch.rand(8, generator=g, dtype=torch.float32) + 0.5 for n in NAMES}
    base = tmp_path / "base"
    base.mkdir()
    save_file({n: (v if n in f32_in_base else v.to(torch.bfloat16)) for n, v in vals.items()} |
              {"lm_head.weight": torch.zeros(2, 2, dtype=torch.bfloat16)}, str(base / "model.safetensors"))
    ck = tmp_path / "checkpoint-7"
    (ck / "global_step7").mkdir(parents=True)
    saved = {n: v.to(torch.bfloat16) for n, v in vals.items()}
    if saved_shift:
        saved[saved_shift] = saved[saved_shift] + 1
    save_file(saved, str(ck / "model.safetensors"))
    (ck / "latest").write_text("global_step7")
    (ck / "args.json").write_text(json.dumps({"model": "Qwen/Qwen3.6-35B-A3B", "model_dir": str(base)}))
    torch.save({"frozen_param_shapes": {n: torch.Size([8]) for n in frozen}},
               str(ck / "global_step7" / "zero_pp_rank_0_mp_rank_00_model_states.pt"))
    return ck, vals


def test_bf16_base_trained_tensors_get_no_override_and_no_deepspeed(tmp_path, monkeypatch):
    ck, _ = _ckpt_bf16_base(tmp_path, frozen=[])
    monkeypatch.setitem(sys.modules, "deepspeed.utils.zero_to_fp32", None)     # never needed for a BF16 base
    assert extract(ck) is None and not (ck / "fp32_overrides.safetensors").exists()


def test_bf16_base_frozen_tensors_must_equal_the_base(tmp_path, monkeypatch):
    ck, _ = _ckpt_bf16_base(tmp_path, frozen=NAMES)
    monkeypatch.setitem(sys.modules, "deepspeed.utils.zero_to_fp32", None)
    assert extract(ck) is None
    (tmp_path / "b").mkdir()
    ck2, _ = _ckpt_bf16_base(tmp_path / "b", frozen=NAMES, saved_shift=NAMES[2])
    with pytest.raises(RuntimeError, match="is not the base's BF16 value"):
        extract(ck2)


def test_stale_overrides_file_is_left_untouched_when_nothing_needs_one(tmp_path, monkeypatch):
    ck, _ = _ckpt_bf16_base(tmp_path, frozen=[])
    stale = ck / "fp32_overrides.safetensors"
    save_file({NAMES[0]: torch.ones(8)}, str(stale))
    before = stale.read_bytes()
    assert extract(ck) is None and stale.read_bytes() == before


def test_mixed_base_dtypes_override_only_the_f32_tensors(tmp_path, monkeypatch):
    zf = pytest.importorskip("deepspeed.utils.zero_to_fp32")
    f32 = [NAMES[0]]                                            # layer 0 A_log is F32 in the base, the rest BF16
    ck, vals = _ckpt_bf16_base(tmp_path, frozen=[], f32_in_base=f32)
    masters = {NAMES[0]: vals[NAMES[0]].to(torch.bfloat16).float() + 1e-4}
    monkeypatch.setattr(zf, "get_fp32_state_dict_from_zero_checkpoint",
                        lambda d, tag=None, lazy_mode=False: masters)
    got, meta = _read(extract(ck))
    assert set(got) == set(f32) and torch.equal(got[NAMES[0]], masters[NAMES[0]])
    assert meta["source"].endswith("3 tensors the base stores in 16 bits not overridden")
