"""Qwen3.5 linear-attention FP32 tensors survive ms-swift loading and a save/load round trip (feat-005).

transformers' Qwen3.5 has no _keep_in_fp32_modules, so loading with dtype=bfloat16 can silently downcast
`linear_attn.A_log` / `linear_attn.norm.weight`. ms-swift's Qwen3_5Loader keeps them in FP32; our export
must preserve that.
"""
from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("swift")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")

MODEL = os.environ.get("MMBU_PACKING_TEST_MODEL", "Qwen/Qwen3.5-0.8B-Base")


def _fp32_params(model):
    return {n: p for n, p in model.named_parameters() if n.endswith("linear_attn.A_log") or n.endswith("linear_attn.norm.weight")}


def test_fp32_linear_attention_params_round_trip(tmp_path):
    from data_engine.guard import assert_allowed_hf_repo
    from swift import get_model_processor

    assert_allowed_hf_repo(MODEL, purpose="eval")
    model, processor = get_model_processor(MODEL, torch_dtype=torch.bfloat16, use_hf=True, device_map="cuda")
    before = _fp32_params(model)
    assert before, "no linear_attn.A_log / norm.weight parameters found"
    bad = [n for n, p in before.items() if p.dtype != torch.float32]
    assert not bad, f"downcast after load: {bad[:4]}"

    out = tmp_path / "rt"
    model.save_pretrained(out, safe_serialization=True)
    from safetensors import safe_open

    dtypes = {}
    for f in out.glob("*.safetensors"):
        with safe_open(str(f), framework="pt") as sf:
            for k in sf.keys():
                if k.endswith("linear_attn.A_log") or k.endswith("linear_attn.norm.weight"):
                    dtypes[k] = sf.get_slice(k).get_dtype()
    assert dtypes and all(d in ("F32", "float32") for d in dtypes.values()), f"saved dtypes: {set(dtypes.values())}"

    reloaded, _ = get_model_processor(str(out), torch_dtype=torch.bfloat16, use_hf=True, device_map="cuda",
                                      model_type="qwen3_5")
    after = _fp32_params(reloaded)
    for n, p in before.items():
        assert after[n].dtype == torch.float32, f"{n} reloaded as {after[n].dtype}"
        assert torch.equal(after[n].detach().cpu(), p.detach().cpu()), f"{n} changed after round trip"
