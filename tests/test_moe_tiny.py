"""A tiny random Qwen3_5MoeForConditionalGeneration (transformers 5.16.1; Env A, CPU) through the MoE packaging path
(docs/overhaul_addendum_moe_2026-12-20.md section 2.5):
- package.param_count reads the routed experts as transformers 5.16.1 saves them: per expert
  (experts.<e>.{gate,up,down}_proj.weight, like MoE run 1's checkpoint; the Qwen3.6 release stores them fused); its
  active count equals the parameters one token uses, with exactly num_experts_per_tok routed experts per layer chosen
  by the real router;
- package.export of an ms-swift-like checkpoint of it (the base stores linear_attn.A_log / norm.weight in BF16, as
  Qwen3.6-35B-A3B does) reloads in transformers with no missing, unexpected or mismatched keys and the checkpoint's
  weights bit for bit (fused on load: gate_up_proj[e] = [gate_e; up_e], down_proj[e] = down_e).
  source envs/train/env.sh && CUDA_VISIBLE_DEVICES= uv run --project envs/train --no-sync pytest -q tests/test_moe_tiny.py
"""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from safetensors.torch import load_file, save_file  # noqa: E402

from package import export as E  # noqa: E402
from package.param_count import census  # noqa: E402
from tests.test_export_moe import _sibling  # noqa: E402

N_EXPERTS, TOP_K, LAYERS = 8, 2, 2


def _model():
    from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration
    torch.manual_seed(0)
    cfg = Qwen3_5MoeConfig(
        text_config=dict(vocab_size=64, hidden_size=32, num_hidden_layers=LAYERS, num_attention_heads=2,
                         num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
                         linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
                         moe_intermediate_size=8, shared_expert_intermediate_size=8, num_experts=N_EXPERTS,
                         num_experts_per_tok=TOP_K, layer_types=["linear_attention", "full_attention"],
                         max_position_embeddings=256, tie_word_embeddings=False,
                         rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                                          "mrope_section": [2, 1, 1], "mrope_interleaved": True}),
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32,
                           patch_size=16, spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=64),
        tie_word_embeddings=False)
    return Qwen3_5MoeForConditionalGeneration(cfg).to(torch.bfloat16).eval()


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_q36moe") / "base"
    m = _model()
    m.save_pretrained(d)
    return d, m


def test_census_of_a_saved_tiny_qwen3_5_moe(base):
    d, m = base
    c = census(d)
    params = dict(m.named_parameters())
    assert c["total"] == sum(p.numel() for p in params.values())
    experts = [m.model.language_model.layers[i].mlp.experts for i in range(LAYERS)]
    routed = sum(e.gate_up_proj.numel() + e.down_proj.numel() for e in experts)
    assert c["moe"]["routed"] == routed and c["moe"]["num_experts"] == N_EXPERTS and c["moe"]["top_k"] == TOP_K
    assert not c["moe"]["problems"] and c["moe"]["layers"] == LAYERS
    per_expert = [(e.gate_up_proj[0].numel() + e.down_proj[0].numel()) for e in experts]
    assert c["active"] == c["total"] - sum((N_EXPERTS - TOP_K) * p for p in per_expert)
    dtypes = {n: p.dtype for n, p in params.items() if n.endswith(E.FP32_SUFFIXES)}
    assert dtypes and set(dtypes.values()) == {torch.bfloat16}                  # stored in BF16, as Qwen3.6


def test_one_token_uses_exactly_top_k_routed_experts_per_layer(base):
    _, m = base
    chosen = []

    def hook(_mod, _inp, out):
        idx = out[2] if isinstance(out, tuple) and len(out) == 3 else out[1]     # (logits, scores, indices)
        chosen.append(idx.reshape(-1, idx.shape[-1]))
    hs = [m.model.language_model.layers[i].mlp.gate.register_forward_hook(hook) for i in range(LAYERS)]
    try:
        with torch.no_grad():      # each MoE block on one token (the GDN layers need CUDA kernels in this env)
            for i in range(LAYERS):
                m.model.language_model.layers[i].mlp(torch.randn(1, 1, 32, dtype=torch.bfloat16))
    finally:
        for h in hs:
            h.remove()
    assert len(chosen) == LAYERS
    for idx in chosen:
        assert idx.shape == (1, TOP_K) and len(set(idx[0].tolist())) == TOP_K


def test_export_of_a_tiny_moe_checkpoint_reloads_in_transformers(base, tmp_path):
    from transformers import Qwen3_5MoeForConditionalGeneration
    d, m = base
    sd = load_file(str(d / "model.safetensors"))
    trained = {k: (v + 0.125 if ".mlp.experts." not in k else v).contiguous()
               for k, v in sd.items()}                                          # routed experts frozen, as run 1
    ck = tmp_path / "checkpoint-1"
    (ck / "global_step1").mkdir(parents=True)
    save_file(trained, str(ck / "model.safetensors"), metadata={"format": "pt"})
    (ck / "config.json").write_bytes((d / "config.json").read_bytes())
    (ck / "args.json").write_text(json.dumps({"model": "Qwen/Qwen3.6-35B-A3B", "model_dir": str(d)}))
    out = tmp_path / "export"
    rep = E.export(ck, out, str(_sibling(tmp_path / "sib")), track=3)
    assert rep["ok"], rep["problems"]
    assert rep["export"]["fp32_suffix_dtypes"] == {"linear_attn.A_log": "BF16", "linear_attn.norm.weight": "BF16"}
    assert rep["census"]["moe"]["num_experts"] == N_EXPERTS and rep["track3"]["basis"] == "active"
    loaded, info = Qwen3_5MoeForConditionalGeneration.from_pretrained(out, dtype=torch.bfloat16,
                                                                      output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info.get("mismatched_keys")
    # transformers 5.16.1 saves the routed experts per expert (experts.<e>.{gate,up,down}_proj.weight), as MoE run 1's
    # checkpoint stores them, and fuses them on load: gate_up_proj[e] = [gate_e; up_e], down_proj[e] = down_e
    got = dict(loaded.named_parameters())
    per_expert = {k for k in trained if ".mlp.experts." in k}
    assert per_expert and all(f".experts.{e}." in "".join(per_expert) for e in range(N_EXPERTS))
    assert set(got) - {k for k in got if k.endswith(("experts.gate_up_proj", "experts.down_proj"))} == set(trained) - per_expert
    assert all(torch.equal(got[k], trained[k]) for k in set(trained) - per_expert)
    for i in range(LAYERS):
        pre = f"model.language_model.layers.{i}.mlp.experts."
        gate_up = torch.stack([torch.cat([trained[f"{pre}{e}.gate_proj.weight"], trained[f"{pre}{e}.up_proj.weight"]])
                               for e in range(N_EXPERTS)])
        down = torch.stack([trained[f"{pre}{e}.down_proj.weight"] for e in range(N_EXPERTS)])
        assert torch.equal(got[pre + "gate_up_proj"], gate_up) and torch.equal(got[pre + "down_proj"], down)
