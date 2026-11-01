"""Tests for train/prune_ffn.py (feat-023, FFN-only pruning for the Track 3 4B line).

Main env (numpy only): channel selection and importance ordering, weight-magnitude importance, byte-level pruning of
a synthetic safetensors checkpoint (shapes, config, untouched and FP32 tensors, verbatim files, MTP drop, sharding,
parameter census), a numpy SwiGLU forward (keeping every channel is bit-exact; removing dead channels changes
nothing) and the CLI in weight mode.
Env A (torch + transformers; CPU, so no GPU is needed): a tiny randomly initialised Qwen3_5ForConditionalGeneration
is pruned through the same code path with ChannelStats activation importance, reloaded with from_pretrained and run.
  uv run pytest -q tests/test_prune_ffn.py
  source envs/train/env.sh && CUDA_VISIBLE_DEVICES="" uv run --project envs/train --no-sync pytest -q tests/test_prune_ffn.py
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from package.param_count import census
from package.safetensors_io import read_header
from train import prune_ffn as P

H, I, L = 8, 12, 2
PREFIX = "model.language_model.layers"


def _bf16(a: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bit pattern (round to nearest even)."""
    u = np.asarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _make_ckpt(path, rng, dtype="BF16", mtp=True, files=True, dead=()):
    """Synthetic Qwen3.5-like checkpoint: 2 decoder layers, a vision MLP whose shape equals the decoder MLP's
    (must stay untouched), FP32 linear-attention tensors, an MTP head and tokenizer-like files."""
    path.mkdir(parents=True, exist_ok=True)
    enc = _bf16 if dtype == "BF16" else (lambda a: np.asarray(a, np.float32))
    t = {"model.language_model.embed_tokens.weight": (dtype, enc(rng.normal(size=(16, H)))),
         "model.language_model.norm.weight": (dtype, enc(np.ones(H))),
         "model.visual.blocks.0.mlp.linear_fc1.weight": (dtype, enc(rng.normal(size=(I, H)))),
         f"{PREFIX}.0.linear_attn.A_log": ("F32", rng.normal(size=4).astype(np.float32)),
         f"{PREFIX}.0.linear_attn.norm.weight": ("F32", rng.normal(size=4).astype(np.float32))}
    for li in range(L):
        up = rng.normal(size=(I, H))
        up[list(dead)] = 0.0                         # dead channels: act_fn(gate x) * up x == 0 exactly
        t[f"{PREFIX}.{li}.mlp.gate_proj.weight"] = (dtype, enc(rng.normal(size=(I, H))))
        t[f"{PREFIX}.{li}.mlp.up_proj.weight"] = (dtype, enc(up))
        t[f"{PREFIX}.{li}.mlp.down_proj.weight"] = (dtype, enc(rng.normal(size=(H, I))))
    if mtp:
        t["mtp.layers.0.mlp.gate_proj.weight"] = (dtype, enc(rng.normal(size=(I, H))))
    P.save_tensors(path / "model.safetensors", t)
    cfg = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "tie_word_embeddings": True,
           "text_config": {"hidden_size": H, "intermediate_size": I, "num_hidden_layers": L, "hidden_act": "silu",
                           "tie_word_embeddings": True, "vocab_size": 16},
           "vision_config": {"hidden_size": H, "intermediate_size": I}}
    (path / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if files:
        for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json",
                  "generation_config.json", "export_report.json", "notes.txt"):
            (path / f).write_bytes(rng.bytes(64))
    return t


def _w(t, li, proj):
    dt, a = t[f"{PREFIX}.{li}.mlp.{proj}.weight"]
    return (_f32(a) if dt == "BF16" else a).astype(np.float64)


def _swiglu(t, li, x, keep=None):
    """numpy float64 forward of one decoder MLP: down(silu(gate x) * up x)."""
    g, u, d = (_w(t, li, p) for p in ("gate_proj", "up_proj", "down_proj"))
    if keep is not None:
        g, u, d = g[keep], u[keep], d[:, keep]
    a = x @ g.T
    return (a / (1 + np.exp(-a)) * (x @ u.T)) @ d.T


def _act_importance(t, li, x):
    """mean |silu(gate x) * up x| per channel (what ChannelStats measures)."""
    a = x @ _w(t, li, "gate_proj").T
    return np.abs(a / (1 + np.exp(-a)) * (x @ _w(t, li, "up_proj").T)).mean(0)


# ------------------------------------------------------------------------------------------------- selection

def test_select_channels_keeps_top_k_in_original_order():
    s = np.array([[0.1, 5.0, 3.0, 0.2, 4.0], [1.0, 1.0, 1.0, 1.0, 1.0], [5, 4, 3, 2, 1.0]])
    keep = P.select_channels(s, 3)
    assert keep.tolist() == [[1, 2, 4], [0, 1, 2], [0, 1, 2]]        # ties go to the lower index
    assert keep.dtype == np.int64
    assert P.select_channels(s, 5).tolist() == [list(range(5))] * 3
    for bad_k in (0, 6):
        with pytest.raises(ValueError):
            P.select_channels(s, bad_k)
    with pytest.raises(ValueError):
        P.select_channels(np.array([[1.0, np.nan]]), 1)


def test_importance_ordering_respected():
    rng = np.random.default_rng(0)
    s = rng.random((4, 50))
    keep = P.select_channels(s, 20)
    for row, k in zip(s, keep):
        dropped = np.setdiff1d(np.arange(50), k)
        assert row[k].min() >= row[dropped].max()


def test_weight_importance_is_norm_product(tmp_path):
    t = _make_ckpt(tmp_path / "src", np.random.default_rng(1))
    w = P.weight_importance(tmp_path / "src")
    assert w.shape == (L, I)
    for li in range(L):
        g, u, d = (_w(t, li, p) for p in ("gate_proj", "up_proj", "down_proj"))
        np.testing.assert_allclose(w[li], np.linalg.norm(g, axis=1) * np.linalg.norm(u, axis=1) * np.linalg.norm(d, axis=0))
    np.testing.assert_allclose(P.down_norms(tmp_path / "src")[0], np.linalg.norm(_w(t, 0, "down_proj"), axis=0))


# ------------------------------------------------------------------------------------------------- pruning

def test_prune_checkpoint_shapes_config_and_untouched_tensors(tmp_path):
    rng = np.random.default_rng(2)
    t = _make_ckpt(tmp_path / "src", rng)
    keep = np.array([[0, 3, 5, 7, 11], [1, 2, 4, 8, 9]])
    s = P.prune_checkpoint(tmp_path / "src", tmp_path / "out", keep)
    out = P.read_tensors(tmp_path / "out")
    k = keep.shape[1]
    for li in range(L):
        for proj, axis in P.PROJ_AXIS.items():
            name = f"{PREFIX}.{li}.mlp.{proj}.weight"
            dt, a = out[name]
            assert dt == "BF16"
            assert a.shape == ((k, H) if axis == 0 else (H, k))
            assert np.array_equal(a, np.take(t[name][1], keep[li], axis=axis))      # bit-exact slices
    for name, (dt, a) in t.items():
        if name.startswith("mtp."):
            assert name not in out
        elif ".mlp." not in name or "visual" in name:
            assert out[name][0] == dt and np.array_equal(out[name][1], a)          # untouched, dtype kept
    assert out[f"{PREFIX}.0.linear_attn.A_log"][0] == "F32"
    assert out["model.visual.blocks.0.mlp.linear_fc1.weight"][1].shape == (I, H)
    cfg = json.loads((tmp_path / "out" / "config.json").read_text())
    src_cfg = json.loads((tmp_path / "src" / "config.json").read_text())
    assert cfg["text_config"]["intermediate_size"] == k
    assert cfg["vision_config"] == src_cfg["vision_config"]
    cfg["text_config"]["intermediate_size"] = I
    assert cfg == src_cfg                                                         # nothing else changed
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json",
              "generation_config.json"):
        assert (tmp_path / "out" / f).read_bytes() == (tmp_path / "src" / f).read_bytes()
    assert not (tmp_path / "out" / "export_report.json").exists()
    assert not (tmp_path / "out" / "notes.txt").exists()
    removed = 3 * H * (I - k) * L
    assert s["params_removed"] == removed and s["params_dropped_mtp"] == I * H
    assert census(tmp_path / "out")["total"] == census(tmp_path / "src")["total"] - removed - I * H


def test_prune_rejects_bad_indices_and_same_dir(tmp_path):
    _make_ckpt(tmp_path / "src", np.random.default_rng(3))
    for keep in ([[3, 1], [0, 1]], [[0, 12], [0, 1]], [[0, 0], [0, 1]], [[0, 1]], [[-1, 2], [0, 1]]):
        with pytest.raises(ValueError):
            P.prune_checkpoint(tmp_path / "src", tmp_path / "out", np.array(keep))
    with pytest.raises(ValueError):
        P.prune_checkpoint(tmp_path / "src", tmp_path / "src", np.array([[0, 1], [0, 1]]))


def test_prune_shards_with_index_and_fp32_overrides_precedence(tmp_path):
    rng = np.random.default_rng(4)
    t = _make_ckpt(tmp_path / "src", rng, mtp=False)
    master = rng.normal(size=4).astype(np.float32)                 # DeepSpeed FP32 master wins over the trainer copy
    P.save_tensors(tmp_path / "src" / P.OVERRIDES, {f"{PREFIX}.0.linear_attn.A_log": ("F32", master)})
    keep = np.tile(np.arange(0, I, 2), (L, 1))
    P.prune_checkpoint(tmp_path / "src", tmp_path / "out", keep, max_shard_bytes=200)
    idx = json.loads((tmp_path / "out" / "model.safetensors.index.json").read_text())
    shards = sorted((tmp_path / "out").glob("model-*.safetensors"))
    assert len(shards) > 1 and set(idx["weight_map"].values()) == {p.name for p in shards}
    names = set()
    for p in shards:
        names |= set(read_header(p)[0])
    assert names == set(idx["weight_map"]) == set(t)
    assert np.array_equal(P.read_tensors(tmp_path / "out")[f"{PREFIX}.0.linear_attn.A_log"][1], master)
    assert not (tmp_path / "out" / P.OVERRIDES).exists()


def test_numpy_forward_keep_all_exact_and_dead_channels_free(tmp_path):
    rng = np.random.default_rng(5)
    dead = (2, 6, 10)
    t = _make_ckpt(tmp_path / "src", rng, dtype="F32", dead=dead)
    x = rng.normal(size=(7, H))
    imp = np.stack([_act_importance(t, li, x) for li in range(L)])
    assert np.all(imp[:, list(dead)] == 0) and np.all(np.delete(imp, list(dead), axis=1) > 0)
    keep = P.select_channels(imp, I - len(dead))                    # dead channels are the least important
    assert all(not set(dead) & set(row) for row in keep.tolist())
    P.prune_checkpoint(tmp_path / "src", tmp_path / "all", np.tile(np.arange(I), (L, 1)))
    P.prune_checkpoint(tmp_path / "src", tmp_path / "live", keep)
    t_all, t_live = P.read_tensors(tmp_path / "all"), P.read_tensors(tmp_path / "live")
    for li in range(L):
        y = _swiglu(t, li, x)
        assert np.array_equal(_swiglu(t_all, li, x), y)                         # all channels kept: bit-exact
        np.testing.assert_allclose(_swiglu(t_live, li, x), y, rtol=1e-12, atol=1e-12)   # dead channels removed
        np.testing.assert_allclose(_swiglu(t, li, x, keep[li]), y, rtol=1e-12, atol=1e-12)


def test_cli_weight_mode_report_and_limit(tmp_path):
    _make_ckpt(tmp_path / "src", np.random.default_rng(6), files=False)
    r = P.main(["--model", str(tmp_path / "src"), "--out", str(tmp_path / "out"), "--keep", "6",
                "--importance", "weight"])
    assert r["ok"] and r["census_consistent"] and r["intermediate_size_after"] == 6
    assert r["total_after"] == census(tmp_path / "out")["total"]
    assert r["fp32_tensors"] == {"n": 2, "not_f32": []}
    assert np.load(tmp_path / "out" / "importance.npy").shape == (L, I)
    assert json.loads((tmp_path / "out" / "prune_report.json").read_text())["keep"] == 6
    r2 = P.main(["--model", str(tmp_path / "src"), "--out", str(tmp_path / "out2"), "--keep", "6",
                 "--load-importance", str(tmp_path / "out" / "importance.npy")])
    assert r2["total_after"] == r["total_after"]
    with pytest.raises(SystemExit):
        P.main(["--model", str(tmp_path / "src"), "--out", str(tmp_path / "out3"), "--keep", "6",
                "--importance", "weight", "--limit", "100"])


def test_plan_arithmetic_for_qwen35_4b():
    total, inter, k, expected = P.PLAN_4B_PARAMS
    assert total - 32 * 3 * 2560 * (inter - k) == expected < P.TRACK3_LIMIT
    assert P.max_k_under(P.TRACK3_LIMIT, total, 32, 2560, inter) == 7021


# ------------------------------------------------------------------------------------------------- tiny Qwen3.5 (Env A)

@pytest.fixture
def tiny_qwen35(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import transformers.models.qwen3_5.modeling_qwen3_5 as M
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    # CPU: route the Gated DeltaNet / causal-conv kernels to transformers' torch fallbacks (the CUDA packages
    # installed in Env A would otherwise be picked at import time)
    for name in ("causal_conv1d_fn", "causal_conv1d_update", "torch_chunk_gated_delta_rule",
                 "torch_recurrent_gated_delta_rule"):
        f = getattr(M, name)
        monkeypatch.setattr(M, name, getattr(f, "__wrapped__", f))
    cfg = Qwen3_5Config(
        text_config=dict(hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                         linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
                         layer_types=["linear_attention"] * 3 + ["full_attention"], full_attention_interval=4,
                         vocab_size=512, max_position_embeddings=512, tie_word_embeddings=True, mtp_num_hidden_layers=0,
                         rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                                          "mrope_section": [1, 1, 0], "mrope_interleaved": True}),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           patch_size=16, spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=64),
        tie_word_embeddings=True)
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(cfg).eval()
    return torch, Qwen3_5ForConditionalGeneration, model


def _logits(torch, model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


def _mlps(model):
    return [layer.mlp for layer in model.model.language_model.layers]


def test_tiny_qwen35_prune_reload_forward(tmp_path, tiny_qwen35):
    torch, cls, model = tiny_qwen35
    model.save_pretrained(tmp_path / "src")
    ids = torch.randint(0, 512, (2, 24), generator=torch.Generator().manual_seed(1))
    ref = _logits(torch, model, ids)
    inter = model.config.text_config.intermediate_size
    n_layers = model.config.text_config.num_hidden_layers

    stats = P.ChannelStats(model)                                   # activation importance (all tokens)
    with torch.no_grad():
        stats.mask = torch.ones(ids.numel(), dtype=torch.bool)
        stats.tokens += ids.numel()
        model(input_ids=ids)
    stats.remove()
    imp = stats.mean_abs()
    assert imp.shape == (n_layers, inter) and np.all(imp > 0)
    manual = []                                                     # hooks measure |act_fn(gate x) * up x|
    hooks = [m.register_forward_hook(lambda mod, inp, out: manual.append(
        (mod.act_fn(mod.gate_proj(inp[0])) * mod.up_proj(inp[0])).abs().reshape(-1, inter).double().mean(0)))
        for m in _mlps(model)]
    _logits(torch, model, ids)
    for h in hooks:
        h.remove()
    np.testing.assert_allclose(imp, torch.stack(manual).numpy(), rtol=1e-6, atol=1e-9)

    P.prune_checkpoint(tmp_path / "src", tmp_path / "all", np.tile(np.arange(inter), (n_layers, 1)))
    same = cls.from_pretrained(tmp_path / "all").eval()
    assert torch.equal(_logits(torch, same, ids), ref)               # keeping every channel: identical outputs

    k = 40
    keep = P.select_channels(imp, k)
    for row, kept in zip(imp, keep):
        assert row[kept].min() >= np.delete(row, kept).max()
    P.prune_checkpoint(tmp_path / "src", tmp_path / "pruned", keep)
    pruned = cls.from_pretrained(tmp_path / "pruned").eval()
    assert pruned.config.text_config.intermediate_size == k
    for li, (new, old) in enumerate(zip(_mlps(pruned), _mlps(model))):
        idx = torch.as_tensor(keep[li])
        assert tuple(new.gate_proj.weight.shape) == (k, 64) and tuple(new.down_proj.weight.shape) == (64, k)
        assert torch.equal(new.gate_proj.weight, old.gate_proj.weight[idx])
        assert torch.equal(new.up_proj.weight, old.up_proj.weight[idx])
        assert torch.equal(new.down_proj.weight, old.down_proj.weight[:, idx])
    out = _logits(torch, pruned, ids)
    assert out.shape == ref.shape and torch.isfinite(out).all() and not torch.equal(out, ref)
    for name, p in pruned.state_dict().items():                      # everything outside the decoder MLPs untouched
        if ".mlp." not in name or "visual" in name:
            assert torch.equal(p, model.state_dict()[name]), name


def test_tiny_qwen35_dead_channels_pruned_first_without_output_change(tmp_path, tiny_qwen35):
    torch, cls, model = tiny_qwen35
    dead = [3, 17, 50, 51, 90]
    with torch.no_grad():
        for m in _mlps(model):
            m.up_proj.weight[dead] = 0.0
    model.save_pretrained(tmp_path / "src")
    ids = torch.randint(0, 512, (1, 30), generator=torch.Generator().manual_seed(2))
    ref = _logits(torch, model, ids)
    stats = P.ChannelStats(model)
    stats.mask = torch.zeros(ids.numel(), dtype=torch.bool)
    stats.mask[10:] = True                                          # masked pooling (like response tokens)
    stats.tokens += int(stats.mask.sum())
    _logits(torch, model, ids)
    stats.remove()
    imp = stats.mean_abs()
    assert np.all(imp[:, dead] == 0) and np.all(np.delete(imp, dead, axis=1) > 0)
    inter = model.config.text_config.intermediate_size
    keep = P.select_channels(imp, inter - len(dead))
    assert all(not set(dead) & set(row) for row in keep.tolist())
    P.prune_checkpoint(tmp_path / "src", tmp_path / "pruned", keep)
    pruned = cls.from_pretrained(tmp_path / "pruned").eval()
    torch.testing.assert_close(_logits(torch, pruned, ids), ref, rtol=1e-5, atol=1e-5)
