"""Export, census, Track-3 limits and validation of a mixture-of-experts (MoE) model (Qwen3.6-35B-A3B route,
docs/overhaul_addendum_moe_2026-12-20.md section 2.5). Root env, CPU, numpy only.

- package.export.non_thinking_default: only the enable_thinking default changes (synthetic, and the cached Qwen
  templates when present: Qwen3.5-9B/4B -> byte-identical to Qwen3.5-2B, Qwen3.6-35B-A3B -> its own template with the
  default flipped);
- package.param_count: active = total - routed x (1 - top_k / num_experts) from config.json, the expert counts checked
  against the tensors, and the addendum's exact counts for X_U and X_P (header-only files with Qwen3.6's shapes);
- package.export on a toy ms-swift MoE checkpoint whose base stores linear_attn.A_log / norm.weight in BF16 (as
  Qwen3.6): BF16 kept, stale FP32 overrides not applied (but checked), export_base.json, sibling template; the Qwen3.5
  rule (F32 overrides) unchanged; a soup of two MoE exports verifies;
- the Track-3 MoE limits in export.verify and validate_submission (12B total cap only with a citation of the written
  answers; active basis for the multiplier, total basis reported; no false 'over 27B active' warning).
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from package import export as E
from package import param_count as P
from package.safetensors_io import iter_tensors, read_header

HUB = Path("/home/prachh/work/cache/huggingface/hub")
Q36 = HUB / "models--Qwen--Qwen3.6-35B-A3B/snapshots/345d467b117d1fd5eda9b879a5988de9ae5f47a7"
Q35 = {"0.8B": "models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17",
       "2B": "models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc",
       "4B": "models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
       "9B": "models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"}
SHIPPED_Q36_TEMPLATE_SHA256 = "c742fd6e9b10322e0ca62ae68746a3c638a19e37808aa10485302bea5b652636"

THINKING_DEFAULT = ("\n{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n"
                    "    {%- if enable_thinking is defined and enable_thinking is false %}\n"
                    "        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- else %}\n        {{- '<think>\\n' }}\n"
                    "    {%- endif %}\n{%- endif %}")
NON_THINKING_DEFAULT = ("\n{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n"
                        "    {%- if enable_thinking is defined and enable_thinking is true %}\n"
                        "        {{- '<think>\\n' }}\n    {%- else %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
                        "    {%- endif %}\n{%- endif %}")
BODY = "{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}"


# ------------------------------------------------------------------------------------------------------- helpers
def _bf16(a: np.ndarray) -> bytes:
    return E._f32_to_bf16(np.asarray(a, np.float32).tobytes())


def _st(path: Path, tensors: dict):
    """safetensors file from {name: (dtype, float array)}; BF16 rounds the float32 values to nearest even."""
    header, blobs, off = {}, [], 0
    for name, (dt, arr) in tensors.items():
        arr = np.asarray(arr)
        b = {"BF16": lambda a: _bf16(a), "F32": lambda a: a.astype(np.float32).tobytes(),
             "F16": lambda a: a.astype(np.float16).tobytes()}[dt](arr)
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    raw = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def _header_only(path: Path, tensors: dict):
    """A safetensors header without data ({name: (dtype, shape)}): enough for the census, which reads headers only."""
    header, off = {}, 0
    for name, (dt, shape) in tensors.items():
        n = int(np.prod(shape, dtype=np.int64)) * {"BF16": 2, "F32": 4}[dt]
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _raw(d: Path, name: str) -> tuple[str, bytes]:
    for n, dt, _, fp, s, e in iter_tensors(sorted(p for p in d.glob("*.safetensors") if p.name != E.OVERRIDES)):
        if n == name:
            with open(fp, "rb") as f:
                f.seek(s)
                return dt, f.read(e - s)
    raise KeyError(name)


E_TOY, K_TOY, H, I_TOY, V = 4, 2, 4, 2, 12
L = "model.language_model.layers.{}."


def _toy_tensors(rng, gdn_dtype: str = "BF16", norm_dtype: str | None = None, shift: float = 0.0) -> dict:
    """Two layers (0: linear attention, 1: full attention), fused routed experts, router, shared expert, untied
    embeddings, vision, and an MTP tensor; float values fixed by rng (+shift on the trained weights)."""
    t = {}
    for i in (0, 1):
        t[L.format(i) + "mlp.experts.gate_up_proj"] = ("BF16", rng.standard_normal((E_TOY, 2 * I_TOY, H)))
        t[L.format(i) + "mlp.experts.down_proj"] = ("BF16", rng.standard_normal((E_TOY, H, I_TOY)))
        t[L.format(i) + "mlp.gate.weight"] = ("BF16", rng.standard_normal((E_TOY, H)) + shift)
        t[L.format(i) + "mlp.shared_expert.gate_proj.weight"] = ("BF16", rng.standard_normal((I_TOY, H)) + shift)
        t[L.format(i) + "mlp.shared_expert_gate.weight"] = ("BF16", rng.standard_normal((1, H)))
        t[L.format(i) + "input_layernorm.weight"] = ("BF16", np.ones(H) + shift)
    t[L.format(0) + "linear_attn.A_log"] = (gdn_dtype, rng.uniform(0.1, 2.0, 2) + shift)
    t[L.format(0) + "linear_attn.norm.weight"] = (norm_dtype or gdn_dtype, rng.uniform(0.5, 1.5, 4) + shift)
    t[L.format(1) + "self_attn.q_proj.weight"] = ("BF16", rng.standard_normal((H, H)) + shift)
    t["model.language_model.embed_tokens.weight"] = ("BF16", rng.standard_normal((V, H)) + shift)
    t["lm_head.weight"] = ("BF16", rng.standard_normal((V, H)) + shift)
    t["model.visual.patch_embed.proj.weight"] = ("BF16", rng.standard_normal((2, 2)))
    return t


def _config(n_experts=E_TOY, top_k=K_TOY) -> dict:
    return {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe",
            "tie_word_embeddings": False,
            "text_config": {"num_experts": n_experts, "num_experts_per_tok": top_k, "tie_word_embeddings": False,
                            "vocab_size": V, "hidden_size": H, "layer_types": ["linear_attention", "full_attention"]},
            "vision_config": {"depth": 1}}


def _sibling(d: Path, template: str = BODY + THINKING_DEFAULT) -> Path:
    """An instruct snapshot like Qwen3.6-35B-A3B's: tokenizer files, chat_template.jinja (thinking by default), a
    tokenizer_config.json without an embedded template."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "tokenizer.json").write_text(json.dumps({"added_tokens": [{"id": 9, "content": "<|endoftext|>"},
                                                                   {"id": 10, "content": "<|im_end|>"}],
                                                  "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}}))
    (d / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",
                                                         "response_template": {"start_anchor": "x"}}))
    (d / "chat_template.jinja").write_text(template)
    (d / "preprocessor_config.json").write_text(json.dumps({"patch_size": 16, "merge_size": 2}))
    (d / "LICENSE").write_text("Apache License 2.0")
    return d


def _base(d: Path, gdn="BF16", norm=None) -> Path:
    d.mkdir(parents=True)
    t = _toy_tensors(np.random.default_rng(0), gdn, norm)
    t["mtp.layers.0.mlp.experts.gate_up_proj"] = ("BF16", np.zeros((E_TOY, 2 * I_TOY, H)))
    _st(d / "model.safetensors", t)
    (d / "config.json").write_text(json.dumps(_config()))
    return d


def _checkpoint(d: Path, base: Path, overrides: str | None = "round", gdn_saved="BF16") -> Path:
    """A DeepSpeed/ms-swift checkpoint: trained BF16 weights (shift 0.25), args.json -> base, global_step7/, and
    fp32_overrides.safetensors: 'round' = FP32 masters that round to the saved values (as MoE run 1's epilogue wrote
    them), 'off' = masters of another step, None = no file."""
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    t = _toy_tensors(rng, gdn_saved, shift=0.25)
    _st(d / "model.safetensors", t)
    (d / "config.json").write_text(json.dumps(_config()))
    (d / "args.json").write_text(json.dumps({"model": "Qwen/Qwen3.6-35B-A3B", "model_dir": str(base)}))
    (d / "global_step7").mkdir()
    if overrides:
        ov = {}
        for n in (L.format(0) + "linear_attn.A_log", L.format(0) + "linear_attn.norm.weight"):
            saved = np.frombuffer(_raw(d, n)[1], "<u2").astype(np.uint32) << 16
            master = saved.view(np.float32) * np.float32(1 + 2 ** -12)          # rounds back to the saved BF16
            ov[n] = ("F32", master + (np.float32(0.5) if overrides == "off" else 0))
        _st(d / E.OVERRIDES, ov)
    return d


# ------------------------------------------------------------------------------------------- chat template flip
def test_non_thinking_default_flips_only_the_default():
    assert E.non_thinking_default(BODY + THINKING_DEFAULT) == BODY + NON_THINKING_DEFAULT
    assert E.non_thinking_default(BODY + NON_THINKING_DEFAULT) == BODY + NON_THINKING_DEFAULT      # already
    with pytest.raises(ValueError, match="no `if enable_thinking"):
        E.non_thinking_default(BODY)


@pytest.mark.skipif(not all((HUB / p / "chat_template.jinja").is_file() for p in Q35.values()),
                    reason="cached Qwen3.5 snapshots not present")
def test_qwen35_siblings_give_the_template_every_export_shipped():
    """The new rule (the sibling's own template, default flipped) reproduces Qwen/Qwen3.5-2B's template, which the old
    export wrote for every sibling, byte for byte."""
    two_b = (HUB / Q35["2B"] / "chat_template.jinja").read_text()
    for name, p in Q35.items():
        assert E.non_thinking_default((HUB / p / "chat_template.jinja").read_text()) == two_b, name


@pytest.mark.skipif(not (Q36 / "chat_template.jinja").is_file(), reason="Qwen3.6-35B-A3B snapshot not cached")
def test_qwen36_template_keeps_everything_but_the_default():
    from package.submission import template_relation, thinking_default
    own = (Q36 / "chat_template.jinja").read_text()
    shipped = E.non_thinking_default(own)
    assert thinking_default(own) == "thinking" and thinking_default(shipped) == "non-thinking"
    assert template_relation(shipped, own) == "thinking_default_only"
    assert hashlib.sha256(shipped.encode()).hexdigest() == SHIPPED_Q36_TEMPLATE_SHA256
    assert "{%- generation %}" in shipped and "preserve_thinking" in shipped                  # 3.6's own body kept
    assert len(shipped) == len(own) - 1                       # "is false" -> "is true", branches swapped


# ------------------------------------------------------------------------------------------------------ census
def test_census_counts_active_parameters_of_fused_experts(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    _st(d / "model.safetensors", _toy_tensors(np.random.default_rng(1)))
    (d / "config.json").write_text(json.dumps(_config()))
    c = P.census(d)
    routed = 2 * (E_TOY * 2 * I_TOY * H + E_TOY * H * I_TOY)
    assert c["moe"]["routed"] == routed and c["moe"]["router"] == 2 * E_TOY * H and c["moe"]["layers"] == 2
    assert c["active"] == c["total"] - routed * (E_TOY - K_TOY) // E_TOY and not c["moe"]["problems"]
    (d / "config.json").write_text(json.dumps(_config(n_experts=6)))          # the config disagrees with the tensors
    assert any("experts on dim 0" in p for p in P.census(d)["moe"]["problems"])
    (d / "config.json").write_text(json.dumps(_config(top_k=None)))
    assert any("not a valid top-k" in p for p in P.census(d)["moe"]["problems"])


def test_census_dense_model_has_active_equal_total_and_no_moe(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    _st(d / "model.safetensors", {"model.language_model.layers.0.mlp.gate_proj.weight": ("F32", np.ones((2, 2)))})
    c = P.census(d)
    assert c["moe"] is None and c["active"] == c["total"] == 4


def test_census_per_expert_layout_and_unknown_expert_tensors(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    t = {f"mtp.layers.0.mlp.experts.{e}.{p}.weight": ("BF16", np.ones((2, 4))) for e in range(4)
         for p in ("gate_proj", "up_proj", "down_proj")}
    t["mtp.layers.0.mlp.gate.weight"] = ("BF16", np.ones((4, 4)))
    _st(d / "model.safetensors", t)
    (d / "config.json").write_text(json.dumps(_config()))
    c = P.census(d)
    assert c["moe"]["routed"] == 4 * 3 * 8 and c["active"] == c["total"] - 96 // 2 and not c["moe"]["problems"]
    del t["mtp.layers.0.mlp.experts.3.down_proj.weight"], t["mtp.layers.0.mlp.experts.3.up_proj.weight"]
    del t["mtp.layers.0.mlp.experts.3.gate_proj.weight"]
    _st(d / "model.safetensors", t)
    assert any("per-expert tensors of 3 experts" in p for p in P.census(d)["moe"]["problems"])
    _st(d / "model.safetensors", {"model.language_model.layers.0.mlp.experts.gate_up_proj_bias": ("BF16", np.ones(2))})
    with pytest.raises(ValueError, match="unrecognised routed-expert tensor"):
        P.census(d)


def _qwen36_like(d: Path, n_experts: int, rows: int) -> Path:
    """Header-only weights with Qwen3.6-35B-A3B's shapes (MTP excluded): 40 layers of fused experts [E,1024,2048] and
    [E,2048,512] and routers [E,2048]; the other language weights (attention, GDN, norms, shared experts:
    1,410,265,728) in one tensor; untied embedding and lm_head of `rows` rows; the vision tower (446,571,248)."""
    d.mkdir(parents=True)
    t = {}
    for i in range(40):
        t[L.format(i) + "mlp.experts.gate_up_proj"] = ("BF16", (n_experts, 1024, 2048))
        t[L.format(i) + "mlp.experts.down_proj"] = ("BF16", (n_experts, 2048, 512))
        t[L.format(i) + "mlp.gate.weight"] = ("BF16", (n_experts, 2048))
    t["model.language_model.other_weights"] = ("BF16", (1_410_265_728,))
    t["model.language_model.embed_tokens.weight"] = ("BF16", (rows, 2048))
    t["lm_head.weight"] = ("BF16", (rows, 2048))
    t["model.visual.weights"] = ("BF16", (446_571_248,))
    _header_only(d / "model.safetensors", t)
    cfg = _config(n_experts, 8)
    cfg["text_config"].update(vocab_size=rows, hidden_size=2048)
    (d / "config.json").write_text(json.dumps(cfg))
    return d


@pytest.mark.parametrize("n_experts,rows,total,active,m_active,m_total", [
    (256, 248_320, 35_107_181_936, 3_901_560_176, 1.0179, 0.8171),      # the run-1 checkpoint (c_training 2.2)
    (256, 127_961, 34_614_191_472, 3_408_569_712, 1.0318, 0.8183),      # X_U, ASCII trim (addendum 1.1)
    (72, 248_320, 11_939_550_576, 3_886_486_896, 1.0183, 0.9102),       # X_P untrimmed (MS1 census)
    (72, 127_961, 11_446_560_112, 3_393_496_432, 1.0322, 0.9141),       # X_P, ASCII trim (addendum 1.1)
])
def test_census_reproduces_the_addendum_counts(tmp_path, n_experts, rows, total, active, m_active, m_total):
    c = P.census(_qwen36_like(tmp_path / "m", n_experts, rows))
    assert (c["total"], c["active"]) == (total, active) and not c["moe"]["problems"]
    t3 = P.track3_moe_check(c)
    assert round(t3["multiplier"], 4) == m_active and round(t3["multiplier_total_basis"], 4) == m_total
    assert bool(t3["problems"]) == (total > 12e9)


def test_unpruned_moe_passes_track3_only_with_a_valid_citation(tmp_path, monkeypatch):
    c = P.census(_qwen36_like(tmp_path / "m", 256, 127_961))
    docs = tmp_path / "repo" / "docs"
    docs.mkdir(parents=True)
    (docs / "office_hours_log.md").write_text(
        "# Organizer communications and rulings\n"
        "| 2026-12-22 | e-mail | MoE base | organizers (e-mail): Q1 yes, Q2 no cap, Q3 active | Yes (e-mail) | MoE |\n\n"
        "| 2026-12-20 (10:13 CET) | relay | forms | \"You can edit all aspects\" | No (relayed) | - |\n"
        "| 2026-12-04 | e-mail | base | \"Yes, that passes.\" | Yes (e-mail) | - |\n")
    (docs / "other.md").write_text("| 2026-12-22 | e-mail | x | Q1 Q2 Q3 yes | Yes (e-mail) | - |\n")
    monkeypatch.setattr(P, "REPO", tmp_path / "repo")
    assert any("total cap exceeded" in p for p in P.track3_moe_check(c)["problems"])
    ok = P.track3_moe_check(c, "docs/office_hours_log.md:2 (Q1, Q2, Q3)")
    assert not ok["problems"] and ok["waiver"]["line"] == 2 and "organizers (e-mail)" in ok["waiver"]["text"]
    for bad, why in (("docs/office_hours_log.md:3 (Q1, Q2, Q3)", "not a non-empty line"),
                     ("docs/office_hours_log.md:1 (Q1, Q2, Q3)", "not a row of the log's table"),      # the title
                     ("docs/office_hours_log.md:4 (Q1, Q2, Q3)", "not confirmed in writing"),          # a relay
                     ("docs/office_hours_log.md:5 (Q1, Q2, Q3)", "not dated 2026-12-20 or later"),     # older
                     ("docs/other.md:1 (Q1, Q2, Q3)", "is not docs/office_hours_log.md"),
                     ("docs/office_hours_log.md:2 (Q1, Q3)", "Q2"), ("the organizers said yes", "docs/<file>:<line>"),
                     ("docs/missing.md:1 Q1 Q2 Q3", "not a file under docs/"),
                     ("docs/../../etc/passwd:1 Q1 Q2 Q3", "not a file under docs/")):
        r = P.track3_moe_check(c, bad)
        assert r["waiver"] is None and any(why in p for p in r["problems"]), bad
    big_active = dict(c, active=4_000_000_001)
    assert any("active limit" in p for p in P.track3_moe_check(big_active, "docs/office_hours_log.md:2 Q1 Q2 Q3")["problems"])


# ------------------------------------------------------------------------------------------------------ export
def test_moe_export_keeps_the_base_bf16_and_does_not_apply_stale_overrides(tmp_path):
    base = _base(tmp_path / "base")
    ck = _checkpoint(tmp_path / "ck", base)
    sib = _sibling(tmp_path / "sib")
    out = tmp_path / "out"
    rep = E.export(ck, out, str(sib))
    assert rep["ok"], rep["problems"]
    ex = rep["export"]
    assert ex["fp32_overrides"]["applied"] == 0 and ex["fp32_overrides"]["not_applied"]["n"] == 2
    assert ex["fp32_overrides"]["not_applied"]["round_to_shipped"] is True
    assert ex["fp32_suffix_dtypes"] == {"linear_attn.A_log": "BF16", "linear_attn.norm.weight": "BF16"}
    # every checkpoint tensor byte for byte (the A_log / norm the trainer saved, not the FP32 masters); MTP dropped
    src = {n: _raw(ck, n) for n, *_ in iter_tensors([ck / "model.safetensors"])}
    got = {n: _raw(out, n) for n, *_ in iter_tensors(sorted(out.glob("*.safetensors")))}
    assert got == src and not any(n.startswith("mtp.") for n in got)
    side = json.loads((out / E.BASE_DTYPES).read_text())
    assert side["fp32_suffix_dtypes"] == ex["fp32_suffix_dtypes"] and side["base"] == str(base.resolve())
    assert (out / "chat_template.jinja").read_text() == BODY + NON_THINKING_DEFAULT
    tok_cfg = json.loads((out / "tokenizer_config.json").read_text())
    assert tok_cfg["padding_side"] == "left" and "chat_template" not in tok_cfg and "response_template" in tok_cfg
    assert json.loads((out / "generation_config.json").read_text()) == {"bos_token_id": 9, "eos_token_id": [10, 9],
                                                                        "pad_token_id": 9}
    assert (out / "LICENSE").read_text() == "Apache License 2.0"
    c = rep["census"]
    assert c["moe"]["num_experts"] == E_TOY and c["active"] < c["total"]
    # verify reads export_base.json: an F32 tensor where the base keeps BF16 is a problem, and without the sidecar
    # the Qwen3.5 rule (F32) applies
    (out / E.BASE_DTYPES).unlink()
    assert any("not FP32" in p for p in E.verify(out)["problems"])


def test_moe_export_refuses_overrides_of_another_step(tmp_path):
    base = _base(tmp_path / "base")
    ck = _checkpoint(tmp_path / "ck", base, overrides="off")
    with pytest.raises(ValueError, match="do not round to the checkpoint's saved values"):
        E.export(ck, tmp_path / "out", str(_sibling(tmp_path / "sib")))


def test_qwen35_rule_unchanged_overrides_applied_no_sidecar(tmp_path):
    base = _base(tmp_path / "base", gdn="F32")
    ck = _checkpoint(tmp_path / "ck", base)
    out = tmp_path / "out"
    rep = E.export(ck, out, str(_sibling(tmp_path / "sib")))
    assert rep["ok"], rep["problems"]
    assert rep["export"]["fp32_overrides"]["applied"] == 2 and rep["export"]["fp32_overrides"]["not_applied"] is None
    assert not (out / E.BASE_DTYPES).exists() and "fp32_suffix_dtypes_expected" not in rep
    dt, raw = _raw(out, L.format(0) + "linear_attn.A_log")
    assert dt == "F32" and raw == _raw_overrides(ck, L.format(0) + "linear_attn.A_log")
    (ck / E.OVERRIDES).unlink()
    with pytest.raises(ValueError, match="fp32_from_zero"):
        E.export(ck, tmp_path / "out2", str(_sibling(tmp_path / "sib")))


def _raw_overrides(ck: Path, name: str) -> bytes:
    header, base = read_header(ck / E.OVERRIDES)
    s, e = header[name]["data_offsets"]
    return (ck / E.OVERRIDES).read_bytes()[base + s: base + e]


def test_mixed_base_dtypes_apply_only_the_f32_overrides(tmp_path):
    base = _base(tmp_path / "base", gdn="F32", norm="BF16")
    ck = _checkpoint(tmp_path / "ck", base)
    out = tmp_path / "out"
    rep = E.export(ck, out, str(_sibling(tmp_path / "sib")))
    assert rep["ok"], rep["problems"]
    assert rep["export"]["fp32_overrides"]["applied"] == 1 and rep["export"]["fp32_overrides"]["not_applied"]["n"] == 1
    assert _raw(out, L.format(0) + "linear_attn.A_log")[0] == "F32"
    assert _raw(out, L.format(0) + "linear_attn.norm.weight") == _raw(ck, L.format(0) + "linear_attn.norm.weight")
    assert not (out / E._STAGED_OVERRIDES).exists()
    assert json.loads((out / E.BASE_DTYPES).read_text())["fp32_suffix_dtypes"] == {"linear_attn.A_log": "F32",
                                                                                 "linear_attn.norm.weight": "BF16"}


def test_explicit_base_must_be_a_local_directory(tmp_path):
    base = _base(tmp_path / "base")
    ck = _checkpoint(tmp_path / "ck", base)
    with pytest.raises(ValueError, match="absolute path"):
        E.export(ck, tmp_path / "out", str(_sibling(tmp_path / "sib")), base="Qwen/Qwen3.6-35B-A3B")


def test_soup_of_moe_exports_verifies_against_the_base_dtypes(tmp_path):
    from package.soup import soup
    base = _base(tmp_path / "base")
    sib = _sibling(tmp_path / "sib")
    outs = []
    for k in (1, 2):
        ck = _checkpoint(tmp_path / f"ck{k}", base)
        t = _toy_tensors(np.random.default_rng(k), shift=0.25)              # another seed: other weights
        _st(ck / "model.safetensors", t)
        (ck / E.OVERRIDES).unlink()
        E.export(ck, tmp_path / f"e{k}", str(sib))
        outs.append(tmp_path / f"e{k}")
    res = soup(outs, tmp_path / "soup")
    assert res["ok"], res["problems"]
    assert (tmp_path / "soup" / E.BASE_DTYPES).read_bytes() == (outs[0] / E.BASE_DTYPES).read_bytes()


def test_export_verify_track3_moe_limits(tmp_path, monkeypatch):
    d = _qwen36_like(tmp_path / "xu", 256, 127_961)
    (d / "tokenizer_config.json").write_text(json.dumps({"padding_side": "left"}))
    (d / "chat_template.jinja").write_text(BODY + NON_THINKING_DEFAULT)
    (d / "generation_config.json").write_text(json.dumps({"bos_token_id": 1}))
    r = E.verify(d, track=3)
    assert not r["ok"] and any("total cap exceeded" in p for p in r["problems"])
    assert r["track3"]["multiplier"] == pytest.approx(1.0318, abs=5e-5)
    docs = tmp_path / "repo" / "docs"
    docs.mkdir(parents=True)
    (docs / "office_hours_log.md").write_text("| 2026-12-22 | e-mail | MoE | written answers: Q1 yes; Q2 no cap; Q3 active "
                                              "| Yes (e-mail) | MoE |\n")
    monkeypatch.setattr(P, "REPO", tmp_path / "repo")
    r = E.verify(d, track=3, moe_answers="docs/office_hours_log.md:1 Q1 Q2 Q3")
    assert r["ok"], r["problems"]
    assert E.verify(d, track=None)["ok"]                                    # scoring exports: no Track-3 check
    xp = _qwen36_like(tmp_path / "xp", 72, 127_961)
    for f in ("tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        (xp / f).write_bytes((d / f).read_bytes())
    r = E.verify(xp, track=3)
    assert r["ok"], r["problems"]
    assert r["track3"]["multiplier"] == pytest.approx(1.0322, abs=5e-5)


# -------------------------------------------------------------------------------------------- validate_submission
def _moe_submission(tmp_path, n_experts: int, rows: int = 127_961) -> Path:
    from package import submission as S
    from tests.test_submission import _export
    out = tmp_path / "sub"
    S.build(_export(tmp_path / "export"), out, base="Qwen/Qwen3.6-35B-A3B")
    (out / "model.safetensors").unlink()
    src = _qwen36_like(tmp_path / "w", n_experts, rows)
    (out / "model.safetensors").write_bytes((src / "model.safetensors").read_bytes())
    cfg = json.loads((out / "config.json").read_text())
    cfg["text_config"].update(num_experts=n_experts, num_experts_per_tok=8, vocab_size=rows)
    cfg["tie_word_embeddings"] = cfg["text_config"]["tie_word_embeddings"] = False
    (out / "config.json").write_text(json.dumps(cfg))
    return out


def test_validate_counts_active_parameters_and_applies_the_moe_limits(tmp_path, monkeypatch):
    from package.validate_submission import validate
    out = _moe_submission(tmp_path, 256)
    r = validate(out)
    p = r["params"]
    assert (p["total"], p["active"]) == (34_614_191_472, 3_408_569_712)
    assert p["moe"]["num_experts"] == 256 and p["moe"]["top_k"] == 8
    assert p["over_27b_active"] is False and not any("over 27B" in w for w in r["warnings"])   # 34.6B total, 3.4B active
    assert p["track3_multiplier"] == pytest.approx(1.0318, abs=5e-5)
    assert p["track3_multiplier_total_basis"] == pytest.approx(0.8183, abs=5e-5) and p["track3_basis"] == "active"
    assert any("total cap exceeded" in e for e in r["errors"]) and not any("Track 3 limit:" in e for e in r["errors"])
    assert any("designate it only with the organizers' written answers" in w for w in r["warnings"])
    docs = tmp_path / "repo" / "docs"
    docs.mkdir(parents=True)
    (docs / "office_hours_log.md").write_text("| 2026-12-22 | e-mail | MoE | organizers' e-mail: Q1 yes, Q2 the cap does not "
                                              "apply, Q3 active | Yes (e-mail) | MoE |\n")
    monkeypatch.setattr(P, "REPO", tmp_path / "repo")
    r = validate(out, moe_answers="docs/office_hours_log.md:1 (Q1, Q2, Q3)")
    assert not any("cap exceeded" in e for e in r["errors"]) and r["params"]["moe_over_12b_answers"]["line"] == 1


def test_validate_pruned_moe_within_the_caps(tmp_path):
    from package.validate_submission import validate
    out = _moe_submission(tmp_path, 72)
    r = validate(out)
    assert (r["params"]["total"], r["params"]["active"]) == (11_446_560_112, 3_393_496_432)
    assert not any("cap" in e or "limit" in e or "mixture-of-experts census" in e for e in r["errors"]), r["errors"]
    assert r["params"]["track3_multiplier"] == pytest.approx(1.0322, abs=5e-5)
    cfg = json.loads((out / "config.json").read_text())
    cfg["text_config"]["num_experts"] = 256                       # the config no longer matches the sliced experts
    (out / "config.json").write_text(json.dumps(cfg))
    assert any("experts on dim 0" in e for e in validate(out)["errors"])


def test_validate_refuses_the_citation_flag_for_a_dense_model(tmp_path):
    from package import submission as S
    from package.validate_submission import validate
    from tests.test_submission import _export
    out = tmp_path / "sub"
    S.build(_export(tmp_path / "export"), out, base="Qwen/Qwen3.5-0.8B")
    r = validate(out, moe_answers="docs/office_hours_log.md:1 Q1 Q2 Q3")
    assert any("applies only to a Track-3 mixture-of-experts model" in e for e in r["errors"])
    assert "moe" not in r["params"] and r["params"]["active"] == r["params"]["total"]


# ------------------------------------------------------------------------------- tools/moe/verify_export.py
def test_verify_export_passes_a_faithful_export_and_catches_tampering(tmp_path):
    from tools.moe.verify_export import verify_export
    base = _base(tmp_path / "base")
    ck = _checkpoint(tmp_path / "ck", base)
    sib = _sibling(tmp_path / "sib")
    out = tmp_path / "out"
    E.export(ck, out, str(sib))
    c = P.census(out)
    expect = {"experts": E_TOY, "top_k": K_TOY, "total": c["total"], "active": c["active"]}
    rep = verify_export(ck, out, sib, base, expect)
    assert rep["ok"], rep["problems"]
    assert rep["tensors"]["tensors"] == rep["tensors"]["checkpoint_tensors"] and rep["tensors"]["n_dropped"] == 0
    assert set(rep["tensors"]["sha256"]) == set(rep["files"]["files"])
    assert rep["sibling_files"]["status"]["chat_template.jinja"]["relation"] == "thinking_default_only"
    assert rep["dtypes"]["export"] == {"linear_attn.A_log": ["BF16"], "linear_attn.norm.weight": ["BF16"]}
    assert not verify_export(ck, out, sib, base, dict(expect, total=1))["ok"]
    # one flipped byte in the data, an extra file, an F32-required tensor in the wrong dtype: each is caught
    shard = out / "model.safetensors"
    raw = bytearray(shard.read_bytes())
    raw[-1] ^= 1
    shard.write_bytes(bytes(raw))
    assert any("bytes differ from the checkpoint" in p for p in verify_export(ck, out, sib, base, expect)["problems"])
    raw[-1] ^= 1
    shard.write_bytes(bytes(raw))
    (out / "notes.txt").write_text("x")
    assert any("unexpected files" in p for p in verify_export(ck, out, sib, base, expect)["problems"])
    (out / "notes.txt").unlink()
    (out / E.BASE_DTYPES).write_text(json.dumps({"fp32_suffix_dtypes": {"linear_attn.A_log": "F32",
                                                                        "linear_attn.norm.weight": "BF16"}}))
    probs = verify_export(ck, out, sib, base, expect)["problems"]
    assert any("disagrees with the base's headers" in p for p in probs) and any("A_log" in p for p in probs)


def test_submission_refuses_an_moe_export_without_its_moe_recipe(tmp_path):
    """V2's finding: the dense texts would state the total as active, call the model dense and claim full fine-tuning.
    An MoE folder therefore needs an MoE recipe (moe_nonrouted or moe_heal, whose texts and checks are in
    tests/test_submission_moe.py); without one it is refused before anything is written."""
    from package.submission import build

    ex = _qwen36_like(tmp_path / "xp", 72, 127_961)
    out = tmp_path / "pkg"
    with pytest.raises(SystemExit, match="a mixture-of-experts folder needs --trainable moe_nonrouted"):
        build(ex, out, "Qwen/Qwen3.6-35B-A3B")
    assert not out.exists()
    with pytest.raises(SystemExit, match="a mixture-of-experts folder needs --trainable moe_nonrouted"):
        build(tmp_path / "other", ex, "Qwen/Qwen3.6-35B-A3B", text_only=True)    # the --text-only rewrite too
