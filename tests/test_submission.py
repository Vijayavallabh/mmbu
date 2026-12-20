"""Submission folder builder (package/submission.py) and validator (package/validate_submission.py)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import yaml

from package import submission as S
from package.validate_submission import ALLOWED_KEYS, check_yaml, validate

TEMPLATE = ("{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}"
            "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- if enable_thinking is defined and "
            "enable_thinking is true %}{{- '<think>\\n' }}{%- else %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}"
            "{%- endif %}")
# The stock Qwen/Qwen3.5-0.8B and -9B preprocessor_config.json (their image settings): at most 16,777,216 pixels, one
# visual token per 32x32 pixels, so up to 16,384 visual tokens (package.validate_submission.image_budget)
STOCK_PREPROCESSOR = {"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16,
                      "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5, 0.5, 0.5],
                      "image_std": [0.5, 0.5, 0.5], "processor_class": "Qwen3VLProcessor",
                      "image_processor_type": "Qwen2VLImageProcessorFast"}


def _write_st(path: Path, tensors: dict):
    dt = {np.dtype("float32"): "F32", np.dtype("float16"): "F16", np.dtype("int8"): "I8"}
    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        b = arr.tobytes()
        header[name] = {"dtype": dt[arr.dtype], "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    raw = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for b in blobs:
            f.write(b)


def _export(d: Path, vocab: int = 12, extra_tensors: dict | None = None) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    tensors = {"model.language_model.embed_tokens.weight": np.ones((vocab, 4), np.float16),
               "model.language_model.layers.0.linear_attn.A_log": np.array([0.5, -1.25, 3.0], np.float32),
               "model.language_model.layers.0.linear_attn.norm.weight": np.ones(4, np.float32),
               "model.language_model.layers.0.mlp.weight": np.ones((4, 4), np.float16),
               "model.visual.patch.weight": np.ones((2, 2), np.float16)}
    tensors.update(extra_tensors or {})
    _write_st(d / "model.safetensors", tensors)
    (d / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "dtype": "bfloat16",
        "eos_token_id": 10, "pad_token_id": 9, "image_token_id": 11, "tie_word_embeddings": True,
        "text_config": {"vocab_size": vocab, "num_hidden_layers": 4, "hidden_size": 4, "intermediate_size": 8,
                        "max_position_embeddings": 262144, "tie_word_embeddings": True, "eos_token_id": 9,
                        "layer_types": ["linear_attention"] * 3 + ["full_attention"]},
        "vision_config": {"depth": 1, "hidden_size": 2, "patch_size": 16, "spatial_merge_size": 2}}))
    (d / "generation_config.json").write_text(json.dumps({"bos_token_id": 9, "eos_token_id": [10, 9], "pad_token_id": 9}))
    vocab_map = {chr(97 + i): i for i in range(9)}
    (d / "tokenizer.json").write_text(json.dumps({
        "added_tokens": [{"id": 9, "content": "<|endoftext|>"}, {"id": 10, "content": "<|im_end|>"},
                         {"id": 11, "content": "<|image_pad|>"}],
        "model": {"type": "BPE", "vocab": vocab_map, "merges": []}}))
    (d / "tokenizer_config.json").write_text(json.dumps({"chat_template": TEMPLATE, "eos_token": "<|im_end|>"}))
    (d / "chat_template.jinja").write_text(TEMPLATE)
    (d / "preprocessor_config.json").write_text(json.dumps(STOCK_PREPROCESSOR, indent=4))
    (d / "export_report.json").write_text("{}")
    (d / "vocab_remap.json").write_text("{}")
    (d / "LICENSE").write_text("Apache-2.0")
    return d


@pytest.fixture
def built(tmp_path):
    exp = _export(tmp_path / "export")
    out = tmp_path / "sub"
    rep = S.build(exp, out, base="Qwen/Qwen3.5-0.8B")
    return out, rep


def test_build_writes_only_repo_files_and_validates_with_warnings(built):
    out, rep = built
    assert rep["ok"], rep["errors"]
    names = {p.name for p in out.iterdir()}
    assert {"mmbu_eval.yaml", "MMBU_EVAL.md", "model.safetensors", "config.json", "tokenizer.json",
            "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json", "generation_config.json"} <= names
    assert "export_report.json" not in names and "vocab_remap.json" not in names
    assert not any(w.startswith("PRECISION") for w in rep["warnings"])   # stock FP32 allowed (organizer reply 2026-12-04)
    assert rep["stock_fp32_tensors"] == 2 and "2026-12-04" in rep["stock_fp32_basis"]
    assert any("team_name" in w for w in rep["warnings"]) and any("MMBU_EVAL.md" in w for w in rep["warnings"])
    assert rep["params"]["total"] == 12 * 4 + 3 + 4 + 16 + 4
    final = validate(out, final=True)
    assert not final["ok"] and any("team_name" in e for e in final["errors"])
    assert not validate(out, strict_precision=True)["ok"]


def test_yaml_has_exactly_the_guide_keys_in_order_and_round_trips(built):
    out, _ = built
    text = (out / "mmbu_eval.yaml").read_text()
    cfg = yaml.safe_load(text)
    assert list(cfg) == list(ALLOWED_KEYS)
    assert cfg == dict(S.YAML_DEFAULTS)
    assert cfg["limit_mm_per_prompt"] == {"image": 1} and cfg["mm_processor_kwargs"] == {}
    assert cfg["transformers_version"] is None and cfg["enable_thinking"] is False and cfg["track"] == 3
    with pytest.raises(ValueError):
        S.render_yaml({"team_name": "x", "seed": 1})


def test_markdown_has_the_guide_sections(built):
    out, _ = built
    md = (out / "MMBU_EVAL.md").read_text()
    for s in ("Architecture summary", "Runner and versions", "processor and chat template", "Known issues",
              "GPU memory and seconds per question", "Dev-set examples"):
        assert s in md
    assert "TODO(dev-sanity)" in md and "Qwen/Qwen3.5-0.8B" in md


@pytest.mark.parametrize("patch,needle", [
    ({"seed": 0}, "not accepted"),
    ({"max_new_tokens": 5000}, "max_new_tokens"),
    ({"max_new_tokens": True}, "max_new_tokens"),
    ({"dtype": "float32"}, "dtype"),
    ({"track": "3"}, "track"),
    ({"runner": "sglang"}, "runner"),
    ({"runner": "transformers"}, "transformers_version"),
    ({"model_impl": "custom"}, "model_impl"),
    ({"chat_template": "file:../x.jinja"}, "chat_template"),
    ({"chat_template": "mine"}, "chat_template"),
    ({"enable_thinking": "no"}, "enable_thinking"),
    ({"trust_remote_code": 0}, "trust_remote_code"),
    ({"limit_mm_per_prompt": {"image": 0}}, "limit_mm_per_prompt"),
    ({"limit_mm_per_prompt": {"pdf": 1}}, "limit_mm_per_prompt"),
    ({"mm_processor_kwargs": [1]}, "mm_processor_kwargs"),
    ({"tensor_parallel_size": 0}, "tensor_parallel_size"),
    ({"max_model_len": -1}, "max_model_len"),
    ({"transformers_version": 4.57}, "transformers_version"),
])
def test_yaml_rules(tmp_path, patch, needle):
    cfg = dict(S.YAML_DEFAULTS, team_name="T042", **patch)
    errors, _ = check_yaml(cfg, tmp_path)
    assert any(needle in e for e in errors), errors


def test_yaml_missing_key_and_valid_variants(tmp_path):
    cfg = dict(S.YAML_DEFAULTS, team_name="T042")
    del cfg["tensor_parallel_size"]
    assert any("missing" in e for e in check_yaml(cfg, tmp_path)[0])
    (tmp_path / "t.jinja").write_text("x")
    ok = dict(S.YAML_DEFAULTS, team_name="T042", runner="transformers", transformers_version="4.57.1",
              chat_template="file:t.jinja", dtype="float16", enable_thinking=True, mm_processor_kwargs={"max_pixels": 1})
    assert check_yaml(ok, tmp_path) == ([], [])


def test_forbidden_files_anywhere_fail(built):
    out, _ = built
    (out / "sub").mkdir()
    (out / "sub" / "optimizer.pt").write_bytes(b"x")
    (out / "pytorch_model.bin").write_bytes(b"x")
    r = validate(out)
    assert not r["ok"] and any("forbidden" in e and "optimizer.pt" in e and "pytorch_model.bin" in e for e in r["errors"])


def test_non_bf16_tensors_and_quantization_fail(tmp_path):
    exp = _export(tmp_path / "e", extra_tensors={"model.language_model.layers.0.q_proj.weight": np.ones(4, np.float32),
                                                 "model.language_model.layers.0.k_proj.qweight": np.ones(4, np.int8)})
    rep = S.build(exp, tmp_path / "s", base="b")
    assert not rep["ok"] and any("not BF16/FP16" in e for e in rep["errors"])
    cfg = json.loads((tmp_path / "s" / "config.json").read_text())
    cfg["quantization_config"] = {"quant_method": "awq"}
    (tmp_path / "s" / "config.json").write_text(json.dumps(cfg))
    assert any("quantization" in e for e in validate(tmp_path / "s")["errors"])


def test_generation_config_vocab_and_template_checks(built):
    out, _ = built
    gen = json.loads((out / "generation_config.json").read_text())
    (out / "generation_config.json").write_text(json.dumps(dict(gen, temperature=0.6, eos_token_id=[10, 99])))
    r = validate(out)
    assert any("beyond bos/eos/pad" in e for e in r["errors"]) and any("outside the vocabulary" in e for e in r["errors"])
    cfg = json.loads((out / "config.json").read_text())
    cfg["text_config"]["vocab_size"] = 20
    (out / "config.json").write_text(json.dumps(cfg))
    assert any("embedding rows" in e for e in validate(out)["errors"])
    (out / "chat_template.jinja").unlink()
    tc = json.loads((out / "tokenizer_config.json").read_text())
    tc.pop("chat_template")
    (out / "tokenizer_config.json").write_text(json.dumps(tc))
    assert any("no chat template" in e for e in validate(out)["errors"])


def test_missing_root_files_and_markdown_sections(built):
    out, _ = built
    (out / "MMBU_EVAL.md").write_text("# notes\n")
    (out / "preprocessor_config.json").unlink()
    r = validate(out)
    assert any("misses sections" in e for e in r["errors"]) and any("preprocessor_config" in e for e in r["errors"])
    (out / "mmbu_eval.yaml").unlink()
    assert any("mmbu_eval.yaml" in e for e in validate(out)["errors"])


def test_build_refuses_non_empty_out_without_force(tmp_path, built):
    out, _ = built
    with pytest.raises(SystemExit):
        S.build(tmp_path / "export", out, base="b")
    assert S.build(tmp_path / "export", out, base="b", force=True)["ok"]
    other = tmp_path / "other"
    other.mkdir()
    (other / "keep.txt").write_text("x")
    with pytest.raises(SystemExit):
        S.build(tmp_path / "export", other, base="b", force=True)       # not a previous submission folder


def test_f32_to_bf16_rounds_to_nearest_even():
    vals = np.array([1.0, -2.5, 1 + 2 ** -8, 1 + 3 * 2 ** -8, 3.4e38, np.inf, -np.inf, 0.0, -0.0, 1e-40],
                    dtype=np.float32)
    got = np.frombuffer(S.f32_to_bf16_bytes(vals.tobytes()), dtype=np.uint16)
    assert [hex(x) for x in got] == ["0x3f80", "0xc020", "0x3f80", "0x3f82", "0x7f80", "0x7f80", "0xff80", "0x0",
                                     "0x8000", "0x1"]           # 1e-40 -> nearest bf16 subnormal
    nan = np.frombuffer(S.f32_to_bf16_bytes(np.array([np.nan], np.float32).tobytes()), dtype=np.uint16)[0]
    assert (nan & 0x7F80) == 0x7F80 and (nan & 0x7F) != 0


def test_f32_to_bf16_matches_torch():
    torch = pytest.importorskip("torch")
    x = torch.randn(10000, dtype=torch.float32) * torch.logspace(-30, 30, 10000)
    ours = np.frombuffer(S.f32_to_bf16_bytes(x.numpy().tobytes()), dtype=np.uint16)
    ref = x.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(ours, ref)


def test_cast_fp32_build_makes_every_tensor_half_precision(tmp_path):
    from package.safetensors_io import iter_tensors
    exp = _export(tmp_path / "e")
    rep = S.build(exp, tmp_path / "s", base="b", cast_fp32=True)
    assert rep["ok"] and rep["cast_fp32_tensors"] == 2 and rep["stock_fp32_tensors"] == 0
    dts = {n: dt for n, dt, *_ in iter_tensors([tmp_path / "s" / "model.safetensors"])}
    assert set(dts.values()) == {"BF16", "F16"}
    from package.safetensors_io import read_header
    h, base = read_header(tmp_path / "s" / "model.safetensors")
    m = h["model.language_model.layers.0.linear_attn.A_log"]
    with open(tmp_path / "s" / "model.safetensors", "rb") as f:
        f.seek(base + m["data_offsets"][0])
        assert np.frombuffer(f.read(6), np.uint16).tolist() == [0x3F00, 0xBFA0, 0x4040]    # 0.5, -1.25, 3.0


_ASCII_RANGES = ["U+0009-U+000D ASCII whitespace", "U+0020-U+007E printable ASCII"]
_FULL_RANGES = _ASCII_RANGES + ["U+00A0-U+00FF Latin-1 Supplement", "U+0370-U+03FF Greek and Coptic",
                                "U+2000-U+206F General Punctuation", "U+2200-U+22FF Mathematical Operators"]


@pytest.mark.parametrize("margin,ranges,present,absent", [
    ("ascii", _ASCII_RANGES, ["printable ASCII (U+0020-U+007E)", "ASCII whitespace (U+0009-U+000D)",
                              "different (smaller) tokens"],
     ["Latin-1", "Greek", "math"]),
    ("full", _FULL_RANGES, ["printable ASCII", "Latin-1 Supplement", "Greek and Coptic", "Mathematical Operators"], []),
    ("none", [], ["training and evaluation text tokenizes exactly", "different (smaller) tokens"],
     ["Latin-1", "printable ASCII"]),
])
def test_markdown_vocabulary_claim_follows_the_trim_margin(tmp_path, margin, ranges, present, absent):
    """The exact-tokenization promise in MMBU_EVAL.md must match the safety margin trim_vocab used (an ASCII-only
    trim must not claim Latin-1 / Greek / math text tokenizes as with the base tokenizer)."""
    exp = _export(tmp_path / "e")
    (exp / "trim_report.json").write_text(json.dumps({"source_rows": 248320, "kept": 127960, "margin": margin,
                                                      "margin_ranges": ranges}))
    S.build(exp, tmp_path / "s", base="b")
    md = (tmp_path / "s" / "MMBU_EVAL.md").read_text()
    vocab = next(line for line in md.splitlines() if line.startswith("- Vocabulary:"))
    assert "248,320 to 127,960 embedding rows" in vocab
    for s in present:
        assert s in vocab, (s, vocab)
    for s in absent:
        assert s not in vocab, (s, vocab)


def test_markdown_vocabulary_claim_without_margin_info_promises_only_the_corpus(tmp_path):
    exp = _export(tmp_path / "e")
    (exp / "trim_report.json").write_text(json.dumps({"source_rows": 10, "kept": 8}))
    S.build(exp, tmp_path / "s", base="b")
    vocab = next(line for line in (tmp_path / "s" / "MMBU_EVAL.md").read_text().splitlines()
                 if line.startswith("- Vocabulary:"))
    assert "Latin-1" not in vocab and "ASCII" not in vocab and "training and evaluation text" in vocab


def test_markdown_states_identity_with_a_base_snapshot(tmp_path):
    exp = _export(tmp_path / "e")
    base = tmp_path / "base"
    base.mkdir()
    (base / "chat_template.jinja").write_text(TEMPLATE)
    (base / "preprocessor_config.json").write_text(json.dumps({"patch_size": 14}))
    S.build(exp, tmp_path / "s", base="b", base_dir=base)
    md = (tmp_path / "s" / "MMBU_EVAL.md").read_text()
    assert "`chat_template.jinja` (also in `tokenizer_config.json`) is byte-identical to the base model's" in md
    assert "`preprocessor_config.json` is different from the base model's" in md


def test_markdown_runner_section_lists_every_tested_version(tmp_path):
    """MMBU_EVAL.md must name every runner version tested: the dry-run JSON's, plus --runner-note lines (e.g. a second
    vLLM version), in the 'Runner and versions tested' section, not under known issues."""
    exp = _export(tmp_path / "e")
    runtime = {"versions": {"vllm": "0.30.0", "transformers": "5.18.0", "torch": "2.13.0"}, "gpu": "H100",
               "resources": {"weights_gib": 1.3, "peak_gib": 70.0, "gpu_memory_utilization": 0.9, "n_questions": 100,
                             "s_per_q_batched": 0.05, "s_per_q_sequential": 0.2}}
    note = "Also loads and runs in vLLM 0.34.0 with the same settings."
    rep = S.build(exp, tmp_path / "s", base="b", runtime=runtime, runner_notes=[note])
    assert rep["ok"], rep["errors"]
    md = (tmp_path / "s" / "MMBU_EVAL.md").read_text()
    runner = md.split("## Runner and versions tested", 1)[1].split("\n## ", 1)[0]
    assert "vLLM 0.30.0 (transformers 5.18.0, torch 2.13.0)" in runner and f"- {note}" in runner
    assert note not in md.split("## Known issues", 1)[1]
    assert S.main(["--export", str(exp), "--out", str(tmp_path / "s2"), "--base", "b", "--runner-note", note]) == 0
    assert f"- {note}" in (tmp_path / "s2" / "MMBU_EVAL.md").read_text()


# ------------------------------------------------------------------------------------- Track 2 (untied, instruct base)
THINKING_DEFAULT_BLOCK = ("{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
                          "{%- if enable_thinking is defined and enable_thinking is false %}\n"
                          "        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- else %}\n        {{- '<think>\\n' }}\n"
                          "    {%- endif %}{%- endif %}")
NON_THINKING_DEFAULT_BLOCK = ("{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
                              "{%- if enable_thinking is defined and enable_thinking is true %}\n"
                              "        {{- '<think>\\n' }}\n    {%- else %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
                              "    {%- endif %}{%- endif %}")
BODY = "{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}"


def _untied_export(d: Path, lm_head: bool = True) -> Path:
    extra = {"lm_head.weight": np.ones((12, 4), np.float16)} if lm_head else {}
    _export(d, extra_tensors=extra)
    cfg = json.loads((d / "config.json").read_text())
    cfg["tie_word_embeddings"] = False
    cfg["text_config"]["tie_word_embeddings"] = False
    (d / "config.json").write_text(json.dumps(cfg))
    return d


def test_track2_untied_build_states_lm_head_and_counts_it(tmp_path):
    exp = _untied_export(tmp_path / "e")
    rep = S.build(exp, tmp_path / "s", base="Qwen/Qwen3.5-9B", overrides={"track": 2})
    assert rep["ok"], rep["errors"]
    md = (tmp_path / "s" / "MMBU_EVAL.md").read_text()
    total = 12 * 4 + 3 + 4 + 16 + 4 + 12 * 4
    assert rep["params"]["total"] == total and rep["params"]["by_component"]["lm_head"] == 48
    assert "separate matrices (`tie_word_embeddings: false`)" in md and "are tied" not in md
    assert f"- Parameters: {total:,} total, {total:,} active (dense; untied: input embedding and output projection " \
           "each counted): language 23, embedding 48, output projection (`lm_head`) 48, vision 4." in md
    assert "track3_multiplier" not in rep["params"] and rep["params"]["over_27b_active"] is False
    assert yaml.safe_load((tmp_path / "s" / "mmbu_eval.yaml").read_text())["track"] == 2


def test_track3_build_keeps_the_multiplier_and_tied_wording(built):
    out, rep = built
    md = (out / "MMBU_EVAL.md").read_text()
    assert "track3_multiplier" in rep["params"] and "Input and output embeddings are tied" in md
    assert "(dense; tied embedding counted once): language 23, embedding 48, vision 4." in md
    assert "lm_head" not in md


def test_untied_model_without_lm_head_fails_validation(tmp_path):
    exp = _untied_export(tmp_path / "e", lm_head=False)
    rep = S.build(exp, tmp_path / "s", base="b", overrides={"track": 2})
    assert not rep["ok"] and any("without lm_head" in e for e in rep["errors"])


def test_over_27b_active_is_a_warning(built):
    out, _ = built
    header = {"model.language_model.layers.0.mlp.weight": {"dtype": "BF16", "shape": [27_000_000_001],
                                                           "data_offsets": [0, 54_000_000_002]}}
    raw = json.dumps(header).encode()
    (out / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)      # header only: census reads headers
    cfg = yaml.safe_load((out / "mmbu_eval.yaml").read_text())
    (out / "mmbu_eval.yaml").write_text(S.render_yaml(dict(cfg, track=2)))
    r = validate(out)
    assert r["params"]["over_27b_active"] is True and any("over 27B active" in w for w in r["warnings"])


def test_template_relation_and_thinking_default():
    base, ours = BODY + THINKING_DEFAULT_BLOCK, BODY + NON_THINKING_DEFAULT_BLOCK
    assert S.template_relation(ours, ours) == "identical"
    assert S.template_relation(ours, base) == "thinking_default_only"
    assert S.thinking_default(base) == "thinking" and S.thinking_default(ours) == "non-thinking"
    assert S.thinking_default(BODY) is None
    assert S.template_relation(ours.replace("<|im_end|>", "<|end|>"), base) == "different"          # body changed
    assert S.template_relation(ours.replace("<think>\\n'", "<think>\\n\\n'"), base) == "different"    # true branch changed
    assert S.template_relation(BODY, base) == "different"


def test_base_comparison_states_the_thinking_default_and_other_files(tmp_path):
    exp = _untied_export(tmp_path / "e")
    (exp / "chat_template.jinja").write_text(BODY + NON_THINKING_DEFAULT_BLOCK)
    (exp / "tokenizer_config.json").write_text(json.dumps({"chat_template": BODY + NON_THINKING_DEFAULT_BLOCK,
                                                           "eos_token": "<|im_end|>", "padding_side": "left"}))
    base = tmp_path / "base"
    base.mkdir()
    (base / "chat_template.jinja").write_text(BODY + THINKING_DEFAULT_BLOCK)
    (base / "tokenizer_config.json").write_text(json.dumps({"chat_template": BODY + THINKING_DEFAULT_BLOCK,
                                                            "eos_token": "<|im_end|>"}))
    for n in ("preprocessor_config.json", "tokenizer.json"):
        (base / n).write_bytes((exp / n).read_bytes())
    same = S.compare_with_base(exp, base)
    assert same["chat_template.jinja"] == {"status": "thinking_default_only", "default": "non-thinking",
                                           "base_default": "thinking"}
    assert same["tokenizer_config.json"] == {"status": "different", "keys": ["chat_template", "padding_side"]}
    assert same["tokenizer.json"]["status"] == "identical" and same["vocab.json"]["status"] == "absent"
    S.build(exp, tmp_path / "s", base="Qwen/Qwen3.5-9B", overrides={"track": 2}, base_dir=base)
    md = (tmp_path / "s" / "MMBU_EVAL.md").read_text()
    assert ("is the base model's Qwen3.5 template with one change, the default used when `enable_thinking` is not "
            "passed (non-thinking here, thinking in the base)") in md
    assert "`preprocessor_config.json` is byte-identical to the base model's" in md
    assert ("- Other tokenizer and processor files: byte-identical to the base model's: `tokenizer.json`; "
            "`tokenizer_config.json` differs in `chat_template`, `padding_side`.") in md


def test_runner_notes_are_listed(tmp_path):
    exp = _export(tmp_path / "e")
    S.build(exp, tmp_path / "s", base="b", runner_notes=["Also loaded with vLLM 0.34.0."])
    md = (tmp_path / "s" / "MMBU_EVAL.md").read_text()
    runner = md.split("## Runner and versions tested")[1].split("## ")[0]
    assert "- Also loaded with vLLM 0.34.0." in runner


# ------------------------------------------------------------------- MMBU_EVAL.md: measured numbers and known issues
def _dry(**kw) -> dict:
    """A dry_run.json as package.dry_run writes it (vLLM 0.30.0 defaults, 1,000 + 600 requests)."""
    run = {"versions": {"vllm": "0.30.0", "transformers": "5.18.0", "torch": "2.13.0"}, "gpu": "NVIDIA H100 80GB HBM3",
           "engine_args": {"model": "/x", "dtype": "bfloat16"}, "engine_memory": {"gpu_memory_utilization": 0.92,
                                                                                "extensible_kv_cache": None},
           "n_pass1": 1000, "n_pass2": 600, "env": {"VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_NO_USAGE_STATS": "1"},
           "timing": {"pass1_s_per_request_sequential_max": 0.21, "pass2_s_per_request_sequential_max": 0.3},
           "sequential": {"n_pass1": 50, "n_pass2": 50, "batched_equals_one_at_a_time_pass1": "48/50",
                          "batched_equals_one_at_a_time_pass2": "47/50"},
           "memory_mib": {"peak": 76667, "own_processes_peak": 76650, "other_processes_peak": 0},
           "resources": {"weights_gib": 1.36, "peak_gib": 74.9, "own_processes_peak_gib": 74.9,
                         "gpu_memory_utilization": 0.92, "gpu_memory_utilization_set_by": "vLLM default",
                         "n_requests": 1600, "s_per_q_batched": 0.012, "s_per_q_sequential": 0.276}}
    for k, v in kw.items():
        run[k] = v
    return run


def _section(md: str, title: str) -> str:
    return md.split(f"## {title}", 1)[1].split("\n## ", 1)[0]


def test_markdown_resources_state_the_resolved_fraction_and_count_requests(tmp_path):
    S.build(_export(tmp_path / "e"), tmp_path / "s", base="b", runtime=_dry())
    md = (tmp_path / "s" / "MMBU_EVAL.md").read_text()
    res = _section(md, "Expected GPU memory and seconds per question")
    assert "vLLM's default `gpu_memory_utilization`, which resolved to 0.92" in res
    assert "1,000 Pass-1 + 600 Pass-2 requests" in res and "questions)" not in res and "(0.9)" not in md
    assert "74.9 GiB on the device (74.9 GiB in our vLLM processes; no other process on that GPU)" in res
    assert "Seconds per question (one Pass-1 plus one Pass-2 request) on 1x NVIDIA H100 80GB HBM3: 0.012 s batched" in res
    assert ("0.276 s one request at a time (mean over the first 50 Pass-1 and 50 Pass-2 requests; slowest Pass-1 "
            "request 0.21 s, slowest Pass-2 request 0.3 s)") in res
    runner = _section(md, "Runner and versions tested")
    assert "`VLLM_USE_FLASHINFER_SAMPLER=0` (greedy decoding does not use that sampler)" in runner
    assert "`VLLM_NO_USAGE_STATS=1` (no usage statistics)" in runner


def test_markdown_never_repeats_an_unrecorded_memory_fraction(tmp_path):
    old = _dry(engine_memory=None, resources={"weights_gib": 1.36, "peak_gib": 74.9,
                                              "gpu_memory_utilization": "vLLM default (0.9)", "n_questions": 1600,
                                              "s_per_q_batched": 0.012, "s_per_q_sequential": 0.276})
    S.build(_export(tmp_path / "e"), tmp_path / "s", base="b", runtime=old)
    md = (tmp_path / "s" / "MMBU_EVAL.md").read_text()
    assert "did not record the value it resolved to" in md and "0.9)" not in md and "1600 questions" not in md


def test_markdown_lower_memory_runs_state_their_own_latency(tmp_path):
    low = _dry(engine_args={"gpu_memory_utilization": 0.2}, engine_memory={"gpu_memory_utilization": 0.2},
               n_pass1=50, n_pass2=50, resources={"weights_gib": 1.36, "peak_gib": 16.8, "own_processes_peak_gib": 16.8,
                                                  "s_per_q_batched": 0.029, "s_per_q_sequential": 0.33})
    S.build(_export(tmp_path / "e"), tmp_path / "s", base="b", runtime=_dry(), extra_runs=[low])
    res = _section((tmp_path / "s" / "MMBU_EVAL.md").read_text(), "Expected GPU memory and seconds per question")
    line = next(x for x in res.splitlines() if "`gpu_memory_utilization=0.2` (set by us)" in x)
    assert "50 Pass-1 + 50 Pass-2 requests" in line and "peak 16.8 GiB on the device" in line
    assert "0.029 s per question batched" in line and "0.33 s one request at a time" in line
    assert "0.276 s one request at a time in the run above" in line and "same speed" not in res


def test_markdown_standard_known_issues(tmp_path):
    exp = _export(tmp_path / "e")
    (exp / "preprocessor_config.json").write_text(json.dumps({"size": {"longest_edge": 16777216, "shortest_edge": 65536},
                                                              "patch_size": 16, "merge_size": 2}))
    S.build(exp, tmp_path / "s", base="b", runtime=_dry())
    issues = _section((tmp_path / "s" / "MMBU_EVAL.md").read_text(), "Known issues and workarounds")
    assert "two batched runs with identical settings can return different replies" in issues
    assert "compare the parsed answers and metadata values, not the raw text" in issues
    assert "identical for 48 of 50 Pass-1 and 47 of 50 Pass-2 requests" in issues
    assert "vLLM 0.19.1" in issues and "`gdn_prefill_backend='triton'`" in issues and "vLLM 0.30.0" in issues
    # the largest image against max_model_len 32,768 (tests/test_image_budget.py has the full texts)
    assert ("- Very large images: the processor resizes an image to at most 16,777,216 pixels (`size.longest_edge` in "
            "`preprocessor_config.json`), that is at most 16,384 visual tokens (32x32 pixels per token), and "
            "`max_model_len` is 32,768. With an image of that size and the full 4,096 new tokens, 12,288 tokens") in issues
    assert "megapixels" not in issues and "rejects" not in issues
    (exp / "preprocessor_config.json").write_text(json.dumps({"size": {"longest_edge": 1048576}, "patch_size": 16,
                                                              "merge_size": 2}))
    S.build(exp, tmp_path / "s2", base="b", runtime=_dry())
    issues = _section((tmp_path / "s2" / "MMBU_EVAL.md").read_text(), "Known issues and workarounds")
    assert "at most 1,024 visual tokens" in issues and "27,648 tokens of the context remain" in issues


def test_markdown_lists_every_config_and_generation_config_deviation(tmp_path):
    exp = _export(tmp_path / "e")
    base = tmp_path / "base"
    base.mkdir()
    cfg = json.loads((exp / "config.json").read_text())
    stock = json.loads(json.dumps(cfg))
    del stock["dtype"]
    stock["text_config"]["use_cache"] = True
    stock["text_config"]["vocab_size"] = 248320
    stock["transformers_version"] = "4.57.0.dev0"
    (base / "config.json").write_text(json.dumps(stock))
    S.build(exp, tmp_path / "s", base="b", base_dir=base)
    arch = _section((tmp_path / "s" / "MMBU_EVAL.md").read_text(), "Architecture summary and relation to the base model")
    line = next(x for x in arch.splitlines() if x.startswith("- `config.json` differs"))
    assert "in 4 keys" in line and '`dtype` added (`"bfloat16"`)' in line
    assert "`text_config.use_cache` removed (base `true`)" in line and "`text_config.vocab_size` `248320` -> `12`" in line
    assert '`transformers_version` removed (base `"4.57.0.dev0"`)' in line
    gen = next(x for x in arch.splitlines() if x.startswith("- `generation_config.json`"))
    assert "is added (the base repository has none)" in gen and '"eos_token_id": [10, 9]' in gen
    assert "9 = `<|endoftext|>`" in gen and "10 = `<|im_end|>`" in gen
    (base / "config.json").write_text((exp / "config.json").read_text())
    (base / "generation_config.json").write_text(json.dumps({"bos_token_id": 9, "eos_token_id": 10}))
    S.build(exp, tmp_path / "s2", base="b", base_dir=base)
    arch = _section((tmp_path / "s2" / "MMBU_EVAL.md").read_text(), "Architecture summary and relation to the base model")
    assert "- `config.json` is identical to the base model's, key by key." in arch
    assert "`eos_token_id` `10` -> `[10, 9]`" in arch and "`pad_token_id` added (`9`)" in arch


def test_markdown_without_base_snapshot_leaves_a_todo_for_the_config_comparison(built):
    out, _ = built
    md = (out / "MMBU_EVAL.md").read_text()
    assert "TODO: compare them with the base model's" in md


def test_cli_extra_dry_run_json(tmp_path):
    exp = _export(tmp_path / "e")
    main_run, low = tmp_path / "main.json", tmp_path / "low.json"
    main_run.write_text(json.dumps(_dry()))
    low.write_text(json.dumps(_dry(engine_args={"gpu_memory_utilization": 0.55}, engine_memory={"gpu_memory_utilization": 0.55})))
    assert S.main(["--export", str(exp), "--out", str(tmp_path / "s"), "--base", "b", "--dry-run-json", str(main_run),
                   "--extra-dry-run-json", str(low)]) == 0
    assert "`gpu_memory_utilization=0.55` (set by us)" in (tmp_path / "s" / "MMBU_EVAL.md").read_text()


def test_markdown_other_files_line_stays_short_for_a_trimmed_vocabulary(tmp_path):
    """A trimmed vocabulary differs from the base in every vocab.json key: the bullet must not list them (an rc1b
    preview listed 120k tokens in one 2.8 MB line)."""
    exp = _export(tmp_path / "e")
    (exp / "trim_report.json").write_text(json.dumps({"source_rows": 5000, "kept": 12, "margin": "ascii",
                                                      "margin_ranges": ["U+0020-U+007E printable ASCII"]}))
    (exp / "vocab.json").write_text(json.dumps({chr(97 + i): i for i in range(9)}))
    (exp / "merges.txt").write_text("#version: 0.2\n")
    base = tmp_path / "base"
    base.mkdir()
    (base / "vocab.json").write_text(json.dumps({f"tok{i}": i for i in range(5000)}))
    (base / "merges.txt").write_text("#version: 0.2\na b\n")
    tc = json.loads((exp / "tokenizer_config.json").read_text())
    (base / "tokenizer_config.json").write_text(json.dumps(dict(tc, **{f"k{i}": i for i in range(20)})))
    S.build(exp, tmp_path / "s", base="b", base_dir=base)
    md = (tmp_path / "s" / "MMBU_EVAL.md").read_text()
    line = next(x for x in md.splitlines() if x.startswith("- Other tokenizer and processor files"))
    assert "`vocab.json` rebuilt for the reduced vocabulary" in line and "`merges.txt` rebuilt" in line
    assert "`tokenizer_config.json` differs in 20 top-level keys" in line and len(line) < 400
    assert max(len(x) for x in md.splitlines()) < 4000


def test_runner_line_names_a_memory_fraction_set_by_the_dry_run(tmp_path):
    run = _dry(engine_args={"gpu_memory_utilization": 0.5}, engine_memory={"gpu_memory_utilization": 0.5})
    S.build(_export(tmp_path / "e"), tmp_path / "s", base="b", runtime=run)
    runner = _section((tmp_path / "s" / "MMBU_EVAL.md").read_text(), "Runner and versions tested")
    assert "vLLM's default engine arguments otherwise except `gpu_memory_utilization=0.5`" in runner
    S.build(_export(tmp_path / "e2"), tmp_path / "s2", base="b", runtime=_dry())
    runner = _section((tmp_path / "s2" / "MMBU_EVAL.md").read_text(), "Runner and versions tested")
    assert "default engine arguments otherwise;" in runner and "except" not in runner


# ----------------------------------------------------- partial fine-tuning: train/sft.sh TRAINABLE=mlp_gate_up (--trainable)
GATE, UP, DOWN = (f"model.language_model.layers.{{}}.mlp.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj"))
NORM = "model.language_model.layers.0.linear_attn.norm.weight"


def _mlp_tensors(layers) -> dict:
    return {n.format(i): np.full((4, 4), i + 1, np.float16) for i in layers for n in (GATE, UP, DOWN)}


def _read_st(path: Path) -> dict:
    from package.safetensors_io import read_header
    header, start = read_header(path)
    raw = path.read_bytes()
    dt = {"F16": np.float16, "F32": np.float32, "I8": np.int8}
    return {n: np.frombuffer(raw[start + m["data_offsets"][0]:start + m["data_offsets"][1]], dt[m["dtype"]])
            .reshape(m["shape"]) for n, m in header.items()}


def _base_for(exp: Path, base: Path, differ, drop=(), extra: dict | None = None) -> Path:
    """A base snapshot of the export: the same tensors except that those in `differ` hold other values and those in
    `drop` are missing, plus an MTP tensor (the stock checkpoints' MTP head, which packages leave out) and `extra`."""
    t = {n: (a + 1 if n in differ else a) for n, a in _read_st(exp / "model.safetensors").items() if n not in drop}
    t["mtp.fc.weight"] = np.ones((2, 2), np.float16)
    t.update(extra or {})
    base.mkdir(parents=True, exist_ok=True)
    _write_st(base / "model.safetensors", t)
    for n in ("config.json", "LICENSE"):
        (base / n).write_bytes((exp / n).read_bytes())
    return base


def _scope(layers) -> list[str]:
    return [n.format(i) for i in layers for n in (GATE, UP)]


@pytest.mark.parametrize("layers,differ,where,found,n_identical", [
    ((0, 1, 2, 3), _scope((0, 1, 2, 3)), "in each of its 4 layers: 8 tensors, 128 parameters",
     "exactly these tensors differ from it", 9),
    ((0, 1), _scope((0, 1)), "in 2 of its 4 layers: 4 tensors, 64 parameters", "exactly these tensors differ from it", 7),
    ((0, 1, 2, 3), _scope((0,)), "in each of its 4 layers: 8 tensors, 128 parameters",
     "2 of these 8 tensors differ from it", 15),
])
def test_mlp_gate_up_texts_state_the_trained_weights_checked_against_the_base(tmp_path, layers, differ, where, found,
                                                                              n_identical):
    exp = _export(tmp_path / "e", extra_tensors=_mlp_tensors(layers))
    base = _base_for(exp, tmp_path / "base", differ)
    rep = S.build(exp, tmp_path / "s", base="Qwen/Qwen3.5-9B", overrides={"track": 2}, base_dir=base,
                  trainable="mlp_gate_up")
    assert rep["ok"], rep["errors"]
    t = rep["trained"]
    assert (t["trainable"], t["changed"], t["identical"], t["base_only"]) == ("mlp_gate_up", len(differ), n_identical,
                                                                              ["mtp.fc.weight"])
    assert t["tensors"] == 5 + 3 * len(layers) and t["layers_total"] == 4 and t["scope_layers"] == len(layers)
    md = (tmp_path / "s" / "MMBU_EVAL.md").read_text()
    line = next(x for x in md.splitlines() if x.startswith("- Weights:"))
    assert line == ("- Weights: fine-tuned from the base, training only the language model's MLP gate and up projections "
                    f"(`mlp.gate_proj.weight` and `mlp.up_proj.weight` {where}); every other weight stayed frozen. "
                    f"Checked tensor by tensor against the base checkpoint: {found}, and the other {n_identical} "
                    "tensors are byte-identical to it. The multi-token-prediction (MTP) head of the base checkpoint is "
                    "not included (the harness never uses it).")
    card = (tmp_path / "s" / "README.md").read_text()
    n_layers = where.split(":")[0]
    params = where.split(", ")[-1]
    assert (f"- Changes: only the language model's MLP gate and up projections were fine-tuned: the `gate_proj` and "
            f"`up_proj` weights {n_layers}, {params} (supervised fine-tuning); every other weight is the base model's, "
            "unchanged (checked tensor by tensor against the base checkpoint); the multi-token-prediction head of the "
            "base checkpoint is not included.") in card
    assert "the weights were fine-tuned" not in card
    assert not validate(tmp_path / "s")["errors"]


def test_default_recipe_keeps_the_all_weights_wording(tmp_path):
    exp = _export(tmp_path / "e", extra_tensors=_mlp_tensors((0,)))
    base = _base_for(exp, tmp_path / "base", _scope((0,)) + [DOWN.format(0), NORM])
    rep = S.build(exp, tmp_path / "s", base="b", base_dir=base)          # trainable "all": no tensor check
    assert rep["ok"] and rep["trained"] is None
    assert "- Changes: the weights were fine-tuned (supervised fine-tuning);" in (tmp_path / "s" / "README.md").read_text()
    assert "- Weights: fine-tuned from the base. The multi-token" in (tmp_path / "s" / "MMBU_EVAL.md").read_text()


@pytest.mark.parametrize("differ,drop,extra,needle", [
    (_scope((0, 1)) + [DOWN.format(0)], (), None, r"1 tensor\(s\) that the recipe does not train differ .*down_proj"),
    (_scope((0, 1)) + [NORM], (), None, r"does not train differ .*linear_attn\.norm\.weight"),   # a rounded frozen tensor
    ([], (), None, "no tensor differs from the base"),
    (_scope((0, 1)), (DOWN.format(1),), None, r"1 tensor\(s\) that the base does not have, e\.g\. \['model\.language"),
    (_scope((0, 1)), (), {"model.visual.merger.weight": np.ones(2, np.float16)},
     r"base tensor\(s\) other than the MTP head's are missing, e\.g\. \['model\.visual\.merger\.weight'\]"),
])
def test_mlp_gate_up_refuses_a_statement_the_weights_do_not_support(tmp_path, differ, drop, extra, needle):
    exp = _export(tmp_path / "e", extra_tensors=_mlp_tensors((0, 1)))
    base = _base_for(exp, tmp_path / "base", differ, drop=drop, extra=extra)
    with pytest.raises(SystemExit, match=needle):
        S.build(exp, tmp_path / "s", base="b", overrides={"track": 2}, base_dir=base, trainable="mlp_gate_up")
    assert not (tmp_path / "s" / "README.md").exists()


def test_mlp_gate_up_refuses_cast_fp32_tensors(tmp_path):
    """--cast-fp32 rounds the frozen FP32 tensors: they then differ from the base, so 'every other weight is the base
    model's' would be false."""
    exp = _export(tmp_path / "e", extra_tensors=_mlp_tensors((0,)))
    base = _base_for(exp, tmp_path / "base", _scope((0,)))
    with pytest.raises(SystemExit, match=r"2 tensor\(s\) that the recipe does not train differ .*A_log"):
        S.build(exp, tmp_path / "s", base="b", base_dir=base, trainable="mlp_gate_up", cast_fp32=True)


def test_mlp_gate_up_needs_the_base_snapshot_and_a_known_recipe(tmp_path):
    exp = _export(tmp_path / "e", extra_tensors=_mlp_tensors((0,)))
    with pytest.raises(SystemExit, match="needs --base-dir"):
        S.build(exp, tmp_path / "s", base="b", trainable="mlp_gate_up")
    assert not (tmp_path / "s").exists()                                 # refused before anything is written
    with pytest.raises(SystemExit, match="trainable must be one of"):
        S.build(exp, tmp_path / "s", base="b", trainable="lora")
    with pytest.raises(SystemExit) as e:
        S.main(["--export", str(exp), "--out", str(tmp_path / "s"), "--base", "b", "--trainable", "mlp_gate_up"])
    assert e.value.code == 2 and not (tmp_path / "s").exists()


def test_mlp_gate_up_cli_and_text_only_rewrite_recheck_the_weights(tmp_path):
    exp = _export(tmp_path / "e", extra_tensors=_mlp_tensors((0, 1, 2, 3)))
    base = _base_for(exp, tmp_path / "base", _scope((0, 1, 2, 3)))
    args = ["--export", str(exp), "--out", str(tmp_path / "s"), "--base", "b", "--track", "2", "--base-dir", str(base),
            "--trainable", "mlp_gate_up"]
    assert S.main(args) == 0
    card = tmp_path / "s" / "README.md"
    assert "only the language model's MLP gate and up projections were fine-tuned" in card.read_text()
    card.write_text("stale\n")
    rep = S.build(exp, tmp_path / "s", base="b", overrides={"track": 2}, base_dir=base, trainable="mlp_gate_up",
                  text_only=True)
    assert rep["ok"] and rep["trained"]["changed"] == 8 and "only the language model's MLP" in card.read_text()
    _base_for(exp, tmp_path / "base", _scope((0, 1, 2, 3)) + [DOWN.format(3)])     # the base no longer supports it
    with pytest.raises(SystemExit, match="down_proj"):
        S.build(exp, tmp_path / "s", base="b", overrides={"track": 2}, base_dir=base, trainable="mlp_gate_up",
                text_only=True)


def test_mlp_gate_up_scope_is_the_training_recipes_regex():
    """The card's statement covers exactly the weights train/trainable_args.sh trains (ms-swift's
    trainable_parameters_regex, applied with re.search; the pattern is anchored at both ends)."""
    import subprocess

    from package import model_card as M
    repo = Path(__file__).resolve().parents[1]
    res = subprocess.run(["bash", "-c", 'source train/trainable_args.sh; printf "%s" "$MLP_GATE_UP_REGEX"'], cwd=repo,
                         capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert res.returncode == 0 and res.stdout, res.stderr
    assert M.TRAINABLE_SCOPES["mlp_gate_up"]["pattern"].pattern == res.stdout
    assert set(S.TRAINABLE_CHOICES) == {"all"} | set(M.TRAINABLE_SCOPES) | set(M.MOE_SCOPES)   # MoE: test_submission_moe


def test_trained_change_wording_with_a_teacher_and_unknown_layer_count():
    from package import model_card as M
    t = {"trainable": "mlp_gate_up", "scope_layers": 2, "layers_total": None, "scope_params": 1234}
    assert M.scope_layers(t) == "in 2 layers"
    assert M.trained_change(t, teacher="T") == (
        "only the language model's MLP gate and up projections were fine-tuned: the `gate_proj` and `up_proj` weights in "
        "2 layers, 1,234 parameters (supervised fine-tuning, then knowledge distillation; see Training data); every "
        "other weight is the base model's, unchanged (checked tensor by tensor against the base checkpoint)")
    assert M.scope_layers(dict(t, layers_total=2)) == "in each of its 2 layers"
    assert M.scope_layers(dict(t, scope_layers=1, layers_total=2)) == "in 1 of its 2 layers"
