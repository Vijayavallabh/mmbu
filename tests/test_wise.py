"""package.wise: WiSE-FT interpolation between a base checkpoint and a fine-tuned export, on synthetic safetensors
(a base with one file plus an MTP tensor, a fine-tuned export with two shards and an index, as stock Qwen3.5-9B and our
export differ)."""
import json
import struct

import numpy as np
import pytest

from package import soup as S
from package import wise as W
from package.safetensors_io import read_header

UP = "model.language_model.layers.0.mlp.up_proj.weight"
ALOG = "model.language_model.layers.0.linear_attn.A_log"
IDS = "position_ids"
MTP = "mtp.fc.weight"


def _write(path, tensors):
    header, off, blobs = {}, 0, []
    for n in sorted(tensors):
        dt, shape, raw = tensors[n]
        header[n] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    h = json.dumps(header).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def _read(path, name):
    header, base = read_header(path)
    m = header[name]
    raw = path.read_bytes()[base + m["data_offsets"][0]: base + m["data_offsets"][1]]
    if m["dtype"] == "BF16":
        return S.bf16_to_f64(raw)
    return np.frombuffer(raw, dtype={"F32": "<f4", "I64": "<i8"}[m["dtype"]])


def _pair(tmp_path, rng, ft_shape=(4, 3), ft_ids=(7, 9)):
    b, f = tmp_path / "base", tmp_path / "ft"
    b.mkdir(); f.mkdir()
    wb, wf = rng.normal(size=12), rng.normal(size=int(np.prod(ft_shape)))
    ab, af = rng.normal(size=4), rng.normal(size=4)
    _write(b / "model.safetensors-00001-of-00001.safetensors", {
        UP: ("BF16", [4, 3], S.f64_to_bf16(wb)), ALOG: ("F32", [4], ab.astype("<f4").tobytes()),
        IDS: ("I64", [2], np.array((7, 9), dtype="<i8").tobytes()), MTP: ("BF16", [2], S.f64_to_bf16(rng.normal(size=2)))})
    _write(f / "model-00001-of-00002.safetensors", {UP: ("BF16", list(ft_shape), S.f64_to_bf16(wf))})
    _write(f / "model-00002-of-00002.safetensors", {ALOG: ("F32", [4], af.astype("<f4").tobytes()),
                                                    IDS: ("I64", [2], np.array(ft_ids, dtype="<i8").tobytes())})
    (f / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {UP: "model-00001-of-00002.safetensors"}}))
    (f / "tokenizer.json").write_text('{"tok": 1}')
    (f / "export_report.json").write_text('{"ok": true}')
    return b, f, S.bf16_to_f64(S.f64_to_bf16(wb)), S.bf16_to_f64(S.f64_to_bf16(wf)), \
        ab.astype(np.float32).astype(np.float64), af.astype(np.float32).astype(np.float64)


OK = lambda out, track=None: {"census": {"total": 18}, "fp32_tensors": 1, "problems": [], "ok": True}


@pytest.mark.parametrize("alpha", [0.25, 0.5, 0.75])
def test_interpolates_each_tensor_and_keeps_the_export_layout(tmp_path, alpha):
    b, f, wb, wf, ab, af = _pair(tmp_path, np.random.default_rng(0))
    res = W.wise(b, f, alpha, tmp_path / "out", track=2, verify=OK)
    out = tmp_path / "out"
    assert res["ok"] and res["base_only_ignored"] == 1
    assert sorted(p.name for p in out.glob("*.safetensors")) == ["model-00001-of-00002.safetensors",
                                                                "model-00002-of-00002.safetensors"]
    want = S.bf16_to_f64(S.f64_to_bf16((1 - alpha) * wb + alpha * wf))
    assert np.array_equal(_read(out / "model-00001-of-00002.safetensors", UP), want)
    assert np.array_equal(_read(out / "model-00002-of-00002.safetensors", ALOG),
                          ((1 - alpha) * ab + alpha * af).astype(np.float32))
    assert list(_read(out / "model-00002-of-00002.safetensors", IDS)) == [7, 9]
    assert MTP not in read_header(out / "model-00001-of-00002.safetensors")[0]
    assert (out / "tokenizer.json").read_text() == '{"tok": 1}'
    assert (out / "model.safetensors.index.json").exists()
    rep = json.loads((out / "wise_report.json").read_text())
    assert rep["alpha"] == alpha and rep["base_only_tensors_ignored"] == [MTP]


def test_refuses_a_shape_mismatch_differing_integers_and_bad_alpha(tmp_path):
    (tmp_path / "a").mkdir()
    b, f, *_ = _pair(tmp_path / "a", np.random.default_rng(1), ft_shape=(3, 4))
    with pytest.raises(ValueError):
        W.wise(b, f, 0.5, tmp_path / "out1", verify=OK)
    (tmp_path / "c").mkdir()
    b, f, *_ = _pair(tmp_path / "c", np.random.default_rng(2), ft_ids=(7, 8))
    with pytest.raises(ValueError):
        W.wise(b, f, 0.5, tmp_path / "out2", verify=OK)
    for alpha in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError):
            W.wise(b, f, alpha, tmp_path / "out3", verify=OK)


def test_refuses_a_fine_tuned_tensor_the_base_lacks(tmp_path):
    b, f, *_ = _pair(tmp_path, np.random.default_rng(3))
    _write(f / "model-00003-of-00003.safetensors", {"lm_head.weight": ("BF16", [2], S.f64_to_bf16(np.ones(2)))})
    with pytest.raises(ValueError):
        W.wise(b, f, 0.5, tmp_path / "out", verify=OK)
