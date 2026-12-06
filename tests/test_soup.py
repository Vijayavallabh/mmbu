"""package.soup: uniform weight average of exports, on synthetic safetensors files (no model is read)."""
import json
import struct

import numpy as np
import pytest

import package.export
from package import soup as S
from package.safetensors_io import read_header


def _write(path, tensors):
    """tensors: {name: (dtype, shape, raw bytes)} -> a safetensors file."""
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


def _export(d, k, rng, tok=b'{"tok": 1}', ids=(7, 9), shape=(5, 3)):
    d.mkdir()
    w = rng.normal(size=int(np.prod(shape)))
    a = rng.normal(size=4)
    _write(d / "model.safetensors", {
        "model.language_model.layers.0.mlp.up_proj.weight": ("BF16", list(shape), S.f64_to_bf16(w)),
        "model.language_model.layers.0.linear_attn.A_log": ("F32", [4], a.astype("<f4").tobytes()),
        "position_ids": ("I64", [2], np.array(ids, dtype="<i8").tobytes())})
    (d / "config.json").write_text('{"model_type": "qwen3_5"}')
    (d / "tokenizer.json").write_bytes(tok)
    (d / "export_report.json").write_text(json.dumps({"ok": True, "k": k}))      # differs per ingredient: recomputed
    return S.bf16_to_f64(S.f64_to_bf16(w)), a.astype(np.float32).astype(np.float64)


@pytest.fixture
def fake_verify(monkeypatch):
    monkeypatch.setattr(package.export, "verify", lambda out, track=None: {
        "census": {"total": 19}, "fp32_tensors": 1, "problems": [], "ok": True})


def test_rounding_is_nearest_even():
    vals = np.array([1.0 + 2 ** -8, 1.0 + 3 * 2 ** -9, 1.0 + 2 ** -7 + 2 ** -8, -2.5])
    assert list(S.bf16_to_f64(S.f64_to_bf16(vals))) == [1.0, 1.0078125, 1.015625, -2.5]
    with pytest.raises(ValueError):
        S.f64_to_bf16(np.array([np.nan]))


def test_soup_averages_each_tensor_in_its_dtype(tmp_path, fake_verify):
    rng = np.random.default_rng(0)
    ws, As = zip(*[_export(tmp_path / f"e{k}", k, rng) for k in range(3)])
    out = tmp_path / "soup"
    res = S.soup([tmp_path / f"e{k}" for k in range(3)], out, track=3)
    assert res["ok"] and res["ingredients"] == 3
    f = out / "model.safetensors"
    h, _ = read_header(f)
    assert {n: m["dtype"] for n, m in h.items()} == {"model.language_model.layers.0.mlp.up_proj.weight": "BF16",
                                                     "model.language_model.layers.0.linear_attn.A_log": "F32",
                                                     "position_ids": "I64"}
    want_w = S.bf16_to_f64(S.f64_to_bf16(np.mean(ws, axis=0)))
    assert np.array_equal(_read(f, "model.language_model.layers.0.mlp.up_proj.weight"), want_w)
    assert np.array_equal(_read(f, "model.language_model.layers.0.linear_attn.A_log"),
                          np.mean(As, axis=0).astype(np.float32))
    assert list(_read(f, "position_ids")) == [7, 9]
    assert (out / "tokenizer.json").read_bytes() == (tmp_path / "e0" / "tokenizer.json").read_bytes()
    rep = json.loads((out / "soup_report.json").read_text())
    assert len(rep["ingredients"]) == 3 and rep["verify_ok"] is True
    assert json.loads((out / "export_report.json").read_text())["ok"] is True


def test_soup_of_identical_ingredients_is_byte_identical(tmp_path, fake_verify):
    _export(tmp_path / "e0", 0, np.random.default_rng(1))
    _export(tmp_path / "e1", 1, np.random.default_rng(1))
    S.soup([tmp_path / "e0", tmp_path / "e1"], tmp_path / "soup")
    a, b = (tmp_path / "e0" / "model.safetensors").read_bytes(), (tmp_path / "soup" / "model.safetensors").read_bytes()
    ha, oa = read_header(tmp_path / "e0" / "model.safetensors")
    hb, ob = read_header(tmp_path / "soup" / "model.safetensors")
    assert a[oa:] == b[ob:]


@pytest.mark.parametrize("kw", [{"tok": b'{"tok": 2}'}, {"shape": (3, 5)}, {"ids": (7, 8)}])
def test_refuses_ingredients_that_are_not_one_base(tmp_path, fake_verify, kw):
    rng = np.random.default_rng(2)
    _export(tmp_path / "e0", 0, rng)
    _export(tmp_path / "e1", 1, rng, **kw)
    with pytest.raises(ValueError):
        S.soup([tmp_path / "e0", tmp_path / "e1"], tmp_path / "soup")


def test_refuses_one_ingredient_a_repeat_and_a_non_empty_out(tmp_path, fake_verify):
    rng = np.random.default_rng(3)
    _export(tmp_path / "e0", 0, rng)
    _export(tmp_path / "e1", 1, rng)
    with pytest.raises(ValueError):
        S.soup([tmp_path / "e0"], tmp_path / "soup")
    with pytest.raises(ValueError):
        S.soup([tmp_path / "e0", tmp_path / "e0"], tmp_path / "soup")
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "x").write_text("x")
    with pytest.raises(FileExistsError):
        S.soup([tmp_path / "e0", tmp_path / "e1"], tmp_path / "busy")
