"""package.soup: uniform weight average of exports, on synthetic safetensors files (no model is read)."""
import bisect
import builtins
import io
import json
import math
import os
import struct
from collections import Counter
from fractions import Fraction
from pathlib import Path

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


def _int_export(d, w, a):
    """An export whose BF16 and F32 tensors hold the integers w and a (exact in both dtypes)."""
    d.mkdir()
    _write(d / "model.safetensors", {
        "model.language_model.layers.0.mlp.up_proj.weight": ("BF16", [5, 3], S.f64_to_bf16(w)),
        "model.language_model.layers.0.linear_attn.A_log": ("F32", [4], a.astype("<f4").tobytes()),
        "position_ids": ("I64", [2], np.array((7, 9), dtype="<i8").tobytes())})
    (d / "config.json").write_text('{"model_type": "qwen3_5"}')
    (d / "tokenizer.json").write_bytes(b'{"tok": 1}')


def test_soup_of_mirrored_ingredients_is_exact(tmp_path, fake_verify):
    rng = np.random.default_rng(1)
    w, a = rng.integers(-100, 100, 15).astype(np.float64), rng.integers(-100, 100, 4).astype(np.float64)
    _int_export(tmp_path / "mid", w, a)
    _int_export(tmp_path / "e0", w + 1, a + 3)
    _int_export(tmp_path / "e1", w - 1, a - 3)
    S.soup([tmp_path / "e0", tmp_path / "e1"], tmp_path / "soup")
    ha, oa = read_header(tmp_path / "mid" / "model.safetensors")
    hb, ob = read_header(tmp_path / "soup" / "model.safetensors")
    assert ha == hb
    assert (tmp_path / "mid" / "model.safetensors").read_bytes()[oa:] == \
        (tmp_path / "soup" / "model.safetensors").read_bytes()[ob:]


def test_refuses_byte_identical_ingredients_under_two_paths(tmp_path, fake_verify):
    _export(tmp_path / "e0", 0, np.random.default_rng(1))
    _export(tmp_path / "e1", 1, np.random.default_rng(1))          # the same weights; only export_report differs
    _export(tmp_path / "e2", 2, np.random.default_rng(2))
    with pytest.raises(ValueError, match="byte-identical"):
        S.soup([tmp_path / "e0", tmp_path / "e2", tmp_path / "e1"], tmp_path / "soup")
    assert not (tmp_path / "soup").exists()


@pytest.mark.parametrize("kw", [{"tok": b'{"tok": 2}'}, {"shape": (3, 5)}, {"ids": (7, 8)}])
def test_refuses_ingredients_that_are_not_one_base(tmp_path, fake_verify, kw):
    rng = np.random.default_rng(2)
    _export(tmp_path / "e0", 0, rng)
    _export(tmp_path / "e1", 1, rng, **kw)
    with pytest.raises(ValueError):
        S.soup([tmp_path / "e0", tmp_path / "e1"], tmp_path / "soup")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["e0", "e1"]           # no output, no staging folder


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


def _ref_bits(v: float) -> int:
    """Reference float64 -> bfloat16: the nearest of every finite bfloat16 value by exact rational comparison, ties to
    the even bit pattern, 0x7F80 (infinity) standing for 2^128 at the top (IEEE overflow under round to nearest)."""
    sign = 0x8000 if math.copysign(1.0, v) < 0 else 0
    a = abs(v)
    if math.isinf(a):
        return sign | 0x7F80
    i = bisect.bisect_right(_VALS, a) - 1
    if i >= 0x7F80:
        return sign | 0x7F80
    if _VALS[i] == a:
        return sign | i
    d_lo, d_hi = Fraction(a) - Fraction(_VALS[i]), Fraction(_VALS[i + 1]) - Fraction(a)
    return sign | (i if d_lo < d_hi else i + 1 if d_hi < d_lo else i if i % 2 == 0 else i + 1)


_VALS = [struct.unpack("<f", struct.pack("<I", k << 16))[0] for k in range(0x7F80)] + [2.0 ** 128]


def test_bf16_rounding_matches_an_exact_reference():
    rng = np.random.default_rng(7)
    rand = rng.normal(size=6000) * np.exp2(rng.uniform(-140, 130, size=6000))
    k = rng.integers(0, 0x7F80, size=3000)
    mids = np.array([(_VALS[i] + _VALS[i + 1]) / 2 for i in k])                   # exact ties, all binades
    sub = np.array([(_VALS[i] + _VALS[i + 1]) / 2 for i in range(130)])           # subnormal ties and 2^-126
    near = np.concatenate([np.nextafter(mids, np.inf), np.nextafter(mids, -np.inf), mids * (1 + 2.0 ** -30),
                           mids * (1 - 2.0 ** -30)])                              # just off a tie (double rounding)
    special = np.array([0.0, -0.0, np.inf, -np.inf, 5e-324, -5e-324, 2.0 ** -133, 2.0 ** -134, 3 * 2.0 ** -134,
                        1 + 2.0 ** -8 + 2.0 ** -30, _VALS[0x7F7F], (_VALS[0x7F7F] + 2.0 ** 128) / 2, 2.0 ** 128,
                        1e300, np.finfo(np.float64).max])
    x = np.concatenate([rand, mids, sub, near, special])
    x = np.concatenate([x, -x])
    got = np.frombuffer(S.f64_to_bf16(x), dtype="<u2")
    want = np.array([_ref_bits(float(v)) for v in x], dtype=np.uint16)
    bad = np.flatnonzero(got != want)
    assert bad.size == 0, [(float(x[i]), hex(got[i]), hex(want[i])) for i in bad[:5]]
    # the float32 step used before rounded 1 + 2^-8 + 2^-30 to 1.0 (a tie after the first rounding)
    assert S.bf16_to_f64(S.f64_to_bf16(np.array([1 + 2.0 ** -8 + 2.0 ** -30])))[0] == 1.0078125


def test_refuses_a_tensor_name_in_two_files_of_an_ingredient(tmp_path, fake_verify):
    rng = np.random.default_rng(4)
    for k in range(2):
        d = tmp_path / f"e{k}"
        d.mkdir()
        for part in (1, 2):
            _write(d / f"model-0000{part}-of-00002.safetensors",
                   {"w": ("BF16", [2], S.f64_to_bf16(rng.normal(size=2)))})
        (d / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="is in both"):
        S.soup([tmp_path / "e0", tmp_path / "e1"], tmp_path / "soup")
    assert not (tmp_path / "soup").exists()


def _two_file_export(d, rng, ids=(7, 9), nan=False):
    d.mkdir()
    w = rng.normal(size=6)
    _write(d / "model-00001-of-00002.safetensors", {"a.weight": ("BF16", [6], S.f64_to_bf16(w))})
    late = S.f64_to_bf16(rng.normal(size=3))
    if nan:
        late = late[:2] + b"\xc0\x7f" + late[4:]                # a bfloat16 NaN (0x7FC0) as the second value
    _write(d / "model-00002-of-00002.safetensors", {
        "b.weight": ("BF16", [3], late),
        "c.A_log": ("F32", [3], rng.normal(size=3).astype("<f4").tobytes()),
        "position_ids": ("I64", [2], np.array(ids, dtype="<i8").tobytes())})
    (d / "config.json").write_text("{}")


@pytest.mark.parametrize("kw", [{"ids": (7, 8)}, {"nan": True}])
def test_a_refusal_mid_write_leaves_no_partial_output(tmp_path, fake_verify, kw):
    rng = np.random.default_rng(5)
    _two_file_export(tmp_path / "e0", rng)
    _two_file_export(tmp_path / "e1", rng, **kw)          # refused while writing the second file
    (tmp_path / "soup").mkdir()                           # an empty --out is allowed and stays as it was
    with pytest.raises(ValueError):
        S.soup([tmp_path / "e0", tmp_path / "e1"], tmp_path / "soup")
    assert list((tmp_path / "soup").iterdir()) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["e0", "e1", "soup"]


def test_each_source_file_is_opened_once(tmp_path, fake_verify, monkeypatch):
    rng = np.random.default_rng(6)
    for k in range(3):
        _two_file_export(tmp_path / f"e{k}", rng)
    monkeypatch.setattr(S, "CHUNK", 2)                    # several chunks per tensor
    opened = _count_opens(monkeypatch)
    S.soup([tmp_path / f"e{k}" for k in range(3)], tmp_path / "soup")
    sources = {p.resolve() for k in range(3) for p in (tmp_path / f"e{k}").iterdir()}
    counts = Counter(p for p in opened if p in sources)
    assert set(counts) == sources and set(counts.values()) == {1}


def _count_opens(monkeypatch) -> list:
    opened, real = [], builtins.open

    def counting(file, *a, **k):
        if isinstance(file, (str, os.PathLike)):
            opened.append(Path(file).resolve())
        return real(file, *a, **k)

    monkeypatch.setattr(builtins, "open", counting)
    monkeypatch.setattr(io, "open", counting)
    return opened
