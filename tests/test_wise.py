"""package.wise: WiSE-FT interpolation between a base checkpoint and a fine-tuned export, on synthetic safetensors
(a base with one file plus an MTP tensor, a fine-tuned export with two shards and an index, as stock Qwen3.5-9B and our
export differ)."""
import builtins
import hashlib
import io
import json
import os
import struct
from collections import Counter
from pathlib import Path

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


def _count_opens(monkeypatch) -> list:
    opened, real = [], builtins.open

    def counting(file, *a, **k):
        if isinstance(file, (str, os.PathLike)):
            opened.append(Path(file).resolve())
        return real(file, *a, **k)

    monkeypatch.setattr(builtins, "open", counting)
    monkeypatch.setattr(io, "open", counting)
    return opened


def test_each_source_file_is_opened_once(tmp_path, monkeypatch):
    b, f, *_ = _pair(tmp_path, np.random.default_rng(4))
    monkeypatch.setattr(W, "CHUNK", 1)                   # one element per chunk: many reads per file
    opened = _count_opens(monkeypatch)
    W.wise(b, f, 0.5, tmp_path / "out", verify=OK)
    sources = {p.resolve() for d in (b, f) for p in d.iterdir()} - {(f / "export_report.json").resolve()}
    counts = Counter(p for p in opened if p in sources)
    assert set(counts) == sources and set(counts.values()) == {1}


def test_refuses_a_tensor_name_in_two_shards(tmp_path):
    b, f, *_ = _pair(tmp_path, np.random.default_rng(5))
    _write(f / "model-00003-of-00003.safetensors", {UP: ("BF16", [4, 3], S.f64_to_bf16(np.ones(12)))})
    with pytest.raises(ValueError, match="is in both"):
        W.wise(b, f, 0.5, tmp_path / "out", verify=OK)
    (f / "model-00003-of-00003.safetensors").unlink()
    _write(b / "extra.safetensors", {ALOG: ("F32", [4], np.ones(4, dtype="<f4").tobytes())})
    with pytest.raises(ValueError, match="is in both"):
        W.wise(b, f, 0.5, tmp_path / "out", verify=OK)
    assert not (tmp_path / "out").exists()


def test_refuses_one_checkpoint_under_two_paths(tmp_path):
    b, f, *_ = _pair(tmp_path, np.random.default_rng(6))
    with pytest.raises(ValueError, match="one directory"):
        W.wise(f, f, 0.5, tmp_path / "out", verify=OK)
    copy = tmp_path / "ft_copy"
    copy.mkdir()
    for p in f.iterdir():
        (copy / p.name).write_bytes(p.read_bytes())
    with pytest.raises(ValueError, match="byte-identical"):
        W.wise(copy, f, 0.5, tmp_path / "out", verify=OK)
    assert not (tmp_path / "out").exists()


def test_no_partial_output_when_refused_mid_write(tmp_path):
    b, f, *_ = _pair(tmp_path, np.random.default_rng(7), ft_ids=(7, 8))     # differing integers in the 2nd shard
    (tmp_path / "out").mkdir()
    with pytest.raises(ValueError, match="integer tensor"):
        W.wise(b, f, 0.5, tmp_path / "out", verify=OK)
    assert list((tmp_path / "out").iterdir()) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["base", "ft", "out"]   # no staging folder left


def test_report_records_input_hashes_and_hf_blob_ids(tmp_path):
    b, f, *_ = _pair(tmp_path, np.random.default_rng(8))
    # the base as a Hugging Face snapshot: snapshots/<commit>/<file> -> ../../blobs/<sha256 of the content>
    repo = tmp_path / "hub" / "models--org--base"
    (repo / "blobs").mkdir(parents=True)
    snap = repo / "snapshots" / ("c" * 40)
    snap.mkdir(parents=True)
    want = {}
    for p in b.iterdir():
        data = p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        (repo / "blobs" / sha).write_bytes(data)
        (snap / p.name).symlink_to(Path("..", "..", "blobs", sha))
        want[p.name] = {"sha256": sha, "from": "hf_blob_id"}
    W.wise(snap, f, 0.5, tmp_path / "out", verify=OK)
    rep = json.loads((tmp_path / "out" / "wise_report.json").read_text())
    assert rep["inputs_safetensors_sha256"]["base"] == want
    assert rep["inputs_safetensors_sha256"]["fine_tuned"] == {
        p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "from": "computed"}
        for p in f.glob("*.safetensors")}
    assert set(rep["fine_tuned_files_copied_sha256"]) == {"model.safetensors.index.json", "tokenizer.json"}
    assert rep["output_safetensors_sha256"] == {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                for p in (tmp_path / "out").glob("*.safetensors")}
