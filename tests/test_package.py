import json
import struct

import numpy as np

from package.param_count import census
from package.safetensors_io import iter_tensors, read_header, write_sharded


def _write_st(path, tensors: dict):
    """Minimal safetensors writer for tests: {name: np.ndarray}."""
    dt = {np.dtype("float32"): "F32", np.dtype("float16"): "F16"}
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


def test_filtered_rewrite_is_byte_exact_and_drops_mtp(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    a_log = np.random.rand(4).astype(np.float32)
    _write_st(src / "model.safetensors", {
        "model.language_model.layers.0.linear_attn.A_log": a_log,
        "model.language_model.embed_tokens.weight": np.ones((10, 4), np.float16),
        "model.visual.patch.weight": np.zeros((2, 2), np.float16),
        "mtp.layers.0.weight": np.ones((3, 3), np.float16),
    })
    (src / "config.json").write_text(json.dumps({"tie_word_embeddings": True, "text_config": {"tie_word_embeddings": True}}))
    out = tmp_path / "out"
    out.mkdir()
    write_sharded(sorted(src.glob("*.safetensors")), out, keep=lambda n: not n.startswith("mtp."))
    (out / "config.json").write_text((src / "config.json").read_text())
    names = {n for n, *_ in iter_tensors(sorted(out.glob("*.safetensors")))}
    assert "mtp.layers.0.weight" not in names and len(names) == 3
    header, base = read_header(out / "model.safetensors")
    meta = header["model.language_model.layers.0.linear_attn.A_log"]
    assert meta["dtype"] == "F32"
    with open(out / "model.safetensors", "rb") as f:
        f.seek(base + meta["data_offsets"][0])
        assert np.frombuffer(f.read(16), dtype=np.float32).tolist() == a_log.tolist()
    c = census(out)
    assert c["total"] == 4 + 40 + 4 and c["by_component"] == {"language": 4, "embedding": 40, "vision": 4}
    assert c["tie_word_embeddings"] is True and not c["has_mtp"] and not c["has_lm_head"]


def test_sharding_writes_index(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _write_st(src / "a.safetensors", {f"model.language_model.layers.{i}.w": np.ones((256,), np.float32) for i in range(4)})
    out = tmp_path / "out"
    out.mkdir()
    files = write_sharded(sorted(src.glob("*.safetensors")), out, keep=lambda n: True, max_shard_bytes=2048)
    assert len(files) == 2
    idx = json.loads((out / "model.safetensors.index.json").read_text())
    assert idx["metadata"]["total_size"] == 4 * 1024 and len(idx["weight_map"]) == 4


def test_fp32_overrides_take_precedence_and_deepspeed_ckpt_without_them_is_refused(tmp_path):
    import pytest

    from package.export import OVERRIDES, export
    ck = tmp_path / "ck"
    ck.mkdir()
    a16 = np.random.rand(4).astype(np.float16)          # stands in for the BF16 copy the trainer saved
    a32 = a16.astype(np.float32) + np.float32(1e-4)      # FP32 master with extra precision
    _write_st(ck / "model.safetensors", {"model.language_model.layers.0.linear_attn.A_log": a16,
                                         "model.language_model.embed_tokens.weight": np.zeros((2, 2), np.float32)})
    (ck / "config.json").write_text(json.dumps({"tie_word_embeddings": True}))
    (ck / "global_step7").mkdir()
    with pytest.raises(ValueError, match="fp32_from_zero"):
        export(ck, tmp_path / "out", "unused/sibling")
    _write_st(ck / OVERRIDES, {"model.language_model.layers.0.linear_attn.A_log": a32})
    out = tmp_path / "out2"
    out.mkdir()
    write_sharded([ck / OVERRIDES, ck / "model.safetensors"], out, lambda n: True)
    hdr, base = read_header(out / "model.safetensors")
    meta = hdr["model.language_model.layers.0.linear_attn.A_log"]
    assert meta["dtype"] == "F32" and len(hdr) == 2
    raw = (out / "model.safetensors").read_bytes()[base + meta["data_offsets"][0]: base + meta["data_offsets"][1]]
    assert np.array_equal(np.frombuffer(raw, np.float32), a32)
