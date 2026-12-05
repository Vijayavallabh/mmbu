"""Uniform weight average ("model soup") of exports that share one base, one architecture and one tokenizer.

Strategy update 2026-12-04, row S3 (soup test) and the safe chain ("soup of data-order replicates"); compliance item
C5: ingredients come from one lineage only (the same base fine-tuned on the same frozen data with different seeds or
data orders). Soup choices are made on MSV and the unseen-source proxy; dev only chooses among finished checkpoints (C6).

Every tensor is averaged in float64 and written back in its own dtype: BF16 bulk weights are rounded to nearest even,
the stock FP32 tensors (linear_attn.A_log and some norms) stay FP32, so the soup keeps the exports' dtype layout and
package.export.verify applies unchanged. Integer tensors must be identical. Non-tensor files (config, tokenizer,
processor, chat template, generation config, LICENSE, index) must be byte-identical across ingredients and are copied
from the first; export_report.json is recomputed for the soup, and soup_report.json records the ingredients.
Dependency-free apart from numpy (no torch in the root env).

  uv run python -m package.soup --out <dir> [--track 3] <export> <export> [<export> ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

from package.safetensors_io import DTYPE_BYTES, numel, read_header

FLOAT = {"BF16", "F16", "F32", "F64"}
INT = {"I64", "I32", "I16", "I8", "U8", "BOOL"}
NP = {"F16": np.float16, "F32": np.float32, "F64": np.float64, "I64": np.int64, "I32": np.int32, "I16": np.int16,
      "I8": np.int8, "U8": np.uint8, "BOOL": np.uint8}
RECOMPUTED = {"export_report.json", "soup_report.json"}
CHUNK = 1 << 24                        # elements per read: bounds memory for large embedding tables


def bf16_to_f64(raw: bytes) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).astype(np.float64)


def f64_to_bf16(x: np.ndarray) -> bytes:
    """Round to nearest even, as torch's float32 -> bfloat16 cast does (via float32)."""
    u = x.astype(np.float32).view(np.uint32)
    if np.any((u & 0x7FFFFFFF) > 0x7F800000):
        raise ValueError("NaN in a soup tensor")
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype("<u2").tobytes()


def _decode(raw: bytes, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return bf16_to_f64(raw)
    return np.frombuffer(raw, dtype=np.dtype(NP[dtype]).newbyteorder("<")).astype(np.float64)


def _encode(x: np.ndarray, dtype: str) -> bytes:
    if dtype == "BF16":
        return f64_to_bf16(x)
    return x.astype(np.dtype(NP[dtype]).newbyteorder("<")).tobytes()


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def plan(exports: list[Path]) -> tuple[list[str], list[str]]:
    """(safetensors file names, other file names) shared by all ingredients; refuses any mismatch."""
    if len(exports) < 2:
        raise ValueError("a soup needs at least two ingredients")
    if len(set(p.resolve() for p in exports)) != len(exports):
        raise ValueError("an ingredient is listed twice")
    names = [sorted(f.name for f in p.iterdir() if f.is_file()) for p in exports]
    for p, n in zip(exports[1:], names[1:]):
        if n != names[0]:
            raise ValueError(f"{p}: file set differs from {exports[0]}: {sorted(set(n) ^ set(names[0]))}")
    tensor_files = [n for n in names[0] if n.endswith(".safetensors")]
    if not tensor_files:
        raise ValueError("no safetensors files")
    others = [n for n in names[0] if not n.endswith(".safetensors") and n not in RECOMPUTED]
    for n in others:
        ref = (exports[0] / n).read_bytes()
        for p in exports[1:]:
            if (p / n).read_bytes() != ref:
                raise ValueError(f"{n} differs between {exports[0]} and {p}: not one base and tokenizer")
    for n in tensor_files:
        h0 = read_header(exports[0] / n)[0]
        for p in exports[1:]:
            h = read_header(p / n)[0]
            if set(h) != set(h0):
                raise ValueError(f"{p / n}: tensor names differ from {exports[0] / n}")
            for t, m in h0.items():
                if (h[t]["dtype"], list(h[t]["shape"])) != (m["dtype"], list(m["shape"])):
                    raise ValueError(f"{t}: dtype or shape differs in {p / n}")
                if m["dtype"] not in FLOAT | INT:
                    raise ValueError(f"{t}: unsupported dtype {m['dtype']}")
    return tensor_files, others


def _write_file(srcs: list[Path], out: Path) -> dict:
    """Average one safetensors file across ingredients (same tensor names, dtypes, shapes)."""
    hdrs = [read_header(s) for s in srcs]
    h0 = hdrs[0][0]
    names = sorted(h0)
    header, offset = {}, 0
    for t in names:
        size = numel(h0[t]["shape"]) * DTYPE_BYTES[h0[t]["dtype"]]
        header[t] = {"dtype": h0[t]["dtype"], "shape": h0[t]["shape"], "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps({**header, "__metadata__": {"format": "pt"}}, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    fhs = [open(s, "rb") for s in srcs]
    try:
        with open(out, "wb") as f:
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)
            for t in names:
                dtype = h0[t]["dtype"]
                eb = DTYPE_BYTES[dtype]
                n = numel(h0[t]["shape"])
                starts = [base + hdr[t]["data_offsets"][0] for hdr, base in hdrs]
                for i in range(0, n, CHUNK):
                    k = min(CHUNK, n - i)
                    parts = []
                    for fh, s in zip(fhs, starts):
                        fh.seek(s + i * eb)
                        b = fh.read(k * eb)
                        if len(b) != k * eb:
                            raise ValueError(f"short read in {t}")
                        parts.append(b)
                    if dtype in INT:
                        if any(p != parts[0] for p in parts[1:]):
                            raise ValueError(f"integer tensor {t} differs between ingredients")
                        f.write(parts[0])
                        continue
                    acc = np.zeros(k, dtype=np.float64)
                    for p in parts:
                        acc += _decode(p, dtype)
                    f.write(_encode(acc / len(parts), dtype))
    finally:
        for fh in fhs:
            fh.close()
    return header


def soup(exports: list[Path], out: Path, track: int | None = None) -> dict:
    exports = [Path(p) for p in exports]
    out = Path(out)
    tensor_files, others = plan(exports)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    for n in tensor_files:
        _write_file([p / n for p in exports], out / n)
    for n in others:
        shutil.copy2(exports[0] / n, out / n)
    from package.export import verify
    report = verify(out, track)
    (out / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
    meta = {"kind": "uniform weight average", "ingredients": [
        {"export": str(p), "safetensors_sha256": {n: _sha256(p / n) for n in tensor_files}} for p in exports],
        "soup_safetensors_sha256": {n: _sha256(out / n) for n in tensor_files}, "verify_ok": report["ok"]}
    (out / "soup_report.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {"ok": report["ok"], "problems": report["problems"], "census_total": report["census"]["total"],
            "ingredients": len(exports), "out": str(out)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--track", type=int, default=None)
    ap.add_argument("exports", nargs="+", type=Path)
    a = ap.parse_args(argv)
    res = soup(a.exports, a.out, a.track)
    print(json.dumps(res, indent=1))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
