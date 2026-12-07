"""Uniform weight average ("model soup") of exports that share one base, one architecture and one tokenizer.

Strategy update 2026-12-04, row S3 (soup test) and the safe chain ("soup of data-order replicates"); compliance item
C5: ingredients come from one lineage only (the same base fine-tuned on the same frozen data with different seeds or
data orders). Soup choices are made on MSV and the unseen-source proxy; dev only chooses among finished checkpoints (C6).

Every tensor is averaged in float64 and written back in its own dtype: BF16 bulk weights are rounded to nearest even
straight from the float64 mean (f64_to_bf16: no float32 step, so no double rounding; since 2026-12-07), the stock FP32
tensors (linear_attn.A_log and some norms) stay FP32, so the soup keeps the exports' dtype layout and
package.export.verify applies unchanged. Integer tensors must be identical. Non-tensor files (config, tokenizer,
processor, chat template, generation config, LICENSE, index) must be byte-identical across ingredients and are written
from the bytes compared; export_report.json is recomputed for the soup, and soup_report.json records the ingredients
with the sha256 of every safetensors file.

Refused: differing file sets, configs, tokenizers, names, shapes or dtypes; an ingredient listed twice; and (added
2026-12-07) a tensor name in two safetensors files of one ingredient, and two ingredients whose safetensors files are
byte-identical (one export under two paths would weigh twice). Every source file is opened once (Sources: its header,
its data and its hash come from one handle), and the soup is written to a staging folder beside --out that becomes
--out only when complete (staged_output), so a refusal mid-write leaves no partial output. Dependency-free apart from
numpy (no torch in the root env).

  uv run python -m package.soup --out <dir> [--track 3] <export> <export> [<export> ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from package.safetensors_io import DTYPE_BYTES, numel, read_header_from

FLOAT = {"BF16", "F16", "F32", "F64"}
INT = {"I64", "I32", "I16", "I8", "U8", "BOOL"}
NP = {"F16": np.float16, "F32": np.float32, "F64": np.float64, "I64": np.int64, "I32": np.int32, "I16": np.int16,
      "I8": np.int8, "U8": np.uint8, "BOOL": np.uint8}
RECOMPUTED = {"export_report.json", "soup_report.json"}
CHUNK = 1 << 24                        # elements per read: bounds memory for large embedding tables
BF16_INF = 0x7F80


def bf16_to_f64(raw: bytes) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).astype(np.float64)


def f64_to_bf16(x) -> bytes:
    """float64 -> bfloat16 bits, rounded to nearest with ties to even, straight from the float64 value. (The float32
    step used until 2026-12-07 rounded twice: 1 + 2^-8 + 2^-30 became 1.0 instead of 1.0078125.) With q the bfloat16
    spacing at |x| (2^(e-7) for |x| in [2^e, 2^(e+1)) with e >= -126; the subnormal spacing 2^-133 below 2^-126),
    n = rint(|x| / q) is exact (a power-of-two scaling, then round half to even) and the bits are
    (log2 q + 133) * 128 + n: subnormals, the carry into the next binade and, from 0x7F80 up, the overflow to infinity
    included. NaN is refused; +-inf stays +-inf and -0.0 keeps its sign."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if np.isnan(x).any():
        raise ValueError("NaN in a soup tensor")
    finite = np.isfinite(x)
    a = np.where(finite, np.abs(x), 0.0)
    _, e = np.frexp(a)                                      # a = m * 2^e with m in [0.5, 1): floor(log2 a) = e - 1
    e = np.where(a > 0, e.astype(np.int64) - 1, -126)
    lq = np.maximum(e, -126) - 7                            # log2 q
    n = np.rint(np.ldexp(a, -lq)).astype(np.int64)
    bits = np.where(finite, np.minimum((lq + 133) * 128 + n, BF16_INF), BF16_INF)
    bits |= np.signbit(x).astype(np.int64) << 15
    return bits.astype("<u2").tobytes()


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


class Sources:
    """Source files, each opened once (by resolved path) for the whole job: its header, its data and its sha256 come
    from one handle, so no file is reopened per output file, tensor or chunk, and a recorded hash belongs to the
    bytes that were read."""

    def __init__(self):
        self._fh: dict[Path, object] = {}
        self._hdr: dict[Path, tuple[dict, int]] = {}
        self._sha: dict[Path, str] = {}

    def __enter__(self) -> "Sources":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        for fh in self._fh.values():
            fh.close()
        self._fh.clear()

    def _handle(self, p) -> tuple[Path, object]:
        rp = Path(p).resolve()
        if rp not in self._fh:
            self._fh[rp] = open(rp, "rb")
        return rp, self._fh[rp]

    def header(self, p) -> tuple[dict, int]:
        rp, fh = self._handle(p)
        if rp not in self._hdr:
            self._hdr[rp] = read_header_from(fh)
        return self._hdr[rp]

    def read(self, p, start: int, n: int) -> bytes:
        _, fh = self._handle(p)
        fh.seek(start)
        b = fh.read(n)
        if len(b) != n:
            raise ValueError(f"short read in {p}")
        return b

    def sha256(self, p) -> str:
        rp, fh = self._handle(p)
        if rp not in self._sha:
            fh.seek(0)
            h = hashlib.sha256()
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
            self._sha[rp] = h.hexdigest()
        return self._sha[rp]


def refuse_busy(out: Path) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} is not empty")


@contextmanager
def staged_output(out: Path):
    """Yield an empty staging folder beside out (one file system, so the final rename is atomic); when the block
    completes it is renamed to out (an empty out is replaced), and on any error it is removed, so out never holds a
    partial result."""
    out = Path(out)
    refuse_busy(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.partial-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        yield tmp
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def plan(exports: list[Path], src: Sources) -> tuple[list[str], dict[str, bytes]]:
    """(safetensors file names, {other file name: its bytes}) shared by all ingredients; refuses any mismatch."""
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
    others = {}
    for n in names[0]:
        if n.endswith(".safetensors") or n in RECOMPUTED:
            continue
        others[n] = (exports[0] / n).read_bytes()
        for p in exports[1:]:
            if (p / n).read_bytes() != others[n]:
                raise ValueError(f"{n} differs between {exports[0]} and {p}: not one base and tokenizer")
    for p in exports:
        where: dict[str, str] = {}
        for n in tensor_files:
            for t in src.header(p / n)[0]:
                if t in where:
                    raise ValueError(f"{p}: tensor {t} is in both {where[t]} and {n}")
                where[t] = n
    for n in tensor_files:
        h0 = src.header(exports[0] / n)[0]
        for p in exports[1:]:
            h = src.header(p / n)[0]
            if set(h) != set(h0):
                raise ValueError(f"{p / n}: tensor names differ from {exports[0] / n}")
            for t, m in h0.items():
                if (h[t]["dtype"], list(h[t]["shape"])) != (m["dtype"], list(m["shape"])):
                    raise ValueError(f"{t}: dtype or shape differs in {p / n}")
                if m["dtype"] not in FLOAT | INT:
                    raise ValueError(f"{t}: unsupported dtype {m['dtype']}")
    return tensor_files, others


def refuse_copies(paths: list[Path], digests: list[dict[str, str]]) -> None:
    """Two ingredients whose safetensors files are byte-identical are one export under two paths."""
    seen: dict[tuple, Path] = {}
    for p, d in zip(paths, digests):
        key = tuple(sorted(d.items()))
        if key in seen:
            raise ValueError(f"{p} and {seen[key]} hold byte-identical safetensors files: one export under two paths")
        seen[key] = p


def _write_file(srcs: list[Path], out: Path, src: Sources) -> dict:
    """Average one safetensors file across ingredients (same tensor names, dtypes, shapes)."""
    hdrs = [src.header(s) for s in srcs]
    h0 = hdrs[0][0]
    names = sorted(h0)
    header, offset = {}, 0
    for t in names:
        size = numel(h0[t]["shape"]) * DTYPE_BYTES[h0[t]["dtype"]]
        header[t] = {"dtype": h0[t]["dtype"], "shape": h0[t]["shape"], "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps({**header, "__metadata__": {"format": "pt"}}, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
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
                parts = [src.read(s, st + i * eb, k * eb) for s, st in zip(srcs, starts)]
                if dtype in INT:
                    if any(p != parts[0] for p in parts[1:]):
                        raise ValueError(f"integer tensor {t} differs between ingredients")
                    f.write(parts[0])
                    continue
                acc = np.zeros(k, dtype=np.float64)
                for p in parts:
                    acc += _decode(p, dtype)
                f.write(_encode(acc / len(parts), dtype))
    return header


def soup(exports: list[Path], out: Path, track: int | None = None) -> dict:
    exports = [Path(p) for p in exports]
    out = Path(out)
    refuse_busy(out)
    from package.export import verify
    with Sources() as src:
        tensor_files, others = plan(exports, src)
        digests = [{n: src.sha256(p / n) for n in tensor_files} for p in exports]
        refuse_copies(exports, digests)
        with staged_output(out) as tmp:
            for n in tensor_files:
                _write_file([p / n for p in exports], tmp / n, src)
            for n, data in others.items():
                (tmp / n).write_bytes(data)
            report = verify(tmp, track)
            (tmp / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
            meta = {"kind": "uniform weight average",
                    "ingredients": [{"export": str(p), "safetensors_sha256": d} for p, d in zip(exports, digests)],
                    "soup_safetensors_sha256": {n: _sha256(tmp / n) for n in tensor_files},
                    "bf16_rounding": "nearest even, straight from the float64 mean (soup.f64_to_bf16)",
                    "verify_ok": report["ok"]}
            (tmp / "soup_report.json").write_text(json.dumps(meta, indent=2) + "\n")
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
