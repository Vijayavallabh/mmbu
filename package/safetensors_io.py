"""Dependency-free safetensors header reading and byte-exact filtered rewriting.

Exporting never re-casts tensors: bytes are copied as-is, so FP32 tensors (e.g. Qwen3.5 linear_attn.A_log)
stay FP32 and BF16 stays BF16.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Callable, Iterable

DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
               "F8_E4M3": 1, "F8_E5M2": 1}


def read_header(path: str | Path) -> tuple[dict, int]:
    """Return (header dict without __metadata__, data_start_offset)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def numel(shape: Iterable[int]) -> int:
    out = 1
    for s in shape:
        out *= int(s)
    return out


def iter_tensors(files: Iterable[str | Path]):
    """Yield (name, dtype, shape, file, abs_start, abs_end) across one or more safetensors files.
    When a name occurs in several files, only its first occurrence is yielded, so callers give precedence by
    file order (e.g. export puts fp32_overrides.safetensors first)."""
    seen = set()
    for fp in files:
        header, base = read_header(fp)
        for name, meta in header.items():
            if name in seen:
                continue
            seen.add(name)
            s, e = meta["data_offsets"]
            yield name, meta["dtype"], meta["shape"], Path(fp), base + s, base + e


def write_filtered(src_files: Iterable[str | Path], out_path: str | Path, keep: Callable[[str], bool],
                   metadata: dict | None = None) -> dict:
    """Write a single safetensors file containing the kept tensors (byte-exact). Returns the new header."""
    entries = [t for t in iter_tensors(src_files) if keep(t[0])]
    entries.sort(key=lambda t: t[0])
    header, offset = {}, 0
    for name, dtype, shape, _, s, e in entries:
        size = e - s
        assert size == numel(shape) * DTYPE_BYTES[dtype], f"size mismatch for {name}"
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)          # 8-byte alignment like the reference implementation
    with open(out_path, "wb") as out:
        out.write(struct.pack("<Q", len(raw)))
        out.write(raw)
        handles: dict[Path, object] = {}
        try:
            for name, _, _, fp, s, e in entries:
                fh = handles.setdefault(fp, open(fp, "rb"))
                fh.seek(s)
                remaining = e - s
                while remaining:
                    chunk = fh.read(min(remaining, 64 << 20))
                    out.write(chunk)
                    remaining -= len(chunk)
        finally:
            for fh in handles.values():
                fh.close()
    header.pop("__metadata__", None)
    return header


def write_sharded(src_files, out_dir: str | Path, keep: Callable[[str], bool], max_shard_bytes: int = 5 << 30) -> list[Path]:
    """Shard kept tensors into model-0000x-of-0000N.safetensors + model.safetensors.index.json
    (or a single model.safetensors if everything fits in one shard)."""
    out_dir = Path(out_dir)
    entries = sorted((t for t in iter_tensors(src_files) if keep(t[0])), key=lambda t: t[0])
    shards, cur, cur_bytes = [], [], 0
    for t in entries:
        size = t[5] - t[4]
        if cur and cur_bytes + size > max_shard_bytes:
            shards.append(cur)
            cur, cur_bytes = [], 0
        cur.append(t)
        cur_bytes += size
    if cur:
        shards.append(cur)
    written = []
    if len(shards) == 1:
        names = {t[0] for t in shards[0]}
        p = out_dir / "model.safetensors"
        write_filtered(src_files, p, lambda n: n in names, metadata={"format": "pt"})
        return [p]
    weight_map, total = {}, 0
    for i, shard in enumerate(shards, 1):
        names = {t[0] for t in shard}
        fname = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        write_filtered(src_files, out_dir / fname, lambda n, names=names: n in names, metadata={"format": "pt"})
        for t in shard:
            weight_map[t[0]] = fname
            total += t[5] - t[4]
        written.append(out_dir / fname)
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2))
    return written
