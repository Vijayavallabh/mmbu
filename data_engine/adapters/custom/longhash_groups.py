"""Near-duplicate groups from 1023-bit long DCT hashes, for image sets without patient ids (rsna_bone_age,
digital_knee_xray).

long_hashes() hashes images (data_engine.decontam.hashing.long_hash of the image as render.load_image shows it, so 16-bit
images are windowed first) in a small process pool and caches the packed bits per relpath with the file's size and mtime.
link_pairs() lists every pair within a normalized Hamming distance, computed block by block (no N x N matrix in memory).
union_groups() joins linked pairs (union-find); a group is named by its smallest member. nearest() gives each image's
nearest-neighbour distance, for calibrating a cutoff.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MAX_WORKERS = 6                                  # the node is shared


def _hash_one(path: str) -> bytes:
    from data_engine.decontam.hashing import long_hash
    from data_engine.render import load_image
    return np.packbits(long_hash(load_image(path))).tobytes()


def _atomic_write(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, dst)


def long_hashes(paths: dict[str, Path], cache: Path, workers: int = MAX_WORKERS) -> dict[str, np.ndarray]:
    """{relpath: bool[1023]} for every image in `paths`. Cached in `cache` (JSON: relpath -> [size, mtime_ns, hex bits]);
    an entry is reused only while the file's size and mtime are unchanged."""
    old = json.loads(cache.read_text()) if cache.exists() else {}
    stat = {r: os.stat(p) for r, p in paths.items()}
    key = {r: [st.st_size, st.st_mtime_ns] for r, st in stat.items()}
    todo = sorted(r for r in paths if (old.get(r) or [None, None])[:2] != key[r])
    new = {r: old[r] for r in paths if r not in todo}
    if todo:
        n = max(1, min(MAX_WORKERS, int(workers)))
        if n == 1:
            got = [_hash_one(str(paths[r])) for r in todo]
        else:
            with ProcessPoolExecutor(n) as ex:
                got = list(ex.map(_hash_one, [str(paths[r]) for r in todo], chunksize=16))
        for r, b in zip(todo, got):
            new[r] = key[r] + [b.hex()]
        _atomic_write(cache, json.dumps(dict(sorted(new.items())), indent=0))
    return {r: np.unpackbits(np.frombuffer(bytes.fromhex(new[r][2]), np.uint8))[:1023].astype(bool) for r in paths}


def _signs(bits: list[np.ndarray]) -> np.ndarray:
    return np.where(np.stack(bits), 1.0, -1.0).astype(np.float32)        # +-1 sums stay exact in float32


def link_pairs(hashes: dict[str, np.ndarray], max_dist: float, block: int = 2048) -> list[tuple[str, str, float]]:
    """[(relpath a, relpath b, distance)] with a < b and normalized Hamming distance <= max_dist, in relpath order."""
    rels = sorted(hashes)
    if len(rels) < 2:
        return []
    s = _signs([hashes[r] for r in rels])
    n_bits = s.shape[1]
    out = []
    for i0 in range(0, len(rels), block):
        d = (n_bits - s[i0:i0 + block] @ s.T) / (2 * n_bits)
        for i, j in zip(*np.nonzero(d <= max_dist)):
            gi = i0 + int(i)
            if gi < int(j):
                out.append((rels[gi], rels[int(j)], round(float(d[i, j]), 4)))
    return sorted(out)


def nearest(hashes: dict[str, np.ndarray], block: int = 2048) -> dict[str, tuple[str, float]]:
    """{relpath: (nearest other relpath, distance)}."""
    rels = sorted(hashes)
    s = _signs([hashes[r] for r in rels])
    n_bits = s.shape[1]
    out = {}
    for i0 in range(0, len(rels), block):
        d = (n_bits - s[i0:i0 + block] @ s.T) / (2 * n_bits)
        for i in range(d.shape[0]):
            d[i, i0 + i] = 2.0
        j = d.argmin(axis=1)
        for i in range(d.shape[0]):
            out[rels[i0 + i]] = (rels[int(j[i])], round(float(d[i, j[i]]), 4))
    return out


def union_groups(rels, pairs) -> dict[str, str]:
    """{relpath: group}: union-find over [(a, b, ...)] pairs; the group is the smallest relpath of its component."""
    rels = sorted(rels)
    idx = {r: i for i, r in enumerate(rels)}
    parent = list(range(len(rels)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, *_ in pairs:
        ra, rb = find(idx[a]), find(idx[b])
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {r: rels[find(i)] for i, r in enumerate(rels)}
