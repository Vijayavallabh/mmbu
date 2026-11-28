"""Cross-group near-duplicate links for adapters whose release names a patient, ear or video for every image but may
still hold copies of one scene under two such ids (registry entries cenbi_*, otomatch_eardrum, bagls_glottis).

cross_group_pairs(paths, group_of, keys, tiers, thumb, cache): every pair of images in DIFFERENT groups whose 1023-bit
long DCT hash distance (data_engine.decontam.hashing.long_hash, normalized Hamming) and thumb x thumb grey thumbnail mean
absolute difference (bilinear, grey levels 0-255) satisfy at least one tier [max_dist, max_mad] (max_mad None: hash
only), as [[relpath a, relpath b, distance, mad], ...] with a < b. Pairs inside one group are never listed (the group
already holds them together). Features are computed on a thread pool (decoding, resizing and the DCT release the GIL:
about ten times faster than serial on 8 threads) and distances exactly in blocks of rows (+-1 sums in float32). Cached as
JSON in `cache`, keyed by every image's relpath, key (md5 or byte size) and group, and by the settings; any change
recomputes. Each adapter calibrates its tiers on its own release (see its docstring).

union(rels, links): {relpath: smallest relpath of its connected component} (near_dup_tiers.union_groups).
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.adapters.custom.near_dup_tiers import BLOCK, _atomic_write, _tiers, linked, union_groups
from data_engine.decontam.hashing import long_hash

union = union_groups


def _features(path: Path, thumb: int) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    return long_hash(rgb), np.asarray(rgb.convert("L").resize((thumb, thumb), Image.BILINEAR), dtype=np.float32)


def cross_group_pairs(paths: dict[str, Path], group_of: dict[str, str], keys: dict[str, str], tiers, thumb: int,
                      cache: Path, workers: int = 8) -> list[list]:
    rels = sorted(paths)
    tiers = _tiers(tiers)
    settings = {"method": "cross-group long_hash+thumb_mad tiers", "tiers": [[d, m] for d, m in tiers],
                "thumb": int(thumb)}
    images = [[r, str(keys[r]), str(group_of[r])] for r in rels]
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("images") == images and c.get("settings") == settings:
            return c["pairs"]
    with ThreadPoolExecutor(max(1, int(workers))) as ex:
        feats = list(ex.map(lambda r: _features(paths[r], int(thumb)), rels))
    pairs = []
    if rels:
        signs = np.where(np.stack([f[0] for f in feats]), 1.0, -1.0).astype(np.float32)
        thumbs = np.stack([f[1] for f in feats])
        codes = {g: i for i, g in enumerate(sorted({str(group_of[r]) for r in rels}))}
        gi = np.array([codes[str(group_of[r])] for r in rels])
        cols = np.arange(len(rels))
        n_bits = signs.shape[1]
        max_d = max(d for d, _ in tiers)
        for start in range(0, len(rels), BLOCK):
            dist = (n_bits - signs[start:start + BLOCK] @ signs.T) / (2 * n_bits)
            rows = cols[start:start + BLOCK]
            ok = (dist <= max_d) & (gi[rows][:, None] != gi[None, :]) & (cols[None, :] > rows[:, None])
            for i, j in zip(*np.nonzero(ok)):
                a, b = start + int(i), int(j)
                d = float(dist[i, j])
                mad = float(np.abs(thumbs[a] - thumbs[b]).mean())
                if linked(d, mad, tiers):
                    pairs.append([rels[a], rels[b], round(d, 4), round(mad, 3)])
    _atomic_write(cache, json.dumps({"settings": settings, "images": images, "pairs": pairs}, indent=0))
    return pairs
