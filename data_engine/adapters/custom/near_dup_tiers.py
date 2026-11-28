"""Near-duplicate links and groups for adapters whose release publishes no patient, video or exam id (registry entries
chile_ear_imagery and kidney_us_stone).

tiered_pairs(paths, tiers, thumb, cache): every image pair whose 1023-bit long DCT hash distance
(data_engine.decontam.hashing.long_hash, normalized Hamming) and thumb x thumb grey thumbnail mean absolute difference
(bilinear, grey levels 0-255) satisfy at least one tier [max_dist, max_mad] (max_mad None: hash only), as
[[relpath a, relpath b, distance, mad], ...] with a < b. The hash ignores global brightness and contrast (augmented
copies keep it), the thumbnail difference does not, and frames of one video drift apart in both with camera motion,
so each adapter calibrates its tiers on its own pairs (see its docstring). Distances are computed exactly in blocks of
rows (+-1 sums in float32), so memory stays bounded for ten thousand images. Cached as JSON in `cache`, keyed by the
image list and the settings; recomputed when either changes.
union_groups(rels, links): {relpath: smallest relpath of its connected component} (union-find).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.decontam.hashing import long_hash

BLOCK = 1024


def _atomic_write(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    tmp.write_text(text)
    tmp.replace(dst)


def _tiers(tiers) -> list[tuple[float, float | None]]:
    out = [(float(d), None if m is None else float(m)) for d, m in tiers]
    if not out or any(not 0 < d < 0.5 for d, _ in out):
        raise ValueError(f"near-duplicate tiers need max_dist in (0, 0.5): {tiers!r}")
    return out


def linked(dist: float, mad: float, tiers) -> bool:
    """True when (dist, mad) satisfies one tier [max_dist, max_mad] (max_mad None: hash only)."""
    return any(dist <= d and (m is None or mad <= m) for d, m in tiers)


def tiered_pairs(paths: dict[str, Path], tiers, thumb: int, cache: Path) -> list[list]:
    rels = sorted(paths)
    tiers = _tiers(tiers)
    settings = {"method": "long_hash+thumb_mad tiers", "tiers": [[d, m] for d, m in tiers], "thumb": int(thumb)}
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("images") == rels and c.get("settings") == settings:
            return c["pairs"]
    bits, thumbs = [], []
    for r in rels:
        with Image.open(paths[r]) as im:
            rgb = im.convert("RGB")
        bits.append(long_hash(rgb))
        thumbs.append(np.asarray(rgb.convert("L").resize((thumb, thumb), Image.BILINEAR), dtype=np.float32))
    signs = np.where(np.stack(bits), 1.0, -1.0).astype(np.float32) if rels else np.zeros((0, 1), np.float32)
    n_bits = signs.shape[1]
    max_d = max(d for d, _ in tiers)
    pairs = []
    for start in range(0, len(rels), BLOCK):
        block = signs[start:start + BLOCK]
        dist = (n_bits - block @ signs.T) / (2 * n_bits)
        for i, j in zip(*np.nonzero(dist <= max_d)):
            a, b = start + int(i), int(j)
            if b <= a:
                continue
            d = float(dist[i, j])
            mad = float(np.abs(thumbs[a] - thumbs[b]).mean())
            if linked(d, mad, tiers):
                pairs.append([rels[a], rels[b], round(d, 4), round(mad, 3)])
    _atomic_write(cache, json.dumps({"settings": settings, "images": rels, "pairs": pairs}, indent=0))
    return pairs


def union_groups(rels, links) -> dict[str, str]:
    """{relpath: group}: connected components over the links [(a, b), ...]; a group is named by its smallest relpath."""
    parent = {r: r for r in rels}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {r: find(r) for r in parent}
