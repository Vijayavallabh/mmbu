"""Same-exposure links: crops cut from one radiograph whose boxes overlap (registry rus_chn_*), for grouping only.

Two crops cut from one decoded radiograph at its own resolution share the pixels of their overlap exactly (checked on
RUS-CHN 2026-11-28: the overlap of an MCP crop and the PIP crop of the same joint is the same 8-bit values, MAD 0).
Such a pair shows two different bones, so it is neither a copy nor a label conflict, but both crops belong to one hand
and must sit on one side of the holdout. This module finds every such pair without a prefilter:

Patch matching (all crops, native pixels, scale 1): every k x k window of each crop's grey values whose standard
deviation is >= min_std (flat background and saturated areas say nothing about the exposure) is hashed (a random linear
hash mod 2^64, multipliers from `seed`). Equal hashes in two different crops vote for the offset between them; a hash
shared by more than max_run windows is ignored. Every crop pair and offset with at least one vote is a candidate.
Verification: the two crops are placed at that offset and their overlap compared pixel by pixel on the pixels that are
grey (R = G = B) in both crops, so a burned-in coloured detector box does not hide the shared region; raw and band-passed
(difference of Gaussians, sigma 1 / 4 px) NCC of the overlap are recorded for the report.
Cache: <cache> holds the settings, the image list and every verified candidate; recomputed when either changes. The
link decision (exposure_links: share of equal pixels >= min_equal over >= min_area overlap pixels) is applied after
loading. A link only joins groups; it never makes the two crops copies or a conflict.
Re-scaled copies of a radiograph (the same hand at another resolution) are not matched here; their crops join through
the registration copy links (registration_links), each copy keeping its own scale-1 overlaps.
"""
from __future__ import annotations

import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import current_process, get_context
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

OFF = 4096                                            # offsets are encoded as (d + OFF); crops are far smaller


def _multipliers(seed: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    p = (rng.integers(1, 2 ** 62, k, dtype=np.int64) * 2 + 1).astype(np.uint64)
    q = (rng.integers(1, 2 ** 62, k, dtype=np.int64) * 2 + 1).astype(np.uint64)
    return p, q


def _grey_rgb(path) -> tuple[np.ndarray, np.ndarray]:
    """(grey values, mask of pixels with R = G = B) of a crop."""
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
        g = np.asarray(im.convert("L"))
    return g, (rgb[..., 0] == rgb[..., 1]) & (rgb[..., 1] == rgb[..., 2])


def window_hashes(path, s: dict):
    """(hash, y, x) of every textured k x k window of the crop's grey values."""
    k = int(s["k"])
    g, _ = _grey_rgb(path)
    h, w = g.shape
    if h < k or w < k:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint16), np.zeros(0, np.uint16)
    p, q = _multipliers(s["seed"], k)
    u = g.astype(np.uint64)
    row = np.zeros((h, w - k + 1), np.uint64)
    for t in range(k):
        row += u[:, t:w - k + 1 + t] * p[t]
    win = np.zeros((h - k + 1, w - k + 1), np.uint64)
    for t in range(k):
        win += row[t:h - k + 1 + t] * q[t]
    f = g.astype(np.float64)
    c1 = np.zeros((h + 1, w + 1))
    c2 = np.zeros((h + 1, w + 1))
    c1[1:, 1:] = f.cumsum(0).cumsum(1)
    c2[1:, 1:] = (f * f).cumsum(0).cumsum(1)
    s1 = c1[k:, k:] - c1[:-k, k:] - c1[k:, :-k] + c1[:-k, :-k]
    s2 = c2[k:, k:] - c2[:-k, k:] - c2[k:, :-k] + c2[:-k, :-k]
    std = np.sqrt(np.maximum(s2 / (k * k) - (s1 / (k * k)) ** 2, 0.0))
    ys, xs = np.nonzero(std >= float(s["min_std"]))
    return win[ys, xs], ys.astype(np.uint16), xs.astype(np.uint16)


def _ncc(u: np.ndarray, v: np.ndarray) -> float:
    u = u.astype(np.float64) - u.mean()
    v = v.astype(np.float64) - v.mean()
    n = float(np.sqrt((u * u).sum() * (v * v).sum()))
    return float((u * v).sum() / n) if n > 0 else 0.0


def verify(path_a, path_b, dy: int, dx: int) -> dict:
    """Overlap of crop b placed with its origin at (dy, dx) in crop a's frame."""
    ga, ma = _grey_rgb(path_a)
    gb, mb = _grey_rgb(path_b)
    y0, y1 = max(0, dy), min(ga.shape[0], dy + gb.shape[0])
    x0, x1 = max(0, dx), min(ga.shape[1], dx + gb.shape[1])
    if y1 <= y0 or x1 <= x0:
        return {"area": 0, "grey": 0, "equal": 0.0, "raw_ncc": 0.0, "bp_ncc": 0.0, "ov_a": 0.0, "ov_b": 0.0}
    oa, ob = ga[y0:y1, x0:x1].astype(np.int16), gb[y0 - dy:y1 - dy, x0 - dx:x1 - dx].astype(np.int16)
    both = ma[y0:y1, x0:x1] & mb[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    fa = gaussian_filter(ga.astype(np.float32), 1.0) - gaussian_filter(ga.astype(np.float32), 4.0)
    fb = gaussian_filter(gb.astype(np.float32), 1.0) - gaussian_filter(gb.astype(np.float32), 4.0)
    area = int(oa.size)
    return {"area": area, "grey": int(both.sum()),
            "equal": round(float((oa[both] == ob[both]).mean()) if both.any() else 0.0, 4),
            "raw_ncc": round(_ncc(oa, ob), 4),
            "bp_ncc": round(_ncc(fa[y0:y1, x0:x1], fb[y0 - dy:y1 - dy, x0 - dx:x1 - dx]), 4),
            "ov_a": round(area / ga.size, 4), "ov_b": round(area / gb.size, 4)}


_G: dict = {}


def _hash_one(i):
    return window_hashes(_G["files"][i], _G["s"])


def _verify_chunk(items):
    files = _G["files"]
    return [(i, j, dy, dx, v, verify(files[i], files[j], dy, dx)) for i, j, dy, dx, v in items]


def _run(fn, tasks: list, workers: int) -> list:
    if workers <= 1 or len(tasks) <= 1 or current_process().daemon:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=get_context("fork")) as ex:
        return list(ex.map(fn, tasks, chunksize=max(1, len(tasks) // (workers * 8))))


def settings_of(cfg: dict) -> dict:
    return {"method": "exact_window_overlap v1", "k": int(cfg["k"]), "min_std": float(cfg["min_std"]),
            "max_run": int(cfg["max_run"]), "seed": int(cfg["seed"])}


def exposure_overlaps(paths: dict[str, Path], cfg: dict, cache: Path, workers: int = 1) -> dict:
    """{'settings', 'images', 'stats', 'overlaps': [[a, b, dy, dx, votes, area, grey, equal, raw_ncc, bp_ncc, ov_a,
    ov_b], ...]} with a < b relpaths and b's origin at (dy, dx) in a's frame; cached in `cache` keyed by the image list
    and the settings."""
    rels = sorted(paths)
    s = settings_of(cfg)
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("images") == rels and c.get("settings") == s:
            return c
    files = [str(paths[r]) for r in rels]
    _G.update(files=files, s=s)
    try:
        parts = _run(_hash_one, list(range(len(files))), workers)
        hv = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.uint64)
        ys = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, np.uint16)
        xs = np.concatenate([p[2] for p in parts]) if parts else np.zeros(0, np.uint16)
        cs = np.concatenate([np.full(len(p[0]), i, np.int64) for i, p in enumerate(parts)]) if parts else np.zeros(0, np.int64)
        order = np.argsort(hv, kind="stable")
        hs = hv[order]
        starts = np.r_[0, np.flatnonzero(hs[1:] != hs[:-1]) + 1] if len(hs) else np.zeros(0, np.int64)
        lens = np.diff(np.r_[starts, len(hs)])
        keys = []
        n = len(files)
        for size in range(2, int(s["max_run"]) + 1):
            st = starts[lens == size]
            if not len(st):
                continue
            cmb = np.array(list(itertools.combinations(range(size), 2)))
            ia = order[(st[:, None] + cmb[None, :, 0]).ravel()]
            ib = order[(st[:, None] + cmb[None, :, 1]).ravel()]
            keep = cs[ia] != cs[ib]
            ia, ib = ia[keep], ib[keep]
            swap = cs[ia] > cs[ib]
            ia, ib = np.where(swap, ib, ia), np.where(swap, ia, ib)
            dy = ys[ia].astype(np.int64) - ys[ib].astype(np.int64)
            dx = xs[ia].astype(np.int64) - xs[ib].astype(np.int64)
            keys.append(((cs[ia] * n + cs[ib]) * (2 * OFF) + (dy + OFF)) * (2 * OFF) + (dx + OFF))
        keys = np.concatenate(keys) if keys else np.zeros(0, np.int64)
        uk, votes = np.unique(keys, return_counts=True)
        dxs = uk % (2 * OFF) - OFF
        rest = uk // (2 * OFF)
        dys = rest % (2 * OFF) - OFF
        rest //= 2 * OFF
        items = [(int(i), int(j), int(y), int(x), int(v))
                 for i, j, y, x, v in zip(rest // n, rest % n, dys, dxs, votes)]
        size = max(1, min(64, len(items) // max(1, workers * 8) or 1))
        res = []
        for part in _run(_verify_chunk, [items[k:k + size] for k in range(0, len(items), size)], workers):
            res += part
    finally:
        _G.pop("files", None)
        _G.pop("s", None)
    overlaps = [[rels[i], rels[j], dy, dx, v, d["area"], d["grey"], d["equal"], d["raw_ncc"], d["bp_ncc"], d["ov_a"],
                 d["ov_b"]] for i, j, dy, dx, v, d in res]
    out = {"settings": s, "images": rels,
           "stats": {"windows": int(len(hv)), "candidates": len(overlaps)}, "overlaps": overlaps}
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmpf = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp{cache.suffix}")
    tmpf.write_text(json.dumps(out, indent=0))
    tmpf.replace(cache)
    return out


def exposure_links(found: dict, cfg: dict) -> list[dict]:
    """Verified overlaps that show one exposure: >= min_equal of the overlap's grey pixels equal, over >= min_area
    pixels of overlap."""
    eq, area = float(cfg["min_equal"]), int(cfg["min_area"])
    out = []
    for a, b, dy, dx, v, ar, grey, e, raw, bp, ova, ovb in found["overlaps"]:
        if e >= eq and ar >= area and grey >= area:
            out.append({"a": a, "b": b, "dy": dy, "dx": dx, "votes": v, "area": ar, "equal": e, "raw_ncc": raw,
                        "bp_ncc": bp, "ov_a": ova, "ov_b": ovb})
    return out
