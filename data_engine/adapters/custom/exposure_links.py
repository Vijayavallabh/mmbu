"""Same-exposure links: crops cut from one radiograph whose boxes overlap (registry rus_chn_*), for grouping only.

Two crops cut from one decoded radiograph at its own resolution share the pixels of their overlap exactly (checked on
RUS-CHN 2026-11-28: the overlap of an MCP crop and the PIP crop of the same joint is the same 8-bit values, MAD 0).
Such a pair shows two different bones, so it is neither a copy nor a label conflict, but both crops belong to one hand
and must share a group (a holdout, or a whole-group drop of the reference-set dedup, then treats them together).

What is always found (exactly): every placement of one crop on another at native scale (scale 1, any offset) whose
overlap holds at least min_area pixels that are grey (R = G = B) in both crops, is pixel-identical on those pixels, and
is TEXTURED, i.e. contains at least one seed window, grey in both crops, whose grey values have a standard deviation
>= min_std. The seed window depends on the overlap's thickness (the shorter side of the overlap rectangle):
  - overlaps at least k px thick: a k x k window;
  - overlaps w = 1 ... k-1 px thick: a w x L window along the overlap, L = max(k, ceil(min_area / w)), i.e. the smallest
    strip of at least min_area pixels (k = 8, min_area = 64: 1 x 64, 2 x 32, 3 x 22, 4 x 16, 5 x 13, 6 x 11, 7 x 10).
A rectangle of >= min_area pixels is either >= k px thick on both sides or thinner than k on one side only (both sides
below k hold at most (k-1)^2 = 49 < 64 pixels), and when both crops are at least k px on every side (RUS-CHN crops:
37-401 px wide, 45-528 px high), an overlap thinner than k px lies along the edges of both crops: the right w columns of
the left crop on the left w columns of the right crop, or the bottom w rows of the upper crop on the top w rows of the
lower one. So every such overlap contains a seed of its kind.
Every seed is hashed exactly (a random linear hash mod 2^64; multipliers from `seed`): every textured k x k window of every
crop, and every textured w x L window of the w edge columns or rows of every crop for w = 1 ... k-1, on all four edges.
Two windows with the same hash in two crops propose the placement that puts them on each other (edge strips: a right
strip only on a left strip of the same w, a bottom strip only on a top strip). Equal windows always hash equally, so the
overlap of every placement described above is proposed by at least one seed pair, with no prefilter on the crop pair.
A hash shared by more than max_run windows would be ignored; the number of windows so ignored is kept in the cache stats
(ignored_windows) and the RUS-CHN adapter refuses to run unless it is 0, so the statement above holds for every run.
Verification: each proposed placement is checked on the whole overlap, pixel by pixel on the pixels grey in both crops
(a burned-in coloured detector box does not hide the shared region); raw and band-passed (difference of Gaussians,
sigma 1 / 4 px) NCC of the overlap are recorded for the report.
Decision (exposure_links, applied after loading): >= min_equal of the overlap's grey pixels equal, over >= min_area
overlap pixels of which >= min_area are grey in both crops. So every placement described above is linked; an overlap
that is not pixel-identical is linked only when it is proposed (by a seed identical in both crops, or by chance). A link
only joins groups; it never makes the two crops copies or a conflict.
What is not linked: (a) an identical overlap without a textured seed (flat background, saturated or very smooth strips),
because a flat window matches any other flat window and says nothing about the exposure; (b) overlaps with fewer than
min_area pixels grey in both crops; (c) crops of one hand that do not overlap at all; (d) an overlap in which every seed
window holds a differing pixel, unless a chance seed match proposes it; (e) a thin overlap away from the other crop's
edges, possible only for a crop thinner than k px; (f) re-scaled copies of a radiograph (the same hand at another
resolution), which are not matched at scale 1: their crops join through the registration copy links
(registration_links), each copy keeping its own scale-1 overlaps. The counts for RUS-CHN are in the adapter docstring.
Cache: <cache> holds the settings, the image list, the search stats and every verified proposal; recomputed when either
the settings or the image list changes.
"""
from __future__ import annotations

import itertools
import json
import math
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


def _strip_multipliers(seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng([int(seed), 1])       # a stream of its own, independent of the k x k multipliers
    return (rng.integers(1, 2 ** 62, n, dtype=np.int64) * 2 + 1).astype(np.uint64)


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


def strip_lengths(s: dict) -> dict[int, int]:
    """{w: L} for the edge-strip seeds: thickness w = 1 ... k-1, length L = max(k, ceil(min_area / w))."""
    k, area = int(s["k"]), int(s["min_area"])
    return {w: max(k, math.ceil(area / w)) for w in range(1, k)}


# edge strips: family = 2 * (w - 1) + orientation (0: vertical strips, the overlap w columns wide; 1: horizontal strips,
# the overlap w rows high); role 1 = the edge that lies inside the other crop's left/top edge (right / bottom strip of the
# left / upper crop), role 0 = left / top strip of the right / lower crop.
_SIDES = (("R", 0, 1), ("L", 0, 0), ("B", 1, 1), ("T", 1, 0))


def strip_hashes(path, s: dict):
    """(hash, family, role, pos) of every textured w x L window of the crop's w edge columns or rows (w = 1 ... k-1, all
    four edges); pos is the window's first row (vertical strips) or column (horizontal strips)."""
    g, _ = _grey_rgb(path)
    h, w_img = g.shape
    lens = strip_lengths(s)
    mul = _strip_multipliers(s["seed"], max(lens.values()))
    out_h, out_f, out_r, out_p = [], [], [], []
    for w, L in lens.items():
        for side, orient, role in _SIDES:
            if side == "R":
                blk = g[:, w_img - w:]
            elif side == "L":
                blk = g[:, :w]
            elif side == "B":
                blk = g[h - w:, :].T
            else:
                blk = g[:w, :].T
            n = blk.shape[0]
            if n < L:
                continue
            u = blk.astype(np.uint64)
            packed = np.zeros(n, np.uint64)              # one strip row = w <= 7 grey values, packed exactly
            for c in range(w):
                packed |= u[:, c] << np.uint64(8 * c)
            m = n - L + 1
            hv = np.zeros(m, np.uint64)
            for t in range(L):
                hv += packed[t:t + m] * mul[t]
            f = blk.astype(np.float64)
            s1 = np.r_[0.0, f.sum(1).cumsum()]
            s2 = np.r_[0.0, (f * f).sum(1).cumsum()]
            a1, a2 = (s1[L:] - s1[:-L]) / (L * w), (s2[L:] - s2[:-L]) / (L * w)
            keep = np.flatnonzero(np.sqrt(np.maximum(a2 - a1 * a1, 0.0)) >= float(s["min_std"]))
            out_h.append(hv[keep])
            out_f.append(np.full(len(keep), 2 * (w - 1) + orient, np.uint8))
            out_r.append(np.full(len(keep), role, np.uint8))
            out_p.append(keep.astype(np.uint16))
    if not out_h:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint8), np.zeros(0, np.uint8), np.zeros(0, np.uint16)
    return np.concatenate(out_h), np.concatenate(out_f), np.concatenate(out_r), np.concatenate(out_p)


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
        return {"area": 0, "grey": 0, "equal": 0.0, "raw_ncc": 0.0, "bp_ncc": 0.0, "ov_a": 0.0, "ov_b": 0.0, "oh": 0, "ow": 0}
    oa, ob = ga[y0:y1, x0:x1].astype(np.int16), gb[y0 - dy:y1 - dy, x0 - dx:x1 - dx].astype(np.int16)
    both = ma[y0:y1, x0:x1] & mb[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    fa = gaussian_filter(ga.astype(np.float32), 1.0) - gaussian_filter(ga.astype(np.float32), 4.0)
    fb = gaussian_filter(gb.astype(np.float32), 1.0) - gaussian_filter(gb.astype(np.float32), 4.0)
    area = int(oa.size)
    return {"area": area, "grey": int(both.sum()),
            "equal": round(float((oa[both] == ob[both]).mean()) if both.any() else 0.0, 4),
            "raw_ncc": round(_ncc(oa, ob), 4),
            "bp_ncc": round(_ncc(fa[y0:y1, x0:x1], fb[y0 - dy:y1 - dy, x0 - dx:x1 - dx]), 4),
            "ov_a": round(area / ga.size, 4), "ov_b": round(area / gb.size, 4), "oh": y1 - y0, "ow": x1 - x0}


_G: dict = {}


def _hash_one(i):
    return window_hashes(_G["files"][i], _G["s"])


def _strip_one(i):
    return strip_hashes(_G["files"][i], _G["s"])


def _size_one(i):
    with Image.open(_G["files"][i]) as im:
        return im.size[1], im.size[0]


def _verify_chunk(items):
    files = _G["files"]
    return [(i, j, dy, dx, v8, vs, verify(files[i], files[j], dy, dx)) for i, j, dy, dx, v8, vs in items]


def _run(fn, tasks: list, workers: int) -> list:
    if workers <= 1 or len(tasks) <= 1 or current_process().daemon:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=get_context("fork")) as ex:
        return list(ex.map(fn, tasks, chunksize=max(1, len(tasks) // (workers * 8))))


def settings_of(cfg: dict) -> dict:
    s = {"method": "exact_window_overlap v2 (k x k windows and edge strips)", "k": int(cfg["k"]),
         "min_std": float(cfg["min_std"]), "max_run": int(cfg["max_run"]), "seed": int(cfg["seed"]),
         "min_area": int(cfg["min_area"])}
    s["strips"] = {str(w): L for w, L in strip_lengths(s).items()}
    return s


def _runs(h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(sort order, run starts, run lengths) of equal values in h."""
    order = np.argsort(h, kind="stable")
    hs = h[order]
    starts = np.r_[0, np.flatnonzero(hs[1:] != hs[:-1]) + 1] if len(hs) else np.zeros(0, np.int64)
    return order, starts, np.diff(np.r_[starts, len(hs)])


def _window_candidates(parts, n: int, max_run: int) -> tuple[np.ndarray, dict]:
    """Keys (i, j, dy, dx) proposed by equal k x k windows in two crops (i < j)."""
    hv = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.uint64)
    ys = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, np.uint16)
    xs = np.concatenate([p[2] for p in parts]) if parts else np.zeros(0, np.uint16)
    cs = np.concatenate([np.full(len(p[0]), i, np.int64) for i, p in enumerate(parts)]) if parts else np.zeros(0, np.int64)
    order, starts, lens = _runs(hv)
    keys = []
    for size in range(2, max_run + 1):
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
    stats = {"windows": int(len(hv)), "longest_window_run": int(lens.max()) if len(lens) else 0,
             "ignored_windows": int(lens[lens > max_run].sum()) if len(lens) else 0}
    return (np.concatenate(keys) if keys else np.zeros(0, np.int64)), stats


def _strip_candidates(parts, sizes: list, n: int, max_run: int) -> tuple[np.ndarray, dict]:
    """Keys (i, j, dy, dx), i < j, proposed by equal edge-strip windows: a right (bottom) strip of crop A on a left (top)
    strip of the same thickness w of crop B places B at (pa - pb, W_A - w) (vertical) or (H_A - w, pa - pb) in A's frame."""
    hv = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.uint64)
    fam = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, np.uint8)
    role = np.concatenate([p[2] for p in parts]) if parts else np.zeros(0, np.uint8)
    pos = np.concatenate([p[3] for p in parts]).astype(np.int64) if parts else np.zeros(0, np.int64)
    cs = np.concatenate([np.full(len(p[0]), i, np.int64) for i, p in enumerate(parts)]) if parts else np.zeros(0, np.int64)
    hgt = np.array([s[0] for s in sizes], np.int64)
    wid = np.array([s[1] for s in sizes], np.int64)
    keys, longest, ignored = [], 0, 0
    for f in np.unique(fam):
        sel = np.flatnonzero(fam == f)
        w, orient = int(f) // 2 + 1, int(f) % 2
        order, starts, lens = _runs(hv[sel])
        order = sel[order]
        longest = max(longest, int(lens.max()) if len(lens) else 0)
        ignored += int(lens[lens > max_run].sum()) if len(lens) else 0
        for size in range(2, max_run + 1):
            st = starts[lens == size]
            if not len(st):
                continue
            cmb = np.array(list(itertools.permutations(range(size), 2)))    # ordered: (A side, B side)
            ia = order[(st[:, None] + cmb[None, :, 0]).ravel()]
            ib = order[(st[:, None] + cmb[None, :, 1]).ravel()]
            keep = (role[ia] == 1) & (role[ib] == 0) & (cs[ia] != cs[ib])
            ia, ib = ia[keep], ib[keep]
            a, b = cs[ia], cs[ib]
            if orient == 0:
                dy, dx = pos[ia] - pos[ib], wid[a] - w
            else:
                dy, dx = hgt[a] - w, pos[ia] - pos[ib]
            swap = a > b
            a, b = np.where(swap, b, a), np.where(swap, a, b)
            dy, dx = np.where(swap, -dy, dy), np.where(swap, -dx, dx)
            keys.append(((a * n + b) * (2 * OFF) + (dy + OFF)) * (2 * OFF) + (dx + OFF))
    stats = {"strip_windows": int(len(hv)), "longest_strip_run": longest, "ignored_strip_windows": ignored}
    return (np.concatenate(keys) if keys else np.zeros(0, np.int64)), stats


def _decode(keys: np.ndarray, n: int):
    dxs = keys % (2 * OFF) - OFF
    rest = keys // (2 * OFF)
    dys = rest % (2 * OFF) - OFF
    rest //= 2 * OFF
    return rest // n, rest % n, dys, dxs


def exposure_overlaps(paths: dict[str, Path], cfg: dict, cache: Path, workers: int = 1) -> dict:
    """{'settings', 'images', 'stats', 'overlaps': [[a, b, dy, dx, votes_window, votes_strip, oh, ow, area, grey, equal,
    raw_ncc, bp_ncc, ov_a, ov_b], ...]} with a < b relpaths and b's origin at (dy, dx) in a's frame (oh x ow: the overlap
    rectangle); cached in `cache` keyed by the image list and the settings."""
    rels = sorted(paths)
    s = settings_of(cfg)
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("images") == rels and c.get("settings") == s:
            return c
    files = [str(paths[r]) for r in rels]
    n = len(files)
    _G.update(files=files, s=s)
    try:
        wkeys, wstats = _window_candidates(_run(_hash_one, list(range(n)), workers), n, int(s["max_run"]))
        sizes = _run(_size_one, list(range(n)), workers)
        skeys, sstats = _strip_candidates(_run(_strip_one, list(range(n)), workers), sizes, n, int(s["max_run"]))
        uw, vw = np.unique(wkeys, return_counts=True)
        us, vs = np.unique(skeys, return_counts=True)
        allk = np.union1d(uw, us)
        v8 = np.zeros(len(allk), np.int64)
        v8[np.searchsorted(allk, uw)] = vw
        vst = np.zeros(len(allk), np.int64)
        vst[np.searchsorted(allk, us)] = vs
        ii, jj, dys, dxs = _decode(allk, n)
        items = [(int(i), int(j), int(y), int(x), int(a), int(b)) for i, j, y, x, a, b in zip(ii, jj, dys, dxs, v8, vst)]
        size = max(1, min(64, len(items) // max(1, workers * 8) or 1))
        res = []
        for part in _run(_verify_chunk, [items[q:q + size] for q in range(0, len(items), size)], workers):
            res += part
    finally:
        _G.pop("files", None)
        _G.pop("s", None)
    overlaps = [[rels[i], rels[j], dy, dx, a, b, d["oh"], d["ow"], d["area"], d["grey"], d["equal"], d["raw_ncc"],
                 d["bp_ncc"], d["ov_a"], d["ov_b"]] for i, j, dy, dx, a, b, d in res]
    stats = {"windows": wstats["windows"], "strip_windows": sstats["strip_windows"],
             "longest_window_run": wstats["longest_window_run"], "longest_strip_run": sstats["longest_strip_run"],
             "ignored_windows": wstats["ignored_windows"] + sstats["ignored_strip_windows"],
             "candidates_window": int(len(uw)), "candidates_strip": int(len(us)), "candidates": len(overlaps)}
    out = {"settings": s, "images": rels, "stats": stats, "overlaps": overlaps}
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmpf = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp{cache.suffix}")
    tmpf.write_text(json.dumps(out, indent=0))
    tmpf.replace(cache)
    return out


def exposure_links(found: dict, cfg: dict) -> list[dict]:
    """Verified overlaps that show one exposure: >= min_equal of the overlap's grey pixels equal, over >= min_area
    pixels of overlap of which >= min_area are grey in both crops. 'thin': the overlap is thinner than k px."""
    eq, area, k = float(cfg["min_equal"]), int(cfg["min_area"]), int(cfg["k"])
    out = []
    for a, b, dy, dx, v8, vs, oh, ow, ar, grey, e, raw, bp, ova, ovb in found["overlaps"]:
        if e >= eq and ar >= area and grey >= area:
            out.append({"a": a, "b": b, "dy": dy, "dx": dx, "votes": v8 + vs, "votes_window": v8, "votes_strip": vs,
                        "oh": oh, "ow": ow, "thin": min(oh, ow) < k, "area": ar, "equal": e, "raw_ncc": raw,
                        "bp_ncc": bp, "ov_a": ova, "ov_b": ovb})
    return out
