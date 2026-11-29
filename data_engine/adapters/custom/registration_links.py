"""Registration-NCC copy links: scale- and crop-tolerant detection of crops cut from one exposure (registry rus_chn_*).

A hash of the whole crop (near_dup_tiers) misses a copy as soon as the second crop was cut from a re-scaled radiograph
with a slightly different box. This module registers every pair of crops instead:

Canonical frame: each crop is read as grey, resized (bicubic) so that its short side is a fixed number of pixels, and
band-passed (difference of Gaussians, sigma1/sigma2 px) after resizing, so two copies of one exposure at different
resolutions land on the same scale up to the difference of their boxes.
Coarse pass (exhaustive, no prefilter): for EVERY ordered pair (i, j) of the images, the central t x t square of i's
band-passed canonical crop is matched (normalized cross-correlation, every position where it lies inside, FFT) against
j's band-passed crop resized by each of `scales`; the pair score is the best NCC over both orders, scales and positions.
Long sides are cut to long_ratio x the short side around the centre first. Pairs scoring >= coarse_floor, and each
image's top_k partners, are candidates.
Refine pass (candidates only): at short side R the central t x t square is matched in both directions over a fine
scale grid around the coarse scale; at the best alignment the NCC of the WHOLE registered overlap is computed on the
grey crops (raw_ncc) and on the band-passed crops (bp_ncc), with the overlap's share of each crop (ov_a, ov_b).
Polish pass (refined candidates with bp_ncc >= polish floor): the refine grid leaves up to half a scale step and half a
pixel of misregistration, about a pixel at the overlap's edges, which costs a true copy several hundredths of bp_ncc;
both NCCs are recomputed at the best pose over fine scale factors and sub-pixel shifts around the refine alignment
(bilinear sampling). Two different exposures gain little from this, a copy goes to ~1.
Cache: <cache> holds the search settings, the image list, every refined candidate with bp_ncc >= store_floor and the
polish rows (under their own settings, so a polish change never repeats the search); recomputed when either changes.
The link decision (copy_links: thresholds on the polished bp_ncc, raw_ncc and the overlap) is applied after loading, so
the thresholds can be calibrated without searching again. Work is spread over a fork process pool (workers); the coarse
arrays are shared through a memory map in /dev/shm (or the cache folder) and removed afterwards.
"""
from __future__ import annotations

import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import current_process, get_context
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

_G: dict = {}                                         # fork-shared state of the running pass


# ---- image primitives --------------------------------------------------------------------------------------------
def grey(path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("L").convert("F")


def resize_short(im: Image.Image, short: int) -> np.ndarray:
    """Bicubic resize so that the short side is `short` px (aspect kept)."""
    w, h = im.size
    if w <= h:
        size = (short, max(short, round(h * short / w)))
    else:
        size = (max(short, round(w * short / h)), short)
    return np.asarray(im.resize(size, Image.BICUBIC), dtype=np.float32)


def crop_long(a: np.ndarray, max_long: int) -> tuple[np.ndarray, int, int]:
    h, w = a.shape
    oy, ox = max(0, (h - max_long) // 2), max(0, (w - max_long) // 2)
    return a[oy:oy + min(h, max_long), ox:ox + min(w, max_long)], oy, ox


def bandpass(a: np.ndarray, s1: float, s2: float) -> np.ndarray:
    return (gaussian_filter(a, s1, mode="reflect") - gaussian_filter(a, s2, mode="reflect")).astype(np.float32)


def window_inv_norm(b: np.ndarray, t: int) -> np.ndarray:
    """1 / ||window - mean|| for every t x t window lying inside b (valid positions); 0 for a flat window."""
    h, w = b.shape
    if h < t or w < t:
        return np.zeros((0, 0), np.float32)
    x = b.astype(np.float64)
    c1 = np.zeros((h + 1, w + 1))
    c2 = np.zeros((h + 1, w + 1))
    c1[1:, 1:] = x.cumsum(0).cumsum(1)
    c2[1:, 1:] = (x * x).cumsum(0).cumsum(1)
    s1 = c1[t:, t:] - c1[:-t, t:] - c1[t:, :-t] + c1[:-t, :-t]
    s2 = c2[t:, t:] - c2[:-t, t:] - c2[t:, :-t] + c2[:-t, :-t]
    var = s2 - s1 * s1 / (t * t)
    floor = 1e-6 * max(float(x.var()), 1e-12) * t * t
    return np.where(var > floor, 1.0 / np.sqrt(np.maximum(var, floor)), 0.0).astype(np.float32)


def centre_template(b: np.ndarray, t: int) -> tuple[np.ndarray, int, int]:
    """The central t x t square of b, zero mean and unit norm, with its top-left corner."""
    h, w = b.shape
    ty, tx = (h - t) // 2, (w - t) // 2
    T = b[ty:ty + t, tx:tx + t].astype(np.float64)
    T -= T.mean()
    n = float(np.linalg.norm(T))
    return (T / n if n > 0 else T).astype(np.float32), ty, tx


def _pad(a: np.ndarray, P: int) -> np.ndarray:
    out = np.zeros((P, P), np.float32)
    out[:a.shape[0], :a.shape[1]] = a
    return out


def ncc(u: np.ndarray, v: np.ndarray) -> float:
    u = u.astype(np.float64) - u.mean()
    v = v.astype(np.float64) - v.mean()
    n = float(np.sqrt((u * u).sum() * (v * v).sum()))
    return float((u * v).sum() / n) if n > 0 else 0.0


# ---- coarse pass -----------------------------------------------------------------------------------------------------
def coarse_prep(path, c: dict):
    """(conj FFT of the centre template, FFTs of the band-passed crop at every scale, inverse window norms)."""
    M, t, P = int(c["short"]), int(c["t"]), int(c["P"])
    s1, s2 = c["bp"]
    L = float(c["long_ratio"])
    im = grey(path)
    b, _, _ = crop_long(bandpass(resize_short(im, M), s1, s2), round(L * M))
    T, _, _ = centre_template(b, t)
    tf = np.conj(np.fft.rfft2(_pad(T, P))).astype(np.complex64)
    fs = np.zeros((len(c["scales"]), P, P // 2 + 1), np.complex64)
    inv = np.zeros((len(c["scales"]), P, P), np.float32)
    for k, s in enumerate(c["scales"]):
        bs, _, _ = crop_long(bandpass(resize_short(im, max(t, round(M * s))), s1, s2), min(P, round(L * M * s)))
        fs[k] = np.fft.rfft2(_pad(bs, P))
        w = window_inv_norm(bs, t)
        inv[k, :w.shape[0], :w.shape[1]] = w
    return tf, fs, inv


def _coarse_prep_range(args):
    lo, hi = args
    paths, c = _G["paths"], _G["coarse"]
    TF, FS, INV = (np.memmap(_G[k], dtype=d, mode="r+", shape=s) for k, d, s in _G["maps"])
    for i in range(lo, hi):
        TF[i], FS[i], INV[i] = coarse_prep(paths[i], c)
    for m in (TF, FS, INV):
        m.flush()
    return hi - lo


def _coarse_rows(args):
    """Best NCC (and scale index) of templates lo..hi-1 against every image."""
    lo, hi = args
    P, chunk = int(_G["coarse"]["P"]), 128
    TF, FS, INV = (np.memmap(_G[k], dtype=d, mode="r", shape=s) for k, d, s in _G["maps"])
    n = FS.shape[0]
    best = np.zeros((hi - lo, n), np.float32)
    kbest = np.zeros((hi - lo, n), np.uint8)
    for i in range(lo, hi):
        tf = np.asarray(TF[i])
        for j0 in range(0, n, chunk):
            corr = np.fft.irfft2(np.asarray(FS[j0:j0 + chunk]) * tf, s=(P, P), axes=(-2, -1))
            corr *= INV[j0:j0 + chunk]
            m = corr.reshape(corr.shape[0], corr.shape[1], -1).max(-1)
            best[i - lo, j0:j0 + chunk] = m.max(1)
            kbest[i - lo, j0:j0 + chunk] = m.argmax(1)
    return lo, hi, best, kbest


def _pool(workers: int, n_tasks: int):
    if workers <= 1 or n_tasks <= 1 or current_process().daemon:
        return None
    return ProcessPoolExecutor(max_workers=min(workers, n_tasks), mp_context=get_context("fork"))


def _run(fn, tasks: list, workers: int) -> list:
    ex = _pool(workers, len(tasks))
    if ex is None:
        return [fn(t) for t in tasks]
    with ex:
        return list(ex.map(fn, tasks))


def coarse_candidates(paths: list, c: dict, workers: int, tmp_dir: Path) -> tuple[list, dict]:
    """[(i, j, score, scale of j relative to i in the best order, order)] for i < j, plus stats."""
    n = len(paths)
    M, P, S = int(c["short"]), int(c["P"]), len(c["scales"])
    shapes = {"tf": (n, P, P // 2 + 1), "fs": (n, S, P, P // 2 + 1), "inv": (n, S, P, P)}
    dtypes = {"tf": np.complex64, "fs": np.complex64, "inv": np.float32}
    base = Path("/dev/shm") if Path("/dev/shm").is_dir() else tmp_dir
    tmp = Path(tempfile.mkdtemp(prefix="reglinks_", dir=base))
    try:
        maps = []
        for k in ("tf", "fs", "inv"):
            f = tmp / f"{k}.dat"
            np.memmap(f, dtype=dtypes[k], mode="w+", shape=shapes[k]).flush()
            _G[k] = str(f)
            maps.append((k, dtypes[k], shapes[k]))
        _G.update(paths=[str(p) for p in paths], coarse=c, maps=maps)
        step = max(1, min(64, n // max(1, workers * 4) or 1))
        _run(_coarse_prep_range, [(lo, min(n, lo + step)) for lo in range(0, n, step)], workers)
        best = np.zeros((n, n), np.float32)
        kbest = np.zeros((n, n), np.uint8)
        rows = max(1, min(8, n // max(1, workers * 8) or 1))
        for lo, hi, b, kb in _run(_coarse_rows, [(lo, min(n, lo + rows)) for lo in range(0, n, rows)], workers):
            best[lo:hi], kbest[lo:hi] = b, kb
    finally:
        for k in ("tf", "fs", "inv", "paths", "coarse", "maps"):
            _G.pop(k, None)
        for f in tmp.glob("*.dat"):
            f.unlink()
        tmp.rmdir()
    np.fill_diagonal(best, -1.0)
    sym = np.maximum(best, best.T)
    floor, top_k = float(c["coarse_floor"]), int(c["top_k"])
    keep = np.triu(sym >= floor, 1)
    if top_k > 0 and n > 1:
        nb = np.argsort(-sym, axis=1)[:, :min(top_k, n - 1)]
        tk = np.zeros((n, n), bool)
        tk[np.repeat(np.arange(n), nb.shape[1]), nb.ravel()] = True
        keep |= np.triu(tk | tk.T, 1)
    out = []
    for i, j in zip(*np.nonzero(keep)):
        i, j = int(i), int(j)
        if best[i, j] >= best[j, i]:
            out.append((i, j, float(sym[i, j]), float(c["scales"][kbest[i, j]]), 0))
        else:
            out.append((i, j, float(sym[i, j]), float(c["scales"][kbest[j, i]]), 1))
    stats = {"pairs_scored": n * (n - 1) // 2, "candidates": len(out),
             "above_floor": int(np.triu(sym >= floor, 1).sum())}
    return out, stats


# ---- refine pass -------------------------------------------------------------------------------------------------
def refine_pair(path_a, path_b, r: dict, hint: float = 1.0, order: int = 0) -> dict:
    """Best template alignment of a and b over both orders and a fine scale grid around the coarse scale, then the
    raw and band-passed NCC of the whole registered overlap. scale = size of the matched crop relative to the
    template's crop; dy, dx = offset of the matched crop's frame in the template crop's frame (canonical px)."""
    R, t, P, L = int(r["short"]), int(r["t"]), int(r["P"]), float(r["long_ratio"])
    s1, s2 = r["bp"]
    steps = [2 ** (k / float(r["steps_per_octave"])) for k in range(-int(r["half_steps"]), int(r["half_steps"]) + 1)]
    ims = (grey(path_a), grey(path_b))
    hint_ab = hint if order == 0 else 1.0 / hint
    best, frames = None, {}
    for d in (0, 1):
        A, B = (ims[0], ims[1]) if d == 0 else (ims[1], ims[0])
        a_raw = resize_short(A, R)
        a_bp = bandpass(a_raw, s1, s2)
        a_c, oy, ox = crop_long(a_bp, round(L * R))
        T, ty, tx = centre_template(a_c, t)
        tf = np.conj(np.fft.rfft2(_pad(T, P)))
        centre = hint_ab if d == 0 else 1.0 / hint_ab
        for s in sorted({round(centre * f, 4) for f in steps}):
            m = max(t, round(R * s))
            b_raw = resize_short(B, m)
            b_bp = bandpass(b_raw, s1, s2)
            b_c, boy, box = crop_long(b_bp, P)
            w = window_inv_norm(b_c, t)
            if w.size == 0:
                continue
            corr = np.fft.irfft2(np.fft.rfft2(_pad(b_c, P)) * tf, s=(P, P))[:w.shape[0], :w.shape[1]] * w
            k = int(np.argmax(corr))
            y, x = divmod(k, corr.shape[1])
            v = float(corr[y, x])
            if best is None or v > best[0]:
                best = (v, d, s, y + boy - (oy + ty), x + box - (ox + tx))
                frames = {"a": (a_raw, a_bp), "b": (b_raw, b_bp)}
    out = {"tm_ncc": 0.0, "order": 0, "scale": 1.0, "dy": 0, "dx": 0, "raw_ncc": 0.0, "bp_ncc": 0.0, "ov_a": 0.0,
           "ov_b": 0.0}
    if best is None:
        return out
    v, d, s, dy, dx = best
    (a_raw, a_bp), (b_raw, b_bp) = frames["a"], frames["b"]
    ha, wa = a_raw.shape
    hb, wb = b_raw.shape
    y0, y1, x0, x1 = max(0, -dy), min(ha, hb - dy), max(0, -dx), min(wa, wb - dx)
    out.update(tm_ncc=round(v, 4), order=d, scale=s, dy=int(dy), dx=int(dx))
    if y1 - y0 < 8 or x1 - x0 < 8:
        return out
    area = (y1 - y0) * (x1 - x0)
    ov_t, ov_m = area / (ha * wa), area / (hb * wb)
    out.update(raw_ncc=round(ncc(a_raw[y0:y1, x0:x1], b_raw[y0 + dy:y1 + dy, x0 + dx:x1 + dx]), 4),
               bp_ncc=round(ncc(a_bp[y0:y1, x0:x1], b_bp[y0 + dy:y1 + dy, x0 + dx:x1 + dx]), 4),
               ov_a=round(ov_t if d == 0 else ov_m, 3), ov_b=round(ov_m if d == 0 else ov_t, 3))
    return out


def _refine_chunk(items):
    paths, r = _G["paths"], _G["refine"]
    return [(i, j, sc, refine_pair(paths[i], paths[j], r, hint, order)) for i, j, sc, hint, order in items]


# ---- polish pass -------------------------------------------------------------------------------------------------
def polish_pair(path_a, path_b, cand: list, r: dict, p: dict) -> tuple[float, float]:
    """(bp_ncc, raw_ncc) of the registered overlap at the best pose near the refine alignment of `cand`: scale factors
    2^(k / scale_steps_per_octave), |k| <= scale_half_steps, about the overlap centre, and sub-pixel shifts (`shifts` px
    on each axis), the matched crop sampled bilinearly; the refine values if nothing beats them. The refine grid
    (2^(1/steps_per_octave) scale steps, whole-pixel shifts) can leave a copy about a pixel off at the overlap edges,
    which lowers its band-passed NCC; two different exposures do not gain from a sub-pixel move."""
    from scipy.ndimage import map_coordinates
    _, _, _, _, raw0, bp0, _, _, s, order, dy, dx = cand
    R, t = int(r["short"]), int(r["t"])
    s1, s2 = r["bp"]
    A, B = (path_a, path_b) if order == 0 else (path_b, path_a)
    a_raw = resize_short(grey(A), R)
    b_raw = resize_short(grey(B), max(t, round(R * s)))
    a_bp, b_bp = bandpass(a_raw, s1, s2), bandpass(b_raw, s1, s2)
    ha, wa = a_raw.shape
    hb, wb = b_raw.shape
    y0, y1, x0, x1 = max(0, -dy) + 2, min(ha, hb - dy) - 2, max(0, -dx) + 2, min(wa, wb - dx) - 2
    if y1 - y0 < 8 or x1 - x0 < 8:
        return bp0, raw0
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    cy, cx = (y0 + y1 - 1) / 2.0, (x0 + x1 - 1) / 2.0
    fa_bp, fa_raw = a_bp[y0:y1, x0:x1], a_raw[y0:y1, x0:x1]
    spo, half = float(p["scale_steps_per_octave"]), int(p["scale_half_steps"])
    best_v, best_q = bp0, None
    for k in range(-half, half + 1):
        g = 2.0 ** (k / spo)
        for ey in p["shifts"]:
            for ex in p["shifts"]:
                qy = cy + dy + ey + g * (yy - cy)
                qx = cx + dx + ex + g * (xx - cx)
                ok = (qy >= 0) & (qy <= hb - 1) & (qx >= 0) & (qx <= wb - 1)
                if ok.mean() < 0.9:
                    continue
                v = ncc(fa_bp[ok], map_coordinates(b_bp, [qy[ok], qx[ok]], order=1))
                if v > best_v:
                    best_v, best_q = v, (qy[ok], qx[ok], ok)
    if best_q is None:
        return bp0, raw0
    qy, qx, ok = best_q
    return round(best_v, 4), round(ncc(fa_raw[ok], map_coordinates(b_raw, [qy, qx], order=1)), 4)


def _polish_chunk(items):
    paths, r, p = _G["pol_paths"], _G["pol_refine"], _G["polish"]
    return [(k, polish_pair(paths[c[0]], paths[c[1]], c, r, p)) for k, c in items]


def polish_settings(cfg: dict) -> dict | None:
    p = cfg.get("polish")
    if not p:
        return None
    return {"floor": float(p["floor"]), "scale_steps_per_octave": int(p["scale_steps_per_octave"]),
            "scale_half_steps": int(p["scale_half_steps"]), "shifts": [float(x) for x in p["shifts"]]}


# ---- cached search and link decision -----------------------------------------------------------------------------
def settings_of(cfg: dict) -> dict:
    c, r = cfg["coarse"], cfg["refine"]
    return {"method": "registration_ncc v1",
            "coarse": {"short": int(c["short"]), "t": int(c["t"]), "P": int(c["P"]), "long_ratio": float(c["long_ratio"]),
                       "bp": [float(x) for x in c["bp"]], "scales": [float(s) for s in c["scales"]],
                       "coarse_floor": float(c["coarse_floor"]), "top_k": int(c["top_k"])},
            "refine": {"short": int(r["short"]), "t": int(r["t"]), "P": int(r["P"]), "long_ratio": float(r["long_ratio"]),
                       "bp": [float(x) for x in r["bp"]], "steps_per_octave": int(r["steps_per_octave"]),
                       "half_steps": int(r["half_steps"])},
            "store_floor": float(cfg["store_floor"])}


def _write(cache: Path, out: dict) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmpf = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp{cache.suffix}")
    tmpf.write_text(json.dumps(out, indent=0))
    tmpf.replace(cache)


def registration_candidates(paths: dict[str, Path], cfg: dict, cache: Path, workers: int = 1) -> dict:
    """{'settings', 'images', 'stats', 'candidates': [[a, b, coarse, tm_ncc, raw_ncc, bp_ncc, ov_a, ov_b, scale, order,
    dy, dx], ...] (a < b relpaths), 'polish': {'settings', 'rows': [[a, b, bp_ncc, raw_ncc], ...]}}, cached in `cache`
    keyed by the image list and the search settings; the polish of the candidates with bp_ncc >= polish floor is kept
    in the same file under its own settings, so changing it never repeats the search."""
    rels = sorted(paths)
    settings = settings_of(cfg)
    out = None
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("images") == rels and c.get("settings") == settings:
            out = c
    if out is None:
        files = [paths[r] for r in rels]
        coarse, stats = coarse_candidates(files, settings["coarse"], workers, cache.parent)
        _G.update(paths=[str(p) for p in files], refine=settings["refine"])
        try:
            size = max(1, min(256, len(coarse) // max(1, workers * 8) or 1))
            res = []
            for part in _run(_refine_chunk, [coarse[k:k + size] for k in range(0, len(coarse), size)], workers):
                res += part
        finally:
            _G.pop("paths", None)
            _G.pop("refine", None)
        cands = [[rels[i], rels[j], round(sc, 4), d["tm_ncc"], d["raw_ncc"], d["bp_ncc"], d["ov_a"], d["ov_b"],
                  d["scale"], d["order"], d["dy"], d["dx"]]
                 for i, j, sc, d in res if d["bp_ncc"] >= settings["store_floor"]]
        stats.update(refined=len(res), stored=len(cands))
        out = {"settings": settings, "images": rels, "stats": stats, "candidates": cands}
        _write(cache, out)
    pol = polish_settings(cfg)
    if pol is not None and (out.get("polish") or {}).get("settings") != pol:
        todo = [(k, c) for k, c in enumerate(out["candidates"]) if c[5] >= pol["floor"]]
        _G.update(pol_paths={r: str(paths[r]) for r in rels}, pol_refine=settings["refine"], polish=pol)
        try:
            size = max(1, min(64, len(todo) // max(1, workers * 8) or 1))
            res = []
            for part in _run(_polish_chunk, [todo[k:k + size] for k in range(0, len(todo), size)], workers):
                res += part
        finally:
            for k in ("pol_paths", "pol_refine", "polish"):
                _G.pop(k, None)
        rows = [[out["candidates"][k][0], out["candidates"][k][1], v[0], v[1]] for k, v in sorted(res)]
        out["polish"] = {"settings": pol, "rows": rows}
        _write(cache, out)
    return out


def scored_pairs(found: dict) -> list[dict]:
    """The candidates as dicts, bp_ncc / raw_ncc replaced by their polished values where a polish row exists."""
    pol = {(a, b): (bp, raw) for a, b, bp, raw in ((found.get("polish") or {}).get("rows") or [])}
    out = []
    for c in found["candidates"]:
        bp, raw = pol.get((c[0], c[1]), (c[5], c[4]))
        out.append({"a": c[0], "b": c[1], "coarse": c[2], "bp_ncc": bp, "raw_ncc": raw, "bp_refine": c[5],
                    "ov_a": c[6], "ov_b": c[7], "scale": c[8]})
    return out


def copy_links(found: dict, thresholds: dict) -> list[dict]:
    """Scored pairs that are copies of one exposure: bp_ncc >= thresholds.bp_ncc and raw_ncc >= thresholds.raw_ncc
    (polished values), with the registered overlap covering >= thresholds.overlap of the smaller crop."""
    bp, raw, ov = float(thresholds["bp_ncc"]), float(thresholds["raw_ncc"]), float(thresholds["overlap"])
    return [s for s in scored_pairs(found) if s["bp_ncc"] >= bp and s["raw_ncc"] >= raw and max(s["ov_a"], s["ov_b"]) >= ov]
