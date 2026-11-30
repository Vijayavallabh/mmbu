"""Shift-, crop-, stretch- and mirror-tolerant near-duplicate pairs by phase correlation (POC) on autocontrasted thumbnails,
for image sets whose copies of one radiograph were re-cropped, shifted, re-sized to the frame from crops of other aspect
ratios (so stretched along one axis), mirrored left-right, re-windowed or cut out of a wider side-by-side image
(digital_knee_xray). A whole-image hash (longhash_groups) misses such copies.

Views: every image gives its whole frame; an image wider than split_ratio x its height (two knees side by side) also gives
its left and right halves, each compared on its own, so a single-knee crop finds its half. A view is taken as
render.load_image shows it (16-bit images windowed), in grey, stretched between its 1st and 99th percentiles
(autocontrast) and resized to the thumbnail size (aspect ratio not kept). A thumbnail is mean-removed, Hann-windowed and
reduced to its phase-only spectrum (unit magnitude). Score of a view pair at a zoom (zx, zy): the highest peak of the
phase-correlation surface (inverse FFT of the normalised cross-power spectrum) within +-max_shift thumbnail pixels on both
axes, with the reference view zoomed about its centre (per axis: centre crop above 1, mean pad below 1). With `mirror`,
every query view is also tried mirrored left-right. Identical views score 1.0, unrelated radiographs about 0.1 on the full
thumbnails. The score of an image pair is the maximum over view pairs, mirroring, zooms and both directions (each image once
the query, once the reference). Zooming in and zooming out are not inverse operations here (a mean pad carries no content),
so each direction keeps its own zooms.

Coarse to fine, because the copies in digital_knee_xray are stretched by up to about 2 on either axis and an exhaustive
fine search over that range would take hours per run:
  stage 1 (coarse): every pair, both directions, on small thumbnails (coarse_width x coarse_height, +-coarse_max_shift)
    over the grid coarse_zoom_x x coarse_zoom_y; per direction the best score and the top_k zooms are kept.
  stage 2 (fine): the pairs whose coarse score (better direction) is >= candidate_min are scored again on the full
    thumbnails (width x height, +-max_shift), per direction over windows of +-refine_radius (step refine_step) around
    that direction's top_k coarse zooms. A pair's score is its best stage-2 score.
Both stages run in a pool of up to MAX_WORKERS threads (stage 1 by query image, stage 2 by reference image; numpy and
scipy.fft release the GIL, each thread uses one FFT thread), with exactly the scores of a serial run.
pairs() caches every stage-2 score >= floor in a JSON file, keyed by METHOD, the settings and each file's relpath, size
and mtime, and returns the pairs >= min_score. The key does not hash this module's code: a change to the scoring must
bump METHOD, or the old scores are reused.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

METHOD = "poc-v2"                                # in the cache key: bump it whenever the scoring code changes
MAX_WORKERS = 6                                  # the node is shared
CHUNK = 2048                                     # spectra per inverse-FFT batch
MIN_ZOOM = 0.3                                   # a refinement window never zooms below this
DEFAULTS = {"width": 128, "height": 64, "max_shift": 16, "split_ratio": 2.4, "mirror": True,
            "coarse_width": 64, "coarse_height": 32, "coarse_max_shift": 8,
            "coarse_zoom_x": [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
            "coarse_zoom_y": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
            "candidate_min": 0.3, "top_k": 3, "refine_radius": 0.1, "refine_step": 0.05, "floor": 0.25}


def params(spec: dict) -> dict:
    """The scoring settings (spec overrides DEFAULTS). min_score, the link cutoff, stays out of the cache key."""
    s = {k: spec.get(k, v) for k, v in DEFAULTS.items()}
    p = {"width": int(s["width"]), "height": int(s["height"]), "max_shift": int(s["max_shift"]),
         "split_ratio": float(s["split_ratio"]), "mirror": bool(s["mirror"]),
         "coarse_width": int(s["coarse_width"]), "coarse_height": int(s["coarse_height"]),
         "coarse_max_shift": int(s["coarse_max_shift"]),
         "coarse_zoom_x": sorted(float(x) for x in s["coarse_zoom_x"]),
         "coarse_zoom_y": sorted(float(y) for y in s["coarse_zoom_y"]),
         "candidate_min": float(s["candidate_min"]), "top_k": int(s["top_k"]),
         "refine_radius": float(s["refine_radius"]), "refine_step": float(s["refine_step"]), "floor": float(s["floor"])}
    if not (0 < p["floor"] <= float(spec["min_score"]) <= 1 and 0 < p["candidate_min"] < 1):
        raise ValueError("poc_groups: need 0 < floor <= min_score <= 1 and 0 < candidate_min < 1")
    if 2 * p["max_shift"] >= min(p["width"], p["height"]) or \
            2 * p["coarse_max_shift"] >= min(p["coarse_width"], p["coarse_height"]):
        raise ValueError("poc_groups: max_shift and coarse_max_shift must stay below half their thumbnail")
    if 1.0 not in p["coarse_zoom_x"] or 1.0 not in p["coarse_zoom_y"] or \
            min(p["coarse_zoom_x"] + p["coarse_zoom_y"]) < MIN_ZOOM:
        raise ValueError(f"poc_groups: both coarse zoom grids must include 1.0 and stay >= {MIN_ZOOM}")
    if not 1 <= p["top_k"] <= min(255, len(coarse_zooms(p))):
        raise ValueError("poc_groups: top_k must lie between 1 and the number of coarse zooms (at most 255)")
    if p["refine_step"] <= 0 or p["refine_radius"] < 0:
        raise ValueError("poc_groups: refine_step must be > 0 and refine_radius >= 0")
    return p


def coarse(p: dict) -> dict:
    """The stage-1 thumbnail geometry."""
    return dict(p, width=p["coarse_width"], height=p["coarse_height"], max_shift=p["coarse_max_shift"])


def coarse_zooms(p: dict) -> list[tuple[float, float]]:
    """(zx, zy) of the stage-1 grid, x-major."""
    return [(x, y) for x in p["coarse_zoom_x"] for y in p["coarse_zoom_y"]]


def window(z: tuple[float, float], p: dict) -> list[tuple[float, float]]:
    """The stage-2 zooms around one coarse zoom: +-refine_radius in steps of refine_step on both axes."""
    n = int(round(p["refine_radius"] / p["refine_step"]))
    offs = [k * p["refine_step"] for k in range(-n, n + 1)]
    return [(round(max(MIN_ZOOM, z[0] + dx), 4), round(max(MIN_ZOOM, z[1] + dy), 4)) for dx in offs for dy in offs]


def _resize(a: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.asarray(Image.fromarray(a, "F").resize((w, h), Image.BILINEAR), dtype=np.float32)


def _autocontrast(g: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(g, [1, 99])
    return np.clip((g - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)


def views(path: Path, p: dict) -> list[np.ndarray]:
    """Thumbnails (height x width of p, float32) of one image: the whole frame, plus both halves of a wide image."""
    from data_engine.render import load_image
    g = np.asarray(load_image(path).convert("L"), dtype=np.float32)
    h, w = g.shape
    parts = [g] + ([g[:, : w // 2], g[:, w // 2:]] if w > p["split_ratio"] * h else [])
    return [_resize(_autocontrast(v), p["width"], p["height"]) for v in parts]


def query_views(vs: list[np.ndarray], p: dict) -> list[np.ndarray]:
    """The views an image is queried with: its views, plus each mirrored left-right when p['mirror']."""
    return vs + ([np.ascontiguousarray(t[:, ::-1]) for t in vs] if p["mirror"] else [])


def zoom(t: np.ndarray, zx: float, zy: float) -> np.ndarray:
    """Zoom about the centre by zx, zy in the same frame (per axis: centre crop above 1, mean pad below 1)."""
    if zx == 1.0 and zy == 1.0:
        return t
    h, w = t.shape
    sw, sh = int(round(w * zx)), int(round(h * zy))
    z = _resize(t, sw, sh)
    out = np.full((h, w), float(t.mean()), np.float32)
    xs, xd = ((sw - w) // 2, 0) if sw >= w else (0, (w - sw) // 2)
    ys, yd = ((sh - h) // 2, 0) if sh >= h else (0, (h - sh) // 2)
    cw, ch = min(w, sw), min(h, sh)
    out[yd:yd + ch, xd:xd + cw] = z[ys:ys + ch, xs:xs + cw]
    return out


class _Scorer:
    """Phase-only spectra and windowed POC peaks for one thumbnail geometry."""

    def __init__(self, p: dict, workers: int):
        import scipy.fft as sfft
        self.fft, self.p = sfft, p
        self.W, self.H, m = p["width"], p["height"], p["max_shift"]
        self.hann = np.outer(np.hanning(self.H), np.hanning(self.W)).astype(np.float32)
        self.sy, self.sx = np.r_[0:m + 1, self.H - m:self.H], np.r_[0:m + 1, self.W - m:self.W]
        self.workers = max(1, min(MAX_WORKERS, int(workers)))

    def spectrum(self, t: np.ndarray) -> np.ndarray:
        f = self.fft.rfft2((t - t.mean()) * self.hann)
        return (f / np.maximum(np.abs(f), 1e-6)).astype(np.complex64)

    def _window_max(self, prod: np.ndarray) -> np.ndarray:
        """Highest value of each correlation surface within +-max_shift on both axes: the window wraps around, so it is
        the four corner blocks of the surface (sliced views, about twice as fast as gathering the window with sy, sx)."""
        surf = self.fft.irfft2(prod, s=(self.H, self.W), workers=self.workers)
        m, H, W = self.p["max_shift"], self.H, self.W
        if m == 0:
            return surf[:, 0, 0].copy()
        top, bot = surf[:, :m + 1], surf[:, H - m:]
        return np.maximum(np.maximum(top[:, :, :m + 1].max((1, 2)), top[:, :, W - m:].max((1, 2))),
                          np.maximum(bot[:, :, :m + 1].max((1, 2)), bot[:, :, W - m:].max((1, 2))))

    def peaks(self, refs: np.ndarray, query: np.ndarray) -> np.ndarray:
        """Highest windowed POC peak of each reference spectrum (n, H, W//2+1) against one query spectrum."""
        out = np.empty(len(refs), np.float32)
        for c0 in range(0, len(refs), CHUNK):
            out[c0:c0 + CHUNK] = self._window_max(refs[c0:c0 + CHUNK] * np.conj(query)[None])
        return out

    def best_per_query(self, refs: np.ndarray, queries: np.ndarray) -> np.ndarray:
        """Highest windowed POC peak over all reference spectra, for each query spectrum (m, H, W//2+1)."""
        out = np.empty(len(queries), np.float32)
        step = max(1, CHUNK // len(refs))
        for c0 in range(0, len(queries), step):
            q = queries[c0:c0 + step]
            prod = (refs[None] * np.conj(q)[:, None]).reshape(-1, *refs.shape[1:])
            out[c0:c0 + step] = self._window_max(prod).reshape(len(q), len(refs)).max(1)
        return out


def _run(fn, items, workers: int) -> None:
    """fn(x) for every x of items, in a pool of up to MAX_WORKERS threads (numpy and scipy.fft release the GIL during the
    heavy work, so the threads scale; each scores with one FFT thread). Serial when workers is 1."""
    nw = max(1, min(MAX_WORKERS, int(workers)))
    if nw == 1:
        for x in items:
            fn(x)
        return
    with ThreadPoolExecutor(nw) as ex:
        for _ in ex.map(fn, items):
            pass


def stage1(thumbs: list[list[np.ndarray]], p: dict, workers: int = MAX_WORKERS) -> tuple[np.ndarray, np.ndarray]:
    """Coarse scores from the coarse views `thumbs` (views(path, coarse(p))): S[i, j] = best peak of image i's query
    views against image j's views zoomed on the coarse grid (one direction; S[i, i] = 0), T[i, j] = the indices into
    coarse_zooms(p) of that direction's top_k zooms, best first. Rows i are scored in parallel (`workers` threads)."""
    pc, n, zs, k = coarse(p), len(thumbs), coarse_zooms(p), p["top_k"]
    S, T = np.zeros((n, n), np.float32), np.zeros((n, n, k), np.uint8)
    if n < 2:
        return S, T
    sc, nz, maxv = _Scorer(pc, 1), len(zs), max(len(vs) for vs in thumbs)
    r, slot = [], []
    for j, vs in enumerate(thumbs):
        for v, t in enumerate(vs):
            for kz, (zx, zy) in enumerate(zs):
                r.append(sc.spectrum(zoom(t, zx, zy)))
                slot.append((j * maxv + v) * nz + kz)
    R, slot = np.stack(r), np.asarray(slot)

    def row(i: int) -> None:
        acc = np.full(len(R), -1.0, np.float32)
        for t in query_views(thumbs[i], pc):
            np.maximum(acc, sc.peaks(R, sc.spectrum(t)), out=acc)
        dense = np.full(n * maxv * nz, -1.0, np.float32)
        dense[slot] = acc
        P = dense.reshape(n, maxv, nz).max(1)        # per reference image and zoom: best over its views and i's queries
        P[i] = -1.0
        top = np.argsort(-P, axis=1, kind="stable")[:, :k]
        S[i] = np.take_along_axis(P, top[:, :1], 1)[:, 0]
        S[i, i] = 0.0
        T[i] = top

    _run(row, range(n), workers)
    return S, T


def stage2(thumbs: list[list[np.ndarray]], cand: list[tuple[int, int, list]], p: dict,
           workers: int = MAX_WORKERS) -> dict[tuple[int, int], float]:
    """{(i, j): best peak, i < j} over the directional candidates [(q, r, zooms)]: image r's views zoomed at `zooms`
    against image q's query views, on the full views `thumbs` (views(path, p)). References r are scored in parallel
    (`workers` threads)."""
    sc = _Scorer(p, 1)
    by_ref = defaultdict(list)
    for q, r, zs in cand:
        by_ref[r].append((q, zs))
    queries = {q: np.stack([sc.spectrum(t) for t in query_views(thumbs[q], p)]) for q in sorted({c[0] for c in cand})}
    parts: dict[int, dict[tuple[int, int], float]] = {}

    def ref(r: int) -> None:
        items = by_ref[r]
        allz = sorted({z for _, zs in items for z in zs})
        pos, nzr, nv = {z: k for k, z in enumerate(allz)}, len(allz), len(thumbs[r])
        R = np.stack([sc.spectrum(zoom(t, zx, zy)) for t in thumbs[r] for zx, zy in allz])   # view-major rows
        got: dict[tuple[int, int], float] = {}
        for q, zs in items:
            rows = np.asarray([v * nzr + pos[z] for v in range(nv) for z in zs])
            key = (min(q, r), max(q, r))
            got[key] = max(got.get(key, 0.0), float(sc.best_per_query(R[rows], queries[q]).max()))
        parts[r] = got

    _run(ref, sorted(by_ref), workers)
    best: dict[tuple[int, int], float] = {}
    for r in sorted(parts):
        for key, peak in parts[r].items():
            best[key] = max(best.get(key, 0.0), peak)
    return best


def candidates(S: np.ndarray, T: np.ndarray, p: dict) -> list[tuple[int, int, list]]:
    """Directional stage-2 candidates of the pairs whose better coarse direction scores >= candidate_min: both
    directions of each such pair, each with the windows around its own top_k coarse zooms."""
    zs = coarse_zooms(p)
    iu, ju = np.nonzero(np.triu(np.maximum(S, S.T) >= p["candidate_min"], 1))
    out = []
    for i, j in zip(iu.tolist(), ju.tolist()):
        for q, r in ((i, j), (j, i)):
            out.append((q, r, sorted({w for kz in T[q, r].tolist() for w in window(zs[kz], p)})))
    return out


def pairs(paths: dict[str, Path], spec: dict, cache: Path, workers: int = MAX_WORKERS,
          stats=None) -> list[tuple[str, str, float]]:
    """[(relpath a, relpath b, score)] with a < b and score >= spec['min_score'], in relpath order. Every stage-2 score
    >= floor is cached in `cache` and reused while the method, the settings and every file (relpath, size, mtime) are
    unchanged. `stats` (a Counter), when given, receives the pair counts of both stages."""
    p = params(spec)
    rels = sorted(paths)
    st = {r: os.stat(paths[r]) for r in rels}
    images = [[r, st[r].st_size, st[r].st_mtime_ns] for r in rels]
    key = hashlib.sha1(json.dumps({"method": METHOD, "params": p, "images": images}, sort_keys=True).encode()).hexdigest()
    old = json.loads(cache.read_text()) if cache.exists() else {}
    if old.get("key") != key:
        S, T = stage1([views(paths[r], coarse(p)) for r in rels], p, workers)
        cand = candidates(S, T, p)
        refined = stage2([views(paths[r], p) for r in rels], cand, p, workers)
        scored = sorted([rels[i], rels[j], round(s, 4)] for (i, j), s in refined.items() if s >= p["floor"])
        old = {"key": key, "method": METHOD, "params": p, "images": len(rels),
               "pairs_scored": len(rels) * (len(rels) - 1) // 2, "stage2_candidates": len(refined),
               "stage2_zooms": sum(len(c[2]) for c in cand), "pairs": scored}
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f".{cache.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(old, indent=0))
        os.replace(tmp, cache)
    cut = float(spec["min_score"])
    if stats is not None:
        stats["poc_pairs_scored"] += old["pairs_scored"]
        stats["poc_stage2_candidates"] += old["stage2_candidates"]
        stats["poc_pairs_ge_floor"] += len(old["pairs"])
    return [(a, b, s) for a, b, s in old["pairs"] if s >= cut]
