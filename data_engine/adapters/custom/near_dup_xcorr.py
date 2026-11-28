"""Shift-tolerant near-duplicate scores (normalised cross-correlation) for frame datasets that publish no video id
(registry chile_ear_imagery).

Why: the long DCT hash (near_dup_tiers) compares two frames position by position. Frames of one handheld video
otoscopy differ by camera motion, so same-video pairs sit at long-hash 0.43-0.58 and the hash tiers cannot link them.
Two scores, each on grey frames padded to a square with their mean and resized bilinearly to res x res:

  frame     whole-frame NCC: zero-mean, unit-norm frames, maximum over shifts |dy|, |dx| <= max_shift of their
            cross-correlation (zero padding, FFT). The definition of crop_groups.xcorr_pairs (andrology adapters).
            Weakness on otoscopy: the dark speculum ring is fixed to the camera while the eardrum moves under it, so
            the ring and the overall bright-disc layout dominate the score: on chile_ear, frames of different classes
            (different ears) reach 0.946.
  template  central-template NCC (Lewis' fast normalised cross-correlation): after a Gaussian blur (sigma in res
            pixels; it damps hair, specular and JPEG texture), the central tpl x tpl crop of frame a (inside the
            speculum ring) is searched in frame b at offsets within +-max_shift of the centre position, each window of
            b normalised by its own mean and norm. The score of a pair is the smaller of the two directions (a's
            template in b, b's template in a), so a featureless template that matches anywhere does not link by
            itself. Weakness: a large saturated glare region in the template (half the field white, half dark)
            matches any frame with the same light/dark split.

Tiers (adapter_args.near_dup_xcorr): a list of tiers, each a list of conditions that must all hold; a condition is one
score's settings plus min_score, e.g. [{mode: frame, res: 64, max_shift: 8, min_score: 0.94}, {mode: template, res: 64,
tpl: 32, max_shift: 12, blur: 1.5, min_score: 0.80}] links a pair whose whole-frame score reaches 0.94 only when its
central content agrees too. xcorr_links(paths, tiers, cache) links every pair that meets all conditions of at least one
tier (scores rounded to 4 decimals before the comparison; each distinct score is computed once) and caches the links in
JSON keyed by the image list and the tiers. frame_scores and template_scores also take two image lists (queries x
references), for scoring other frames against these.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError

SCORE_KEYS = {"frame": ("mode", "res", "max_shift"), "template": ("mode", "res", "tpl", "max_shift", "blur")}


def load_grey(path: Path) -> np.ndarray:
    """The frame as a square float32 grey array: padded to a square with its mean grey value (centred), full size."""
    with Image.open(path) as im:
        g = np.asarray(im.convert("L"), dtype=np.float32)
    h, w = g.shape
    m = max(h, w)
    if h == w:
        return g
    sq = np.full((m, m), float(g.mean()), dtype=np.float32)
    sq[(m - h) // 2:(m - h) // 2 + h, (m - w) // 2:(m - w) // 2 + w] = g
    return sq


def _resized(sq: np.ndarray, res: int) -> np.ndarray:
    return np.asarray(Image.fromarray(sq).resize((res, res), Image.BILINEAR), dtype=np.float64)   # float32 -> mode F


def check_condition(c) -> dict:
    """One condition ({score settings..., min_score}) normalised; raises on missing or extra keys and on values out of
    range (see SCORE_KEYS)."""
    keys = SCORE_KEYS.get(c.get("mode")) if isinstance(c, dict) else None
    if keys is None or set(c) != set(keys) | {"min_score"}:
        raise AdapterError(f"near_dup_xcorr condition {c!r}: needs exactly {sorted(set(keys or ('mode',)) | {'min_score'})}")
    res, ms, score = c["res"], c["max_shift"], c["min_score"]
    tpl = c.get("tpl", res)
    ok = isinstance(res, int) and res >= 8 and isinstance(ms, int) and ms >= 0 and isinstance(tpl, int) and \
        isinstance(score, (int, float)) and 0 < float(score) <= 1
    if ok and c["mode"] == "frame":
        ok = ms < res
    if ok and c["mode"] == "template":
        c0 = (res - tpl) // 2
        ok = 2 <= tpl < res and c0 - ms >= 0 and c0 + ms + tpl <= res and isinstance(c["blur"], (int, float)) \
            and c["blur"] >= 0
    if not ok:
        raise AdapterError(f"near_dup_xcorr condition out of range: {c!r}")
    out = {**c, "min_score": float(score)}
    if c["mode"] == "template":
        out["blur"] = float(c["blur"])
    return out


def check_tiers(tiers) -> list[list[dict]]:
    """adapter_args.near_dup_xcorr as a non-empty list of tiers, each a non-empty list of conditions; raises on
    anything else."""
    if not isinstance(tiers, list) or not tiers:
        raise AdapterError(f"near_dup_xcorr needs a non-empty list of tiers, got {tiers!r}")
    out = []
    for t in tiers:
        if not isinstance(t, list) or not t:
            raise AdapterError(f"near_dup_xcorr tier {t!r}: needs a non-empty list of conditions")
        out.append([check_condition(c) for c in t])
    return out


def score_key(c: dict) -> tuple:
    """The settings that define a score (a condition without its min_score)."""
    return tuple(c[k] for k in SCORE_KEYS[c["mode"]])


def frame_scores(a: list[np.ndarray], b: list[np.ndarray] | None, res: int, max_shift: int,
                 workers: int = 4) -> np.ndarray:
    """|a| x |b| (b None: a x a) whole-frame NCC scores of square grey frames (load_grey)."""
    import scipy.fft as sfft

    def prep(imgs):
        x = np.stack([_resized(g, res).astype(np.float32) for g in imgs])
        x -= x.mean(axis=(1, 2), keepdims=True)
        norm = np.sqrt((x.astype(np.float64) ** 2).sum(axis=(1, 2), keepdims=True)).astype(np.float32)
        return x / np.where(norm > 0, norm, 1.0)

    size = 2 * res
    fa = sfft.rfft2(prep(a), s=(size, size), workers=workers)
    fb = fa if b is None else sfft.rfft2(prep(b), s=(size, size), workers=workers)
    rows = np.r_[np.arange(0, max_shift + 1), np.arange(size - max_shift, size)]
    out = np.zeros((len(a), len(fb)), dtype=np.float32)
    for i in range(len(a)):
        corr = sfft.irfft2(fa[i][None] * np.conj(fb), s=(size, size), workers=workers)
        out[i] = corr[:, rows][:, :, rows].reshape(len(fb), -1).max(axis=1)
    return out


def _template_in(src: np.ndarray, dst: np.ndarray, tpl: int, max_shift: int, workers: int) -> np.ndarray:
    """|src| x |dst|: best locally normalised correlation of each src frame's central template inside each dst frame."""
    import scipy.fft as sfft
    n, res = len(dst), dst.shape[1]
    c0 = (res - tpl) // 2
    t = src[:, c0:c0 + tpl, c0:c0 + tpl].copy()
    t -= t.mean(axis=(1, 2), keepdims=True)
    tn = np.sqrt((t ** 2).sum(axis=(1, 2), keepdims=True))
    t /= np.where(tn > 1e-9, tn, 1.0)
    offs = np.arange(c0 - max_shift, c0 + max_shift + 1)
    i1 = np.zeros((n, res + 1, res + 1))
    i2 = np.zeros((n, res + 1, res + 1))
    i1[:, 1:, 1:] = dst.cumsum(1).cumsum(2)
    i2[:, 1:, 1:] = (dst ** 2).cumsum(1).cumsum(2)
    oy, ox = np.meshgrid(offs, offs, indexing="ij")

    def box(i):
        return i[:, oy + tpl, ox + tpl] - i[:, oy, ox + tpl] - i[:, oy + tpl, ox] + i[:, oy, ox]

    var = box(i2) - box(i1) ** 2 / (tpl * tpl)
    den = np.sqrt(np.maximum(var, 0.0))
    den = np.where(den > 1e-6, den, np.inf).astype(np.float32)          # a flat window scores 0
    size = 2 * res
    fd = sfft.rfft2(dst.astype(np.float32), s=(size, size), workers=workers)
    ft = sfft.rfft2(t.astype(np.float32), s=(size, size), workers=workers)
    out = np.zeros((len(src), n), dtype=np.float32)
    for i in range(len(src)):
        corr = sfft.irfft2(fd * np.conj(ft[i])[None], s=(size, size), workers=workers)
        out[i] = (corr[:, offs][:, :, offs] / den).reshape(n, -1).max(axis=1)
    return out


def template_scores(a: list[np.ndarray], b: list[np.ndarray] | None, res: int, tpl: int, max_shift: int,
                    blur: float, workers: int = 4) -> np.ndarray:
    """|a| x |b| (b None: a x a) central-template NCC scores: the smaller of the two directions."""
    def prep(imgs):
        x = [_resized(g, res) for g in imgs]
        return np.stack([ndimage.gaussian_filter(v, blur, mode="nearest") for v in x] if blur > 0 else x)

    pa = prep(a)
    if b is None:
        m = _template_in(pa, pa, tpl, max_shift, workers)
        return np.minimum(m, m.T)
    pb = prep(b)
    return np.minimum(_template_in(pa, pb, tpl, max_shift, workers), _template_in(pb, pa, tpl, max_shift, workers).T)


def condition_scores(images: list[np.ndarray], c: dict) -> np.ndarray:
    """All-pairs scores of one condition's score (its min_score is not applied)."""
    if c["mode"] == "frame":
        return frame_scores(images, None, c["res"], c["max_shift"])
    return template_scores(images, None, c["res"], c["tpl"], c["max_shift"], c["blur"])


def xcorr_links(paths: dict[str, Path], tiers, cache: Path) -> list[list]:
    """[[relpath a, relpath b, tier index, [score of each condition of that tier]], ...] (a < b) for every pair that
    meets all conditions of at least one tier (the first such tier is recorded). Cached in `cache` with the image list
    and the tiers."""
    rels = sorted(paths)
    tiers = check_tiers(tiers)
    settings = {"method": "xcorr tiers (all conditions of a tier)", "tiers": tiers}
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("images") == rels and c.get("settings") == settings:
            return c["links"]
    images = [load_grey(paths[r]) for r in rels]
    mats: dict[tuple, np.ndarray] = {}
    for tier in tiers:
        for c in tier:
            if score_key(c) not in mats:
                mats[score_key(c)] = np.round(condition_scores(images, c), 4)
    upper = np.triu(np.ones((len(rels), len(rels)), dtype=bool), 1)
    best = {}
    for k, tier in enumerate(tiers):
        ok = upper.copy()
        for c in tier:
            ok &= mats[score_key(c)] >= c["min_score"]
        for i, j in zip(*np.nonzero(ok)):
            best.setdefault((int(i), int(j)), (k, [float(mats[score_key(c)][i, j]) for c in tier]))
    links = [[rels[i], rels[j], k, [round(v, 4) for v in s]] for (i, j), (k, s) in sorted(best.items())]
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp{cache.suffix}")
    tmp.write_text(json.dumps({"settings": settings, "images": rels, "links": links}, indent=0))
    tmp.replace(cache)
    return links
