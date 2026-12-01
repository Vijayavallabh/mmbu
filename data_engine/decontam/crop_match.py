"""Scale- and crop-tolerant image matching from LOCAL perceptual hashes only (docs/compliance.md sections 1 and 4).

Whole-image hashes (hashing.py) link copies at one framing only: a region cut from a larger image never meets that
image shown whole and downscaled. Local perceptual hashes can. features() reduces an image to keypoints (scale-space
extrema of the difference of Gaussians: the detector of Lowe 2004, without orientation) and, per keypoint, the 63-bit
DCT sign hash of the window of side WIN_SIGMAS x sigma centred on it (the pHash construction of hashing.phash: 8 x 8
low-frequency DCT coefficients of a 32 x 32 sample, DC dropped, median threshold), sampled from the Gaussian level of the
keypoint's scale. The window follows the scale, so the same tissue gives the same hash whatever size the image was
resized to. features() returns only the hashes and the keypoint geometry (x, y, sigma: where and how large each hashed
window is); no pixel leaves it.

match(query, ref) looks for a similarity transform without rotation (ref point = s * query point + t). Every pair of
hashes within HASH_T bits votes for (log2 s, t) in a Hough grid (each vote also in the neighbouring cells, so a vote
near a cell border is not lost); the votes of the best cells are refit (medians) and the pairs consistent with the fit
(scale within SCALE_TOL octaves, position within POS_TOL_SIGMAS x the reference keypoint's sigma) are counted as
distinct keypoints on both sides (one-to-one): the score. Either image may contain the other, at any scale in
[2^LOG2_MIN, 2^LOG2_MAX], and a partial overlap scores the keypoints of its shared part. A score >= MIN_INLIERS is a
match. The constants are calibrated on training images only (data_engine/decontam/lizard_crop_check.py calibrate).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.decontam.hashing import overlay_mask, suppress_overlay

SIGMA0 = 1.6                 # scale of the first Gaussian level (input pixels)
INTERVALS = 3                # DoG levels per octave
ASSUMED_BLUR = 0.5           # blur of the input image
CONTRAST_T = 0.008           # |DoG| at the refined extremum, on the [0, 1] grey image
EDGE_R = 10.0                # Hessian ratio bound (edges are not keypoints)
MIN_OCTAVE_SIDE = 32
WIN_SIGMAS = 12.0            # window side / keypoint sigma
SAMPLE = 32                  # samples per window side
HASH_COEFFS = 8              # low-frequency DCT block (64 coefficients, DC dropped: 63 bits)
MAX_PER_OCTAVE = 600         # strongest keypoints kept per octave (scale-balanced)
MAX_SIDE = 2048              # longer images are downscaled to this side first (harmless: the hashes are scale-free)
UPSAMPLE_BELOW = 1024        # shorter images are doubled first (more fine-scale keypoints in a small image)
OVERLAY_FRAC = 0.0005        # overlay-coloured pixel fraction above which strokes are inpainted first (hashing.variants)
HASH_T = 10                  # bits (of 63) for a candidate pair
LOG2_MIN, LOG2_MAX = -5.0, 3.0
LOG2_BIN = 0.25              # Hough cell: octaves of scale
T_BIN = 12.0                 # Hough cell: reference pixels of translation
SCALE_TOL = 0.2              # octaves
POS_TOL_SIGMAS = 0.8
POS_TOL_MIN = 2.0            # reference pixels
TOP_CELLS = 6
# Match cutoff. Calibration 2026-12-01 on training images only (lizard_crop_check calibrate; 69 Lizard dpath regions,
# 682 synthetic references, /home/prachh/work/mmbu/logs/lizard_crop_calibration.json): 44,712 hard-negative (region,
# reference) pairs of the same tissue, stain and scanner score at most 2; the true copies score >= 6 and are localised
# (scale within 10 %, centre within 5 %) in 69 / 69 at every scale from 1.0 down to 0.1 under Lanczos or bilinear
# resizing, JPEG q 50-85, grey conversion, gamma 0.7 and drawn outlines (nearest-neighbour resizing at 0.1: 65 / 69;
# scale 0.07: 69 / 69, 65 / 69 with an outline; scale 0.05: 65 / 69, 50 / 69 with an outline), and as crops of a region
# at scale 0.5 and 1.0. The cutoff leans to recall: a false match only drops a training region.
MIN_INLIERS = 6
PAIR_CHUNK = 1024


@dataclass
class Features:
    xy: np.ndarray           # float32 [n, 2]: (x, y) in the image's own pixels
    sigma: np.ndarray        # float32 [n]: keypoint scale in the image's own pixels
    hash: np.ndarray         # uint64 [n]: 63-bit window hash
    size: tuple[int, int]    # (width, height) of the image

    def __len__(self) -> int:
        return int(len(self.hash))

    def take(self, idx) -> "Features":
        return Features(self.xy[idx], self.sigma[idx], self.hash[idx], self.size)

    def arrays(self, prefix: str = "") -> dict[str, np.ndarray]:
        return {f"{prefix}xy": self.xy, f"{prefix}sigma": self.sigma, f"{prefix}hash": self.hash,
                f"{prefix}size": np.asarray(self.size, np.int64)}

    @classmethod
    def from_arrays(cls, a, prefix: str = "") -> "Features":
        return cls(np.asarray(a[f"{prefix}xy"], np.float32), np.asarray(a[f"{prefix}sigma"], np.float32),
                   np.asarray(a[f"{prefix}hash"], np.uint64), tuple(int(v) for v in a[f"{prefix}size"]))


def _dct_matrix(n: int = SAMPLE, k: int = HASH_COEFFS) -> np.ndarray:
    j = np.arange(n)
    return np.cos(np.pi * (2 * j[None, :] + 1) * np.arange(k)[:, None] / (2 * n)).astype(np.float32)


_DCT = _dct_matrix()
_OFFS = ((np.arange(SAMPLE, dtype=np.float32) + 0.5) / SAMPLE - 0.5)


def window_hashes(patches: np.ndarray) -> np.ndarray:
    """uint64 [n] 63-bit hashes of float [n, SAMPLE, SAMPLE] windows: signs of the 8 x 8 low-frequency DCT
    coefficients (DC dropped) against their median (hashing.phash's construction)."""
    if len(patches) == 0:
        return np.zeros(0, np.uint64)
    c = np.einsum("kj,njm,lm->nkl", _DCT, patches.astype(np.float32), _DCT, optimize=True).reshape(len(patches), -1)[:, 1:]
    bits = np.zeros((len(c), 64), bool)
    bits[:, 1:] = c > np.median(c, axis=1, keepdims=True)
    return np.packbits(bits, axis=1).view(">u8").ravel().astype(np.uint64)


def grey(img: Image.Image, max_side: int | None = MAX_SIDE, suppress: bool = True) -> tuple[np.ndarray, float]:
    """([0, 1] float32 grey image, factor applied): overlay-coloured strokes inpainted first when present (as the
    reference variants of hashing.variants do), then downscaled so the longer side is at most max_side."""
    img = img.convert("RGB")
    if suppress and overlay_mask(img).mean() > OVERLAY_FRAC:
        img = suppress_overlay(img)
    im = img.convert("L")
    w, h = im.size
    f = 1.0
    if max_side and max(w, h) > max_side:
        f = max_side / max(w, h)
        im = im.resize((max(1, round(w * f)), max(1, round(h * f))), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0, f


def _octaves(g: np.ndarray, assumed_blur: float = ASSUMED_BLUR):
    k = 2.0 ** (1.0 / INTERVALS)
    base = ndimage.gaussian_filter(g, np.sqrt(SIGMA0 ** 2 - assumed_blur ** 2), mode="nearest")
    o = 0
    while min(base.shape) >= MIN_OCTAVE_SIDE:
        levels = [base]
        for i in range(1, INTERVALS + 3):
            prev, cur = SIGMA0 * k ** (i - 1), SIGMA0 * k ** i
            levels.append(ndimage.gaussian_filter(levels[-1], np.sqrt(cur ** 2 - prev ** 2), mode="nearest"))
        lv = np.stack(levels)
        yield o, lv
        base = lv[INTERVALS][::2, ::2]
        o += 1


def _keypoints(d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Refined DoG extrema of one octave d [INTERVALS + 2, h, w]: (scale index, y, x) as floats and |response|; edge-like
    and low-contrast extrema dropped (one Newton step of the quadratic fit, offsets clipped to half a sample)."""
    mx = ndimage.maximum_filter(d, size=3, mode="nearest")
    mn = ndimage.minimum_filter(d, size=3, mode="nearest")
    m = ((d >= mx) & (d > CONTRAST_T * 0.5)) | ((d <= mn) & (d < -CONTRAST_T * 0.5))
    m[0] = m[-1] = False
    m[:, :1] = m[:, -1:] = False
    m[:, :, :1] = m[:, :, -1:] = False
    s, y, x = np.nonzero(m)
    if len(s) == 0:
        z = np.zeros(0, np.float32)
        return z, z, z, z
    c = d[s, y, x]
    dx = (d[s, y, x + 1] - d[s, y, x - 1]) / 2
    dy = (d[s, y + 1, x] - d[s, y - 1, x]) / 2
    ds = (d[s + 1, y, x] - d[s - 1, y, x]) / 2
    dxx = d[s, y, x + 1] + d[s, y, x - 1] - 2 * c
    dyy = d[s, y + 1, x] + d[s, y - 1, x] - 2 * c
    dss = d[s + 1, y, x] + d[s - 1, y, x] - 2 * c
    dxy = (d[s, y + 1, x + 1] - d[s, y + 1, x - 1] - d[s, y - 1, x + 1] + d[s, y - 1, x - 1]) / 4
    dxs = (d[s + 1, y, x + 1] - d[s + 1, y, x - 1] - d[s - 1, y, x + 1] + d[s - 1, y, x - 1]) / 4
    dys = (d[s + 1, y + 1, x] - d[s + 1, y - 1, x] - d[s - 1, y + 1, x] + d[s - 1, y - 1, x]) / 4
    hess = np.stack([np.stack([dxx, dxy, dxs], -1), np.stack([dxy, dyy, dys], -1), np.stack([dxs, dys, dss], -1)], -2)
    grad = np.stack([dx, dy, ds], -1)
    ok = np.abs(np.linalg.det(hess)) > 1e-12
    off = np.zeros_like(grad)
    off[ok] = -np.linalg.solve(hess[ok], grad[ok][..., None])[..., 0]
    keep = ok & (np.abs(off) <= 1.0).all(-1)
    off = np.clip(off, -0.5, 0.5)
    resp = c + 0.5 * (grad * off).sum(-1)
    tr, det2 = dxx + dyy, dxx * dyy - dxy ** 2
    keep &= (det2 > 0) & (tr ** 2 * EDGE_R < (EDGE_R + 1) ** 2 * det2) & (np.abs(resp) > CONTRAST_T)
    return ((s + off[:, 2])[keep].astype(np.float32), (y + off[:, 1])[keep].astype(np.float32),
            (x + off[:, 0])[keep].astype(np.float32), np.abs(resp[keep]).astype(np.float32))


def features_grey(g: np.ndarray, max_per_octave: int = MAX_PER_OCTAVE, assumed_blur: float = ASSUMED_BLUR
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(xy [n, 2], sigma [n], hash [n]) of a [0, 1] grey image, in its own pixels. Windows that leave the image are
    dropped, so every hash describes pixels of this image only (none padded or replicated)."""
    k = 2.0 ** (1.0 / INTERVALS)
    xs, sig, hs = [], [], []
    for o, lv in _octaves(g, assumed_blur):
        d = lv[1:] - lv[:-1]
        s, y, x, r = _keypoints(d)
        side = WIN_SIGMAS * SIGMA0 * k ** s                    # window side, octave pixels
        h, w = lv.shape[1:]
        inside = (x - side / 2 >= 0) & (x + side / 2 <= w - 1) & (y - side / 2 >= 0) & (y + side / 2 <= h - 1)
        s, y, x, r, side = s[inside], y[inside], x[inside], r[inside], side[inside]
        if len(s) > max_per_octave:
            top = np.argsort(-r, kind="stable")[:max_per_octave]
            s, y, x, side = s[top], y[top], x[top], side[top]
        if len(s) == 0:
            continue
        level = np.clip(np.rint(s), 0, INTERVALS + 2).astype(int)
        patches = np.empty((len(s), SAMPLE, SAMPLE), np.float32)
        for li in np.unique(level):
            idx = np.nonzero(level == li)[0]
            yy = y[idx, None, None] + _OFFS[None, :, None] * side[idx, None, None]
            xx = x[idx, None, None] + _OFFS[None, None, :] * side[idx, None, None]
            yy, xx = np.broadcast_arrays(yy, xx)
            patches[idx] = ndimage.map_coordinates(lv[li], [yy.ravel(), xx.ravel()], order=1,
                                                   mode="nearest").reshape(len(idx), SAMPLE, SAMPLE)
        xs.append(np.stack([x, y], -1) * (2 ** o))
        sig.append(SIGMA0 * k ** s * (2 ** o))
        hs.append(window_hashes(patches))
    if not xs:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros(0, np.uint64)
    return (np.concatenate(xs).astype(np.float32), np.concatenate(sig).astype(np.float32),
            np.concatenate(hs).astype(np.uint64))


def features(img: Image.Image, max_side: int | None = MAX_SIDE, suppress: bool = True,
             max_per_octave: int = MAX_PER_OCTAVE, upsample_below: int | None = UPSAMPLE_BELOW) -> Features:
    """Local perceptual hashes of an image (module docstring); coordinates and sigmas in the image's own pixels. An
    image whose longer side is below upsample_below is doubled first (bilinear; Lowe 2004's doubled base image), so a
    small image still yields keypoints at the fine scales a larger copy of it shows."""
    w, h = img.size
    g, f = grey(img, max_side, suppress)
    blur = ASSUMED_BLUR
    if upsample_below and max(g.shape) < upsample_below:
        g = ndimage.zoom(g, 2.0, order=1, mode="nearest", grid_mode=True)
        f, blur = f * 2.0, 2.0 * ASSUMED_BLUR
    xy, sigma, hsh = features_grey(g, max_per_octave, blur)
    return Features(xy / f, sigma / f, hsh, (int(w), int(h)))


def candidate_pairs(q_hash: np.ndarray, r_hash: np.ndarray, hash_t: int = HASH_T) -> tuple[np.ndarray, np.ndarray]:
    """(query index, reference index) of every hash pair within hash_t bits."""
    ii, jj = [], []
    r = np.asarray(r_hash, np.uint64)[None, :]
    for a in range(0, len(q_hash), PAIR_CHUNK):
        dist = np.bitwise_count(np.asarray(q_hash[a:a + PAIR_CHUNK], np.uint64)[:, None] ^ r)
        i, j = np.nonzero(dist <= hash_t)
        ii.append(i + a)
        jj.append(j)
    if not ii:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(ii).astype(np.int64), np.concatenate(jj).astype(np.int64)


def _cells(u: np.ndarray, tx: np.ndarray, ty: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every vote in its 2 x 2 x 2 nearest Hough cells: (cell key, vote index)."""
    keys, votes = [], []
    n = np.arange(len(u))
    lo = [np.floor(v - 0.5).astype(np.int64) for v in (u / LOG2_BIN, tx / T_BIN, ty / T_BIN)]
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                keys.append(((lo[0] + a + 512) << 42) + ((lo[1] + b + (1 << 20)) << 21) + (lo[2] + c + (1 << 20)))
                votes.append(n)
    return np.concatenate(keys), np.concatenate(votes)


@dataclass
class Fit:
    score: int               # distinct one-to-one inlier keypoints
    scale: float             # ref = scale * query + shift
    shift: tuple[float, float]
    pairs: int               # candidate pairs considered


def match(q: Features, r: Features, pairs: tuple[np.ndarray, np.ndarray] | None = None) -> Fit:
    """Best similarity transform (no rotation) of query keypoints onto reference keypoints and its score."""
    i, j = candidate_pairs(q.hash, r.hash) if pairs is None else pairs
    none = Fit(0, 0.0, (0.0, 0.0), int(len(i)))
    if len(i) < 3:
        return none
    s = r.sigma[j] / q.sigma[i]
    u = np.log2(s)
    ok = (u >= LOG2_MIN) & (u <= LOG2_MAX)
    i, j, s, u = i[ok], j[ok], s[ok], u[ok]
    if len(i) < 3:
        return none
    tx = r.xy[j, 0] - s * q.xy[i, 0]
    ty = r.xy[j, 1] - s * q.xy[i, 1]
    keys, votes = _cells(u, tx, ty)
    uk, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    best = none
    for cell in np.argsort(-cnt, kind="stable")[:TOP_CELLS]:
        if cnt[cell] < 3:
            break
        m = votes[inv == cell]
        sc, sx, sy = 2.0 ** float(np.median(u[m])), float(np.median(tx[m])), float(np.median(ty[m]))
        for _ in range(2):                                       # refit once on the inliers
            px, py = sc * q.xy[i, 0] + sx, sc * q.xy[i, 1] + sy
            tol = np.maximum(POS_TOL_MIN, POS_TOL_SIGMAS * r.sigma[j])
            inl = (np.abs(u - np.log2(sc)) <= SCALE_TOL) & (np.hypot(r.xy[j, 0] - px, r.xy[j, 1] - py) <= tol)
            if inl.sum() < 3:
                break
            sc = 2.0 ** float(np.median(u[inl]))
            sx = float(np.median(r.xy[j[inl], 0] - sc * q.xy[i[inl], 0]))
            sy = float(np.median(r.xy[j[inl], 1] - sc * q.xy[i[inl], 1]))
        score = min(len(np.unique(i[inl])), len(np.unique(j[inl]))) if inl.any() else 0
        if score > best.score:
            best = Fit(int(score), sc, (sx, sy), int(len(i)))
    return best
