"""LC25000 adapter (registry lc25000_lung, lc25000_colon; download_group lc25000): class folders, byte-duplicate drop and
one group per original photograph (the cluster of its augmented copies), joined with the groups of other originals that
show the same stretch of tissue (shifted fields).

Layout (verified 2026-11-29 on LC25000.zip, sha256 42affdb2..., byte-identical to the official Academic Torrents release:
all 29 SHA-1 pieces of torrent 7a638ed1... match; member review in fetch_config lc25000.extract), below
<raw>/lung_colon_image_set/ (adapter_args.release_root):
  colon_image_sets/colon_aca/colonca<n>.jpeg   colon_image_sets/colon_n/colonn<n>.jpeg
  lung_image_sets/lung_aca/lungaca<n>.jpeg     lung_image_sets/lung_n/lungn<n>.jpeg     lung_image_sets/lung_scc/lungscc<n>.jpeg
  n = 1..5000 without gaps in every folder (adapter_args.release_folders, release_count); 25,000 RGB JPEGs, all 768 x 768,
  quality 75, 4:2:0, no EXIF (PIL's defaults, as Augmentor saves). No other file. No official split: every image is
  official 'train', decided before any file is opened. Any other folder, file or numbering raises (names only).
Labels: the class folder (adapter_args.label_values) below the entry's organ folder (adapter_args.root).

How the release was made (arXiv 1912.12142 Sec. 2.1-2.2, and the data agree): 250 original photographs per class (750 lung,
500 colon), cropped from 1024 x 768 to 768 x 768, then expanded to 5,000 per class with the Augmentor package (Bloice et
al. 2019): 'left and right rotations (up to 25 degrees, 1.0 probability)' and horizontal and vertical flips (0.5 each).
Augmentor's RotateRange draws an integer angle (random.randint, -25..25, 0 twice as likely), rotates with PIL
(expand=True, BICUBIC), crops a box and resizes it back to 768 x 768 (BICUBIC); Pipeline.sample draws the source image
with replacement. Its crop formula has an operator-precedence slip (`E = E / 1 - ...` for `E / (1 - ...)`), so the box
is not square: its aspect is 1.003-1.016 at 4-10 degrees, 1.067 at 15, 1.221 at 20 and 1.68 at 25 (514 x 306 px, i.e.
the copy is stretched 1.49 x horizontally and 2.51 x vertically); exactly square only at 0, 1, 2, 3 and 5 degrees.
Copies drawn with the same angle and flips are byte-identical.

Matcher (augment_clusters; settings adapter_args.augment_match). Every copy is a known affine map of its original about
the image centre, so each image is sampled back into the original's frame under every angle hypothesis: a grid x grid
canonical grid (supersample x supersample bilinear samples per cell, PIL AFFINE on the luma) over the central disk of
radius disk * side / 2 of the original, cells kept only where every sample lies inside the copy for all 51 angles (the
binding case is the 306 px crop height at 25 degrees). Under the right angle all copies of one original give the same
canonical disk up to a flip (H, V or both; a flip after the rotation equals the opposite rotation of the flipped
original, so no flip hypotheses are needed on the sampling side). Pairs:
  1. candidates: sign random projections (lsh_tables x lsh_bits, numpy default_rng(seed)) of every image's 51 angle x 4
     flip zero-mean unit-norm canonical vectors; images sharing a key in any table are candidate pairs;
  2. verification: score = max NCC over (angle a, angle b, flip) of the two canonical stacks; linked at >= min_ncc;
  3. union-find over the links;
  4. reference check (the safety net against missed candidates): every image's 204 versions against one reference per
     cluster (smallest relpath, at the angle that best fits its cluster mates; a singleton contributes all 51 angles);
     an image reaching min_ncc against another cluster's reference merges the two clusters.
Calibration and result (2026-11-29, all 25,000 images; adapter run 2026-11-30): 509,415 candidate pairs; scores split
into 249,808 pairs >= 0.99785 (all inside one final cluster; the lowest are colonca2154 with its copies, a finely
textured field) and pairs <= 0.92701 (in the prototype's 514,091 candidates the highest were 0.9234, fields whose
central disk is almost all empty lumen with a sliver of tissue at the rim, e.g. lungn2658 / lungn4797, or lungaca4143 /
lungn2280: different tissue, stain and background on viewing), nothing in 0.927-0.9978; min_ncc 0.98 sits in the gap.
Pairs on both sides were viewed in the original frame (copies at +17 / -22 degrees align with mean absolute RGB
difference 1.8 grey levels). Reference check: every image reaches its own cluster's reference at >= 0.99792 and no
other reference above 0.84431 (no merge). Exactly 250 clusters per class
(adapter_args.originals_per_folder, checked on every run), no cluster across classes or organs, sizes 7-34 (mean 20.00,
sd 4.44; Binomial(5000, 1/250) predicts sd 4.46, chi-square 2.5 on 8 df), estimated angles uniform on -25..25 with 0 doubled
(chi-square 48.6 on 50 df). Checked and absent: crops other than the rotation's crop and colour shifts (3,000 aligned pairs
with different angles: per-channel mean offsets <= 1.1 grey levels, gains about 1). 1,243 sets of byte-identical files
(1,280 redundant files), all inside one cluster: the lowest number of each set is kept (skip:duplicate_image).

Shifted fields (stage 2, field_overlaps; settings adapter_args.field_match; found 2026-11-29/30). Different originals
can show one stretch of tissue: the stage moved a little between two captures, so the two originals share a shifted
region (the paper does not say so; the data do). Per cluster the copy with the smallest |angle| is band-passed in its own
frame (difference of Gaussians, band; it removes illumination and blank-area gradients, which otherwise align by chance)
and sampled back into the original frame (n x n cells of `cell` px, supersample x supersample bilinear samples each),
inside the largest centred square that copy shows whole (half side 95 of 96 cells at 0 degrees, 72 at 8). Every pair of
clusters within an organ (all its classes, so shifted fields filed under two classes are seen) is scored by overlap-
normalised NCC under the 4 relative flips and every shift (cross term by FFT, box sums from integral images). A pair
links when a tier [min_overlap, min_ncc] holds: its best NCC over the shifts whose overlap covers >= min_overlap of the
frame reaches min_ncc. Union-find over the clusters; a group whose clusters sit in two class folders is dropped whole
(skip:label_conflict).
Calibration (2026-11-30, all 405,625 within-organ pairs, pairs on both sides of each cut viewed aligned in RGB):
  overlap >= 20 %: 45 pairs score >= 0.888 (the same tissue on viewing, focus and exposure a little different), every
    other pair <= 0.55 (cross-class <= 0.45): tier [0.2, 0.7];
  overlap >= 10 %: tier [0.1, 0.9] adds 25 pairs (10-19 % overlap, 0.909-0.992; the 13 viewed are all the same tissue).
    Below 0.9 true thin strips (0.883 and 0.825 viewed) and blank-lumen alignments (the highest a cross-class pair at
    0.854, different slides on viewing) interleave, so an overlap of 10-20 % scoring < 0.9 stays unlinked; overlaps
    under 10 % are not searched.
  Without the band, plain luma gives the same 45 pairs at >= 20 % with a narrower gap (0.78-0.90) and no usable cut at
    10 % (blank-area alignments up to 0.93).
Result: 70 links, the 1,250 clusters in 1,181 groups (55 of two clusters, 7 of three), no group across classes.

Copies per cluster (decision 2026-11-29): every distinct copy is kept. The shard build's reference dedup hashes only the
records it receives and drops a whole group on any hit; LC25000 is a likely benchmark source, so a benchmark image that
is one LC25000 file is found through its identical file here, and the group carries the drop to all its copies. Copies
thinned away in the adapter would be invisible to that dedup, and the remaining copies of the same original (rotated by
a non-right angle and stretched, which no whole-image or dihedral hash matches) would train. The planner's per-class
quota caps the dataset's samples whatever the copy count. Each record carries augment_angle (degrees in the canonical
convention: |value| is Augmentor's rotation, the sign absorbs the flips; the stretch is below 2 % for |value| <= 10) and
augment_cluster (its original's cluster), so a later mixture can prefer undistorted copies or cap copies per original
after the dedup.

Groups (split.group_key case_id): the smallest relpath of the group's clusters (a cluster's own smallest relpath when no
shifted field joins it). core's group hash (holdout_frac, keyed by the download group) holds out whole groups. Clusters
and groups are computed once over the whole release (both organs: label conflicts across organs are seen too) and
cached in <raw>/_derived/augment_clusters.json, keyed by the image list (relpath, bytes), the folder layout and the
settings; both entries read the same cache. A group whose members sit in two class folders is dropped whole (none). The
250 originals of a class come from about 50 cases per malignant class (Fed Pract 2019); case membership is not
released, so the holdout cannot exclude fields of one patient that do not overlap.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import multiprocessing
import os
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
import scipy.fft as sfft
from PIL import Image
from scipy.ndimage import gaussian_filter

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

MATCH_KEYS = {"max_angle", "grid", "supersample", "disk", "min_ncc", "lsh_tables", "lsh_bits", "seed"}
FIELD_KEYS = {"cell", "supersample", "band", "tiers"}
FLIPS = ("I", "H", "V", "HV")
CACHE_NAME = "augment_clusters.json"
CACHE_VERSION = 2
MAX_RUN = 400                      # an LSH key shared by more images is skipped (counted; the reference check still runs)
FIELD_CHUNK = 16                   # fields scored per batched inverse FFT
FIELD_NEAR = 20                    # unlinked field pairs kept in the cache for audit (highest scores)
FIELD_WORKERS = min(32, os.cpu_count() or 1)   # stage 2 worker processes (shared node; ~15 min for the real release)
_FIELD_JOB: dict = {}              # the running field_overlaps job, read by its fork workers


# ---- Augmentor geometry (PIL 12 Image.rotate, Augmentor 0.2.x RotateRange) -------------------------------------------
def pil_rotate_expand(size: int, angle: float) -> tuple[list[float], int, int]:
    """PIL Image.rotate(angle, expand=True) on a size x size image: the affine data mapping the expanded canvas to the
    input (continuous coordinates, pixel centres at +0.5) and the canvas width and height."""
    t = -math.radians(angle % 360.0)
    m = [round(math.cos(t), 15), round(math.sin(t), 15), 0.0, round(-math.sin(t), 15), round(math.cos(t), 15), 0.0]

    def tr(x, y):
        return m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]
    c = size / 2
    m[2], m[5] = tr(-c, -c)
    m[2] += c
    m[5] += c
    xs, ys = zip(*(tr(x, y) for x, y in ((0, 0), (size, 0), (size, size), (0, size))))
    nw = math.ceil(max(xs)) - math.floor(min(xs))
    nh = math.ceil(max(ys)) - math.floor(min(ys))
    m[2], m[5] = tr(-(nw - size) / 2.0, -(nh - size) / 2.0)
    return m, nw, nh


def augmentor_crop_box(rotation: int, X: int, Y: int) -> tuple[int, int, int, int]:
    """RotateRange's crop box on the expanded X x Y canvas, as written (including `E = E / 1 - ...`)."""
    a = math.radians(abs(rotation))
    b = math.radians(90 - abs(rotation))
    E = math.sin(a) / math.sin(b) * (Y - X * (math.sin(a) / math.sin(b)))
    E = E / 1 - (math.sin(a) ** 2 / math.sin(b) ** 2)
    B = X - E
    A = (math.sin(a) / math.sin(b)) * B
    return int(round(E)), int(round(A)), int(round(X - E)), int(round(Y - A))


def augmentor_rotate(img: Image.Image, rotation: int) -> Image.Image:
    """RotateRange.perform_operation with a fixed angle: rotate (expand, BICUBIC), crop, resize back (BICUBIC)."""
    x, y = img.size
    r = img.rotate(rotation, expand=True, resample=Image.BICUBIC)
    return r.crop(augmentor_crop_box(rotation, *r.size)).resize((x, y), resample=Image.BICUBIC)


def original_to_copy(rotation: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """(K, k): continuous copy coordinates = K @ original coordinates + k, for a copy rotated by `rotation`."""
    if rotation == 0:                       # PIL returns a copy; the box is the whole canvas, the resize a no-op
        return np.eye(2), np.zeros(2)
    m, nw, nh = pil_rotate_expand(size, rotation)
    x0, y0, x1, y1 = augmentor_crop_box(rotation, nw, nh)
    minv = np.linalg.inv(np.array([[m[0], m[1]], [m[3], m[4]]]))
    d = np.diag([size / (x1 - x0), size / (y1 - y0)])
    return d @ minv, -d @ minv @ np.array([m[2], m[5]]) - d @ np.array([x0, y0])


# ---- canonical frames ----------------------------------------------------------------------------------------------
def check_match(cfg) -> dict:
    """adapter_args.augment_match with exactly MATCH_KEYS, in range; raises otherwise."""
    if not isinstance(cfg, dict) or set(cfg) != MATCH_KEYS:
        raise AdapterError(f"adapter_args.augment_match needs exactly {sorted(MATCH_KEYS)}; got {cfg!r}")
    ok = (isinstance(cfg["max_angle"], int) and 0 <= cfg["max_angle"] <= 45 and isinstance(cfg["grid"], int)
          and 4 <= cfg["grid"] <= 64 and isinstance(cfg["supersample"], int) and 1 <= cfg["supersample"] <= 8
          and 0 < float(cfg["disk"]) <= 0.5 and 0 < float(cfg["min_ncc"]) < 1 and isinstance(cfg["lsh_tables"], int)
          and 1 <= cfg["lsh_tables"] <= 64 and isinstance(cfg["lsh_bits"], int) and 8 <= cfg["lsh_bits"] <= 64
          and isinstance(cfg["seed"], int))
    if not ok:
        raise AdapterError(f"adapter_args.augment_match out of range: {cfg!r}")
    return dict(cfg)


class Canon:
    """Canonical stacks of copies of size x size images: (angles, grid, grid) float32, and their disk-cell vectors."""

    def __init__(self, size: int, cfg: dict):
        self.size, self.n, self.ss = size, cfg["grid"], cfg["supersample"]
        self.angles = tuple(range(-cfg["max_angle"], cfg["max_angle"] + 1))
        g = self.n * self.ss
        r = float(cfg["disk"]) * size / 2
        s, s0 = np.eye(2) * (2 * r / g), np.full(2, size / 2 - r)
        sub = np.arange(g) + 0.5                                       # output continuous coordinates of the samples
        gx, gy = np.meshgrid(sub, sub)
        pts = np.stack([gx.ravel(), gy.ravel()])
        inside = np.ones((g, g), bool)
        self.affine = []
        for a in self.angles:
            k, off = original_to_copy(a, size)
            ks, o = k @ s, k @ s0 + off
            self.affine.append((ks[0, 0], ks[0, 1], o[0], ks[1, 0], ks[1, 1], o[1]))
            c = ks @ pts + o[:, None]
            inside &= ((c >= 0.5) & (c <= size - 0.5)).all(axis=0).reshape(g, g)
        cell_inside = inside.reshape(self.n, self.ss, self.n, self.ss).all(axis=(1, 3))
        kc = (np.arange(self.n) + 0.5) / self.n * 2 - 1
        cx, cy = np.meshgrid(kc, kc)
        mask = cell_inside & (cx ** 2 + cy ** 2 <= 1.0)
        self.mask = mask & mask[:, ::-1] & mask[::-1, :] & mask[::-1, ::-1]     # flip-symmetric by construction
        idx = np.full(self.mask.shape, -1)
        idx[self.mask] = np.arange(int(self.mask.sum()))
        self.perms = [idx[self.mask], idx[:, ::-1][self.mask], idx[::-1, :][self.mask], idx[::-1, ::-1][self.mask]]

    @property
    def dim(self) -> int:
        return int(self.mask.sum())

    def stack(self, img: Image.Image) -> np.ndarray:
        g = self.n * self.ss
        f = img.convert("F")
        return np.stack([np.asarray(f.transform((g, g), Image.AFFINE, d, resample=Image.BILINEAR).reduce(self.ss),
                                    dtype=np.float32) for d in self.affine])

    def vectors(self, stack: np.ndarray) -> np.ndarray:
        x = stack[:, self.mask].astype(np.float64)
        x -= x.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        return (x / np.where(norm > 1e-6, norm, np.inf)).astype(np.float32)        # a flat disk gives zeros


def _features(path: Path, canon: Canon) -> tuple[str, np.ndarray]:
    """(md5 of the file, canonical vectors): luma-only JPEG decode; a non-JPEG or an image of another size raises."""
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        if im.format != "JPEG" or im.size != (canon.size, canon.size):
            raise AdapterError(f"lc25000: {path} is {im.format} {im.size}, not a {canon.size} x {canon.size} JPEG")
        im.draft("L", im.size)                                          # decode the luma only
        grey = im.convert("L")
    return hashlib.md5(data).hexdigest(), canon.vectors(canon.stack(grey))


# ---- matching ------------------------------------------------------------------------------------------------------
def lsh_candidates(V: np.ndarray, perms, tables: int, bits: int, seed: int) -> tuple[set, int]:
    """{(i, j)} with i < j: images whose versions (angles x flips) share a sign-projection key in any table; and the
    number of keys skipped because more than MAX_RUN images share them."""
    n, a, d = V.shape
    proj = np.random.default_rng(seed).standard_normal((d, tables * bits)).astype(np.float32)
    w = np.uint64(1) << np.arange(bits, dtype=np.uint64)
    keys = np.empty((len(perms), n, a, tables), np.uint64)
    for fi, p in enumerate(perms):
        for s in range(0, n, 1024):
            y = V[s:s + 1024][:, :, p] @ proj
            keys[fi, s:s + 1024] = ((y > 0).reshape(-1, a, tables, bits).astype(np.uint64) * w).sum(axis=-1)
    img = np.broadcast_to(np.arange(n)[None, :, None], (len(perms), n, a)).ravel()
    pairs, skipped = set(), 0
    for t in range(tables):
        k = keys[..., t].ravel()
        o = np.lexsort((img, k))
        ks, ims = k[o], img[o]
        keep = np.r_[True, (ks[1:] != ks[:-1]) | (ims[1:] != ims[:-1])]       # one entry per (key, image)
        ks, ims = ks[keep], ims[keep]
        starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        ends = np.r_[starts[1:], len(ks)]
        two = starts[ends - starts == 2]
        pairs.update(zip(ims[two].tolist(), ims[two + 1].tolist()))
        for s, e in zip(starts[ends - starts > 2], ends[ends - starts > 2]):
            if e - s > MAX_RUN:
                skipped += 1
                continue
            u = ims[s:e].tolist()
            pairs.update((u[x], u[y]) for x in range(len(u)) for y in range(x + 1, len(u)))
    return pairs, skipped


def _versions(V: np.ndarray, perms, rows) -> np.ndarray:
    """(len(rows), 4 * angles, D): every image's canonical vectors under the four flips (flip-major)."""
    return np.concatenate([V[rows][:, :, p] for p in perms], axis=1)


def verify_pairs(V: np.ndarray, perms, pairs) -> list[tuple[int, int, float, int, int, int]]:
    """[(i, j, score, angle index of i, angle index of j, flip index applied to i)] for each candidate pair: the max NCC
    over both images' angle hypotheses and the four flips."""
    a = V.shape[1]
    by_i = defaultdict(list)
    for i, j in pairs:
        by_i[i].append(j)
    out = []
    for i in sorted(by_i):
        js = sorted(by_i[i])
        xi = _versions(V, perms, [i])[0]                                    # (4a, D)
        s = (xi @ V[js].reshape(-1, V.shape[2]).T).reshape(len(perms) * a, len(js), a).transpose(1, 0, 2)
        flat = s.reshape(len(js), -1)
        q = flat.argmax(axis=1)
        for j, qq, sc in zip(js, q.tolist(), flat[np.arange(len(js)), q].tolist()):
            fa, b = divmod(qq, a)
            f, ai = divmod(fa, a)
            out.append((i, j, float(sc), ai, b, f))
    return out


def union_find(n: int, links) -> list[int]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in links:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    return [find(i) for i in range(n)]


def reference_angle(V: np.ndarray, perms, ref: int, mates: list[int]) -> int | None:
    """The angle index of `ref` that best fits its cluster mates (sum over mates of the best NCC over their angles and the
    flips); None for a singleton. Exact-flip siblings fit every angle equally and do not move the argmax."""
    if not mates:
        return None
    xr = _versions(V, perms, [ref])[0].reshape(len(perms), V.shape[1], -1)        # (4, a, D)
    y = V[mates].reshape(-1, V.shape[2])                                           # (m * a, D)
    s = np.einsum("fad,kd->fak", xr, y).reshape(len(perms), V.shape[1], len(mates), V.shape[1])
    return int(s.max(axis=(0, 3)).sum(axis=1).argmax())


def reference_check(V: np.ndarray, perms, members: list[list[int]], refs: list[int], ref_angles: list[int | None],
                    tau: float, block: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Every image against one reference per cluster: (own score, best other score, own angle index of the image, every
    (image, other cluster) pair scoring >= tau), where a score is the max NCC over the image's angles and flips against
    the reference at its angle (all angles for a singleton reference)."""
    n, a, d = V.shape
    own = np.empty(n, np.int64)
    for c, mem in enumerate(members):
        own[mem] = c
    rows, owner = [], []
    for c, (r, ang) in enumerate(zip(refs, ref_angles)):
        sel = range(a) if ang is None else [ang]
        rows += [V[r][k] for k in sel]
        owner += [c] * len(sel)
    R = np.stack(rows)
    owner = np.array(owner)
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    best_own, best_other = np.empty(n, np.float32), np.empty(n, np.float32)
    own_angle, hits = np.empty(n, np.int64), []
    for s in range(0, n, block):
        x = _versions(V, perms, list(range(s, min(n, s + block))))             # (b, 4a, D)
        sc = (x.reshape(-1, d) @ R.T).reshape(x.shape[0], x.shape[1], -1)    # (b, 4a, rows)
        per = np.maximum.reduceat(sc.max(axis=1), starts, axis=1)            # (b, clusters)
        o = own[s:s + x.shape[0]]
        ix = np.arange(len(o))
        best_own[s:s + len(o)] = per[ix, o]
        own_rows = np.maximum.reduceat(sc, starts, axis=2)[ix, :, o]          # (b, 4a): versions vs own reference
        own_angle[s:s + len(o)] = own_rows.argmax(axis=1) % a
        per[ix, o] = -2.0
        best_other[s:s + len(o)] = per.max(axis=1)
        hits += [(s + int(i), int(c)) for i, c in zip(*np.nonzero(per >= tau))]
    return best_own, best_other, own_angle, hits


# ---- shifted fields: different originals that show one stretch of tissue -----------------------------------------
def check_field(cfg) -> dict:
    """adapter_args.field_match with exactly FIELD_KEYS, in range; raises otherwise. band: null or [sigma1, sigma2]
    (difference of Gaussians, copy px); tiers: [[min_overlap, min_ncc], ...] (a pair links when any tier holds)."""
    if not isinstance(cfg, dict) or set(cfg) != FIELD_KEYS:
        raise AdapterError(f"adapter_args.field_match needs exactly {sorted(FIELD_KEYS)}; got {cfg!r}")
    band, tiers = cfg["band"], cfg["tiers"]
    ok = (isinstance(cfg["cell"], int) and 1 <= cfg["cell"] <= 64 and isinstance(cfg["supersample"], int)
          and 1 <= cfg["supersample"] <= 8
          and (band is None or (isinstance(band, list) and len(band) == 2 and 0 <= float(band[0]) < float(band[1])))
          and isinstance(tiers, list) and len(tiers) >= 1
          and all(isinstance(t, list) and len(t) == 2 and 0 < float(t[0]) < 1 and 0 < float(t[1]) < 1 for t in tiers))
    if not ok:
        raise AdapterError(f"adapter_args.field_match out of range: {cfg!r}")
    return dict(cfg)


def half_window(angle: int, size: int, cell: int) -> int:
    """Half side, in cells, of the largest centred square of the original frame that a copy rotated by `angle` shows
    whole: its four corners map inside the copy's sample range (the copy region is convex)."""
    k, off = original_to_copy(angle, size)
    c = size / 2
    for h in range(size // cell // 2, 0, -1):
        r = h * cell
        q = k @ np.array([[c - r, c + r, c + r, c - r], [c - r, c - r, c + r, c + r]]) + off[:, None]
        if (q >= 0.5).all() and (q <= size - 0.5).all():
            return h
    return 0


def _integral(x: np.ndarray) -> np.ndarray:
    return np.pad(x, ((1, 0), (1, 0))).cumsum(0).cumsum(1)


class Field:
    """One original as its least-rotated copy shows it: the copy's luma (band-passed by a difference of Gaussians when
    band is set, in the copy's own frame) sampled back into the original frame (n x n cells of `cell` px, supersample x
    supersample bilinear samples per cell), z-scored inside the largest centred square that copy shows whole (half side
    h cells) and zero outside; per flip (FLIPS order) the spectrum zero-padded to 2n x 2n and the integral images of
    the values and of their squares. A flat square scores 0 against anything."""

    def __init__(self, img: Image.Image, angle: int, cfg: dict):
        size, cell, ss = img.size[0], cfg["cell"], cfg["supersample"]
        if img.size[1] != size or size % cell:
            raise AdapterError(f"lc25000: field_match cell {cell} does not tile a {img.size} image")
        self.n = n = size // cell
        k, off = original_to_copy(angle, size)
        ks = k @ (np.eye(2) * (cell / ss))
        lum = np.asarray(img.convert("F"), np.float32)
        if cfg["band"]:
            lum = gaussian_filter(lum, float(cfg["band"][0])) - gaussian_filter(lum, float(cfg["band"][1]))
        f = Image.fromarray(np.ascontiguousarray(lum, np.float32)).transform(
            (n * ss, n * ss), Image.AFFINE, (ks[0, 0], ks[0, 1], off[0], ks[1, 0], ks[1, 1], off[1]),
            resample=Image.BILINEAR)
        x = np.asarray(f.reduce(ss), np.float64)
        self.h = h = half_window(angle, size, cell)
        m = np.zeros((n, n), bool)
        m[n // 2 - h:n // 2 + h, n // 2 - h:n // 2 + h] = True
        sd = float(x[m].std()) if h else 0.0
        x = (x - x[m].mean()) / sd if sd > 1e-6 else np.zeros_like(x)
        x[~m] = 0.0
        fl = [x, x[:, ::-1], x[::-1, :], x[::-1, ::-1]]
        self.spec = np.stack([sfft.rfft2(v, s=(2 * n, 2 * n)) for v in fl]).astype(np.complex64)
        self.ii = np.stack([_integral(v) for v in fl])
        self.ii2 = np.stack([_integral(v * v) for v in fl])


def _box(ii: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sums over the squares [a_i, b_i) x [a_j, b_j) of integral image(s) ii (..., n+1, n+1): (..., K, K)."""
    rb, ra = ii[..., b, :], ii[..., a, :]
    return rb[..., b] - ra[..., b] - rb[..., a] + ra[..., a]


def field_scores(fa: Field, fbs: list[Field], min_cells: list[int], shifts: np.ndarray) -> list[list[tuple]]:
    """For each field of fbs, per entry of min_cells: (score, dy, dx, flip, cells), the best overlap-normalised NCC of
    fa against the flipped fb (FLIPS index) shifted by (dy, dx) cells (fa[y, x] meets fb[y - dy, x - dx]) over every
    shift whose overlap holds >= that many cells; score -2.0 when no shift does."""
    n = fa.n
    p = 2 * n
    c = n // 2
    idx = shifts % p
    spec = np.stack([fb.spec for fb in fbs])                                        # (b, 4, p, p // 2 + 1)
    corr = sfft.irfft2(fa.spec[0] * np.conj(spec), s=(p, p))[..., idx, :][..., idx]   # (b, 4, K, K)
    out, cache_a = [], {}
    for bi, fb in enumerate(fbs):
        ya = np.clip(np.maximum(c - fa.h, c - fb.h + shifts), c - fa.h, c + fa.h)   # overlap rows/cols in fa's frame
        yb = np.clip(np.minimum(c + fa.h, c + fb.h + shifts), ya, c + fa.h)
        if fb.h not in cache_a:
            cache_a[fb.h] = (_box(fa.ii[0], ya, yb), _box(fa.ii2[0], ya, yb))
        sa1, sa2 = cache_a[fb.h]
        ba = np.clip(ya - shifts, 0, n)                                             # the same overlap in fb's frame
        bb = np.clip(yb - shifts, ba, n)
        sb1, sb2 = _box(fb.ii, ba, bb), _box(fb.ii2, ba, bb)                        # (4, K, K)
        cnt = np.outer(yb - ya, yb - ya).astype(np.float64)
        nn = np.maximum(cnt, 1.0)
        va = np.maximum(sa2 - sa1 ** 2 / nn, 1e-9)
        vb = np.maximum(sb2 - sb1 ** 2 / nn, 1e-9)
        ncc = (corr[bi] - sa1 * sb1 / nn) / np.sqrt(va * vb)
        res = []
        for mc in min_cells:
            v = np.where(cnt >= mc, ncc, -2.0)
            k = int(np.argmax(v))
            f, dy, dx = np.unravel_index(k, v.shape)
            res.append((float(v.flat[k]), int(shifts[dy]), int(shifts[dx]), int(f), int(cnt[dy, dx])))
        out.append(res)
    return out


def _field_row(t: int) -> list[tuple]:
    """Every pair (keys[t], later key of the same scope), from the job in _FIELD_JOB (fork workers inherit it)."""
    j = _FIELD_JOB
    keys, fields, scope = j["keys"], j["fields"], j["scope"]
    ci = keys[t]
    js = [cj for cj in keys[t + 1:] if scope[cj] == scope[ci]]
    res = []
    for s in range(0, len(js), FIELD_CHUNK):
        chunk = js[s:s + FIELD_CHUNK]
        res += [(ci, cj, r) for cj, r in zip(chunk, field_scores(fields[ci], [fields[x] for x in chunk],
                                                                   j["min_cells"], j["shifts"]))]
    return res


def field_overlaps(fields: dict, scope: dict, cfg: dict, workers: int | None = None) -> list[tuple]:
    """[(ci, cj, per-tier [(score, dy, dx, flip, cells), ...])] for every pair ci < cj of fields (keys) with the same
    scope value; a tier's score is the best over shifts whose overlap holds >= its min_overlap of the n x n frame, and
    shifts go only as far as the smallest min_overlap can still reach. Fork workers (FIELD_WORKERS by default) when
    this process runs a single Python thread (as data_engine.adapters.custom.segpc2021 does), else threads."""
    workers = FIELD_WORKERS if workers is None else workers
    keys = sorted(fields)
    if not keys:
        return []
    n = fields[keys[0]].n
    min_cells = [int(math.ceil(float(mo) * n * n)) for mo, _ in cfg["tiers"]]
    hmax = max(1, max(f.h for f in fields.values()))
    smax = max(0, 2 * hmax - int(math.ceil(min(min_cells) / (2 * hmax))))
    _FIELD_JOB.update(keys=keys, fields=fields, scope=scope, min_cells=min_cells, shifts=np.arange(-smax, smax + 1))
    rows = range(len(keys))
    try:
        if workers > 1 and len(keys) > 2 and threading.active_count() == 1:
            with ProcessPoolExecutor(min(workers, len(keys)), mp_context=multiprocessing.get_context("fork")) as ex:
                parts = list(ex.map(_field_row, rows))
        else:
            with ThreadPoolExecutor(max(1, workers)) as ex:
                parts = list(ex.map(_field_row, rows))
    finally:
        _FIELD_JOB.clear()
    return [x for p in parts for x in p]


def field_linked(tier_scores: list[tuple], tiers: list) -> bool:
    return any(r[0] >= float(t[1]) for r, t in zip(tier_scores, tiers))


def field_margin(tier_scores: list[tuple], tiers: list) -> float:
    """max over tiers of score - min_ncc: >= 0 exactly when the pair links."""
    return max(r[0] - float(t[1]) for r, t in zip(tier_scores, tiers))


# ---- release listing and clustering ---------------------------------------------------------------------------------
def list_release(raw: Path, a: dict) -> list[tuple[str, str, int]]:
    """[(relpath, folder, number)] of every image of the release, checked against release_folders / release_count:
    exactly those folders below release_root (two levels), <prefix><n>.jpeg with n = 1..release_count and nothing else."""
    root = raw / a["release_root"]
    folders = {str(k): str(v) for k, v in (a.get("release_folders") or {}).items()}
    count = int(a["release_count"])
    if not folders or not root.is_dir():
        raise AdapterError(f"lc25000: release_folders empty or {root} missing")
    found = sorted(f"{o.name}/{c.name}" for o in root.iterdir() for c in (o.iterdir() if o.is_dir() else [o]))
    if found != sorted(folders) or any(not (root / f).is_dir() for f in folders):
        raise AdapterError(f"lc25000: folders below {a['release_root']} {found} differ from release_folders (stop and review)")
    items = []
    for folder, prefix in sorted(folders.items()):
        pat = re.compile(rf"^{re.escape(prefix)}([1-9][0-9]*)\.jpeg$")
        nums = []
        for p in sorted((root / folder).iterdir()):
            m = pat.match(p.name)
            if not m or not p.is_file():
                raise AdapterError(f"lc25000: unexpected member {p} (stop and review)")
            nums.append(int(m.group(1)))
            items.append((p.relative_to(raw).as_posix(), folder, int(m.group(1))))
        if sorted(nums) != list(range(1, count + 1)):
            raise AdapterError(f"lc25000: {folder} holds {len(nums)} files, not {prefix}1..{prefix}{count} without gaps")
    return items


def _atomic_write(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    tmp.write_text(text)
    tmp.replace(dst)


def augment_clusters(raw: Path, a: dict, workers: int = 8) -> dict:
    """The whole release's clusters (see the module docstring), cached in <raw>/_derived/augment_clusters.json:
    {group: {relpath: group}, angle: {relpath: degrees}, duplicate_of: {relpath: kept relpath}, conflicts: [group...],
    summary: {...}}. Raises when a folder does not hold exactly originals_per_folder clusters."""
    cfg = check_match(a["augment_match"])
    fcfg = check_field(a.get("field_match"))
    items = list_release(raw, a)
    rels = [rel for rel, _, _ in items]
    images = [[rel, (raw / rel).stat().st_size] for rel in rels]
    settings = {"version": CACHE_VERSION, "match": cfg, "field": fcfg, "release_root": a["release_root"],
                "release_folders": dict(sorted(a["release_folders"].items())), "release_count": int(a["release_count"]),
                "originals_per_folder": int(a["originals_per_folder"])}
    cache = raw / "_derived" / CACHE_NAME
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("settings") == settings and c.get("images") == images:
            return c
    with Image.open(raw / rels[0]) as im:                       # every image must have the first one's square size
        side = im.size[0]
    canon = Canon(side, cfg)
    with ThreadPoolExecutor(max(1, workers)) as ex:
        feats = list(ex.map(lambda r: _features(raw / r, canon), rels))
    V = np.stack([f[1] for f in feats])
    md5 = [f[0] for f in feats]
    flat = int((np.abs(V).sum(axis=(1, 2)) == 0).sum())
    pairs, skipped = lsh_candidates(V, canon.perms, cfg["lsh_tables"], cfg["lsh_bits"], cfg["seed"])
    verified = verify_pairs(V, canon.perms, sorted(pairs))
    tau = float(cfg["min_ncc"])
    links = [(i, j) for i, j, s, *_ in verified if s >= tau]
    root = union_find(len(rels), links)
    members = defaultdict(list)
    for i, r in enumerate(root):
        members[r].append(i)
    order = sorted(members)
    mem = [members[r] for r in order]
    refs = [min(m, key=lambda i: rels[i]) for m in mem]
    ref_angles = [reference_angle(V, canon.perms, r, [i for i in m if i != r]) for r, m in zip(refs, mem)]
    best_own, best_other, own_angle, hits = reference_check(V, canon.perms, mem, refs, ref_angles, tau)
    cid = np.empty(len(rels), np.int64)
    for c, m in enumerate(mem):
        cid[m] = c
    merges = [(int(cid[i]), c) for i, c in hits]
    final = union_find(len(mem), merges)
    groups = defaultdict(list)
    for c, m in enumerate(mem):
        groups[final[c]].extend(m)
    clusters = [sorted(m) for _, m in sorted(groups.items())]          # one per original photograph
    cl_name = [min(rels[i] for i in m) for m in clusters]
    per_folder = Counter(f for m in clusters for f in {items[i][1] for i in m})
    expect = int(a["originals_per_folder"])
    if any(per_folder.get(f, 0) != expect for f in a["release_folders"]):
        raise AdapterError(f"lc25000: clusters per folder {dict(sorted(per_folder.items()))} differ from "
                           f"originals_per_folder {expect} (stop and review the matcher)")
    angles = canon.angles
    angle = {rels[i]: angles[int(own_angle[i])] for i in range(len(rels))
             if ref_angles[int(cid[i])] is not None or refs[int(cid[i])] != i}
    # stage 2: originals that are shifted fields of one stretch of tissue (field_match) join one group
    rep = {}
    for c, m in enumerate(clusters):
        known = [i for i in m if rels[i] in angle]
        if known:
            rep[c] = min(known, key=lambda i: (abs(angle[rels[i]]), rels[i]))

    def field(c: int) -> Field:
        with Image.open(raw / rels[rep[c]]) as im:
            im.draft("L", im.size)
            return Field(im.convert("L"), angle[rels[rep[c]]], fcfg)
    with ThreadPoolExecutor(max(1, workers)) as ex:
        fields = dict(zip(sorted(rep), ex.map(field, sorted(rep))))
    scope = {c: items[clusters[c][0]][1].split("/")[0] for c in rep}           # organ folder: all its classes
    scored = field_overlaps(fields, scope, fcfg)
    tiers = fcfg["tiers"]
    froot = union_find(len(clusters), [(ci, cj) for ci, cj, r in scored if field_linked(r, tiers)])
    fgroups = defaultdict(list)
    for c in range(len(clusters)):
        fgroups[froot[c]].append(c)
    group_of, cluster_of, folders_of = {}, {}, defaultdict(set)
    for cs in fgroups.values():
        g = min(cl_name[c] for c in cs)
        for c in cs:
            for i in clusters[c]:
                group_of[rels[i]] = g
                cluster_of[rels[i]] = cl_name[c]
                folders_of[g].add(items[i][1])
    cells = next(iter(fields.values())).n if fields else 0

    def audit(t: tuple) -> list:
        """[margin, cluster a, cluster b, per tier [score, dy px, dx px, flip, overlap fraction]]"""
        ci, cj, r = t
        return [round(field_margin(r, tiers), 5), cl_name[ci], cl_name[cj],
                [[round(s, 5), dy * fcfg["cell"], dx * fcfg["cell"], FLIPS[f], round(cnt / cells ** 2, 3)]
                 for s, dy, dx, f, cnt in r]]
    by_margin = sorted(scored, key=lambda t: (-field_margin(t[2], tiers), t[0], t[1]))
    flinked = [t for t in by_margin if field_linked(t[2], tiers)]
    funlinked = [t for t in by_margin if not field_linked(t[2], tiers)]
    tier_summary = []
    for k, (mo, mn) in enumerate(tiers):
        by_tier = [t[2][k][0] for t in flinked if t[2][k][0] >= float(mn)]
        tier_summary.append({"min_overlap": mo, "min_ncc": mn, "links": len(by_tier),
                             "link_min": round(min(by_tier), 5) if by_tier else None,
                             "unlinked_max": round(max((t[2][k][0] for t in funlinked), default=-2.0), 5)})
    first = {}
    dup = {}
    for i in sorted(range(len(rels)), key=lambda i: (items[i][1], items[i][2])):
        if md5[i] in first:
            dup[rels[i]] = first[md5[i]]
        else:
            first[md5[i]] = rels[i]
    scores = [s for _, _, s, *_ in verified]
    linked = [s for s in scores if s >= tau]
    size = Counter(len(m) for m in clusters)
    out = {"settings": settings, "images": images, "image_size": [side, side], "group": group_of,
           "cluster": cluster_of, "angle": angle, "duplicate_of": dup,
           "conflicts": sorted(g for g, fs in folders_of.items() if len(fs) > 1),
           "field_links": [audit(t) for t in flinked], "field_near": [audit(t) for t in funlinked[:FIELD_NEAR]],
           "summary": {"candidates": len(scores), "links": len(linked), "lsh_runs_skipped": skipped, "flat_disks": flat,
                       "link_min_ncc": round(min(linked), 5) if linked else None,
                       "unlinked_max_ncc": round(max([s for s in scores if s < tau], default=-1.0), 5),
                       "own_reference_min_ncc": round(float(best_own.min()), 5) if len(rels) else None,
                       "other_reference_max_ncc": round(float(best_other.max()), 5) if len(rels) else None,
                       "reference_merges": len(merges), "clusters": len(clusters),
                       "cluster_sizes": {str(k): v for k, v in sorted(size.items())},
                       "duplicate_sets": len({first_rel for first_rel in dup.values()}),
                       "canonical_cells": canon.dim,
                       "field_cells": cells, "field_unknown_angle": len(clusters) - len(rep),
                       "field_pairs": len(scored), "field_links": len(flinked), "field_tiers": tier_summary,
                       "groups": len(fgroups),
                       "clusters_per_group": {str(k): v for k, v in
                                              sorted(Counter(len(cs) for cs in fgroups.values()).items())}}}
    _atomic_write(cache, json.dumps(out, indent=0))
    return out


# ---- records -------------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    label_values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if not label_values or any(v not in natives for v in label_values.values()) or set(label_values.values()) != natives:
        raise AdapterError(f"lc25000: label_values {label_values} must map onto the registry natives {sorted(natives)}")
    organ = str(a["root"])
    mine = {f"{organ}/{k}" for k in label_values}
    if not mine <= set(a.get("release_folders") or {}):
        raise AdapterError(f"lc25000: {sorted(mine)} not all in release_folders")
    if not ctx.usable("train"):                  # no official split: every image is official train
        return
    res = augment_clusters(ctx.raw, a)
    conflicts = set(res["conflicts"])
    prefix = f"{a['release_root']}/{organ}/"
    sm = res["summary"]
    ctx.stats["augment_candidates"] = sm["candidates"]
    ctx.stats["augment_links"] = sm["links"]
    ctx.stats["augment_link_min_ncc"] = sm["link_min_ncc"] or 0.0
    ctx.stats["augment_unlinked_max_ncc"] = sm["unlinked_max_ncc"]
    ctx.stats["augment_other_reference_max_ncc"] = sm["other_reference_max_ncc"] or 0.0
    ctx.stats["augment_reference_merges"] = sm["reference_merges"]
    ctx.stats["field_pairs"] = sm["field_pairs"]
    ctx.stats["field_links"] = sm["field_links"]
    for k, t in enumerate(sm["field_tiers"], 1):
        ctx.stats[f"field_tier{k}_links"] = t["links"]
        ctx.stats[f"field_tier{k}_link_min_ncc"] = t["link_min"] if t["link_min"] is not None else 0.0
        ctx.stats[f"field_tier{k}_unlinked_max_ncc"] = t["unlinked_max"]
    ctx.stats["field_unknown_angle"] = sm["field_unknown_angle"]
    entry_clusters, entry_groups = Counter(), defaultdict(set)
    conflict_groups, conflict_clusters = set(), set()
    size = list(res["image_size"])
    for rel, _ in res["images"]:
        if not rel.startswith(prefix):
            continue
        folder = rel[len(prefix):].split("/")[0]
        native = label_values.get(folder)
        if native is None:
            raise AdapterError(f"lc25000: folder {folder} not in label_values")
        g, cl = res["group"][rel], res["cluster"][rel]
        if g in conflicts:      # one original, or shifted fields of one stretch of tissue, under two classes: dropped
            conflict_groups.add(g)
            conflict_clusters.add(cl)
            ctx.stats["skip:label_conflict"] += 1
            continue
        entry_clusters[cl] += 1
        entry_groups[g].add(cl)
        if rel in res["duplicate_of"]:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        angle = res["angle"].get(rel)
        ctx.stats["augment_angle_unknown" if angle is None else f"augment_angle_abs_le10:{abs(angle) <= 10}"] += 1
        yield ctx.record(ctx.raw / rel, rel, "train", labels=[native], size=size, group_override=g,
                         augment_cluster=cl, augment_angle=angle)
    ctx.stats["augment_clusters"] = len(entry_clusters)
    ctx.stats["augment_largest_cluster"] = max(entry_clusters.values(), default=0)
    ctx.stats["augment_smallest_cluster"] = min(entry_clusters.values(), default=0)
    ctx.stats["groups"] = len(entry_groups)
    ctx.stats["groups_of_several_clusters"] = sum(len(v) > 1 for v in entry_groups.values())
    ctx.stats["label_conflict_groups"] = len(conflict_groups)
    ctx.stats["label_conflict_clusters"] = len(conflict_clusters)
