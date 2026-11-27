"""IDRiD adapter (registry entries idrid_dr_grading, idrid_dme_grading and idrid_segmentation; download_group idrid).

Layout (verified 2026-11-27 on the members extracted from the team's manual drop: 'A. Segmentation.zip', 297 of 446
file members, and 'B. Disease Grading.zip', 416 of 520; fetch_config idrid.extract), below <raw>/:
  A. Segmentation/1. Original Images/a. Training Set/IDRiD_<nn>.jpg       54 RGB JPEGs, 4288 x 2848, nn = 01..54
  A. Segmentation/2. All Segmentation Groundtruths/a. Training Set/<folder>/IDRiD_<nn>_<suffix>.tif
      one binary mask per class and image: 4288 x 2848 palette TIFFs (mode P, index 0 = black, 1 = red), indices 0/1 only,
      none empty. 1. Microaneurysms (_MA, all 54 images), 2. Haemorrhages (_HE, 53: none for IDRiD_43), 3. Hard Exudates
      (_EX, 54), 4. Soft Exudates (_SE, 26), 5. Optic Disc (_OD, 54)
  B. Disease Grading/1. Original Images/a. Training Set/IDRiD_<nnn>.jpg   413 RGB JPEGs, 4288 x 2848, nnn = 001..413
  B. Disease Grading/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv
      CRLF; header 'Image name,Retinopathy grade,Risk of macular edema ' (trailing space) plus 9 empty columns; 413 rows
      IDRiD_001..413, one per image file (no image without a row, no row without an image); DR 0-4: 134 / 20 / 136 / 74
      / 49 and DME 0-2: 177 / 41 / 195, the challenge paper's Table 4
  <part>/LICENSE.txt and <part>/CC-BY-4.0.txt (CC BY 4.0)
The testing sets ('b. Testing Set' folders and the testing-labels CSV) were never extracted. LAYOUT names the only
entries allowed in each folder above the files; any other name (a testing folder above all) raises before any image,
mask or label file is opened (names are compared; nothing below an unexpected name is listed). Every file on disk is
therefore official 'train', decided from those folder names, and ctx.usable('train') is checked before anything is read.

Groups (split.group_key image): no patient id is published, and both parts hold the same photographs under different
numbers as well as other photographs of the same eyes, so the group is a same-eye cluster over the training images of
BOTH parts (467): union-find over two kinds of links, group = the cluster's smallest relpath (merge_groups):
  * near-duplicates: long-hash (data_engine.decontam.hashing.long_hash) distance <= near_dup_max_dist (0.18)
    (kvasir_seg.near_dup_groups, cached in <raw>/_derived/near_dup_groups.json);
  * same-eye photographs (same_eye_links, settings adapter_args.same_eye, cached in <raw>/_derived/same_eye_links.json
    with every pair scoring >= report_ncc, reused while the images (relpath, size) and settings are unchanged): every
    pair is scored by the masked normalized cross-correlation (Padfield) of the photographs' dark fine structure (green
    channel at 268 px wide = 1/16, its Gaussian blur (sigma 2.5 px) minus itself, clipped at 0: vessels and haemorrhages
    stay, bright exudates, which change between visits, drop out) in a 140-px square around the field-of-view centre,
    maximized over every shift of up to 60 px per axis and every rotation of -10 to +10 degrees in 0.5-degree steps
    (one job per rotation; the 108,811 pairs take about 4 minutes in 8 processes); linked at >= min_ncc (0.5).
All three entries compute the same groups and core's group hash is keyed by the download group 'idrid', so a photograph
takes the same holdout side in every entry. Measured 2026-11-27 on the 467 images: 42 segmentation images are copies of
grading images (3 byte-identical: seg 01 = grading 102, 02 = 366, 03 = 369; 39 re-encoded, long-hash 0.002-0.022, 64-px
thumbnail MAD <= 0.44), 4 are other photographs of an eye in the grading set (seg 26 ~ grading 299 at long-hash 0.121,
seg 39 ~ 271 at 0.151; seg 11 ~ 083 and seg 25 ~ 347 by the linker only), and 8 have no counterpart among the grading
training images (seg 04, 09, 12, 22, 30, 31, 32, 45). The grading set holds 5 byte-identical pairs (021 = 391,
028 = 327, 045 = 333, 073 = 375, 079 = 279) and one same-eye pair within long-hash 0.18 (013 ~ 397 at 0.139, darker
exposure). The linker scores the 47 copies 0.986-1.000 and these 3 same-eye pairs 0.799-0.860 (it finds all 50
long-hash pairs on its own), and links 9 pairs that the long hash puts at 0.248-0.383 (the closest long-hash pairs,
0.221-0.235, are different eyes, so no long-hash cutoff separates them): seg 25 ~ 347 (NCC 0.896), seg 11 ~ 083 (0.885),
319 ~ 338 (0.846, rotated 2 degrees), 133 ~ 282 (0.786, rotated 6 degrees; also seg 40 = 282 ~ 133 at 0.751), 038 ~ 126
(0.784), 043 ~ 401 (0.764), 046 ~ 404 (0.728, shifted 25 x 34 px at 1/16; 046 was held out and 404 trained on before the
linker) and 339 ~ 354 (0.555: the vessels coincide, the lesions differ, so probably another visit). The next pairs score
at most 0.454 (046 ~ 213, then 148 ~ 223 at 0.453 and six more down to 0.408, all overlaid at the found alignment: their
vessels do not coincide). The 467 images form 409 groups (56 pairs and one triple: seg 40, grading 133 and 282).

Grading (mode dr_grading | dme_grading): label = label_codes[value of label_column] in the image's CSV row (header cells
are stripped, so the header 'Risk of macular edema ' matches label_column 'Risk of macular edema'). expected_counts pins
the CSV's per-code counts and any difference raises, as does a code outside label_codes or a row without its image; an
image without a row is skipped (skip:no_label_row; none on disk). The grading images of one group must agree on the
entry's grade: then byte-identical copies yield one record (the lowest image number; skip:duplicate_image) and distinct
photographs one record each; otherwise none of the group's grading images yields a record (skip:cluster_label_conflict).
Measured: DR conflicts in 021/391 (grades 1 / 2), 028/327 (4 / 3), 013/397 (3 / 2) and 046/404 (4 / 2); DME conflicts
in 045/333 (0 / 1), 133/282 (0 / 1), 038/126 (0 / 2) and 043/401 (0 / 1). Records: DR 402 (grades 0-4: 134 / 18 / 131 /
72 / 47), DME 401 (0-2: 171 / 37 / 193).

Segmentation (mode segmentation): one record per image with at least one kept class (54). A class is kept when its mask
exists, is non-empty and has at least min_mask_area_frac x (longer image side)^2 foreground pixels (6e-5: 1,103 px at
4288 x 2848, about 16 px once stored at 512 px; the ddr_lesions rule); a missing mask means 'not annotated as present'
(registry missing_masks). Measured: Microaneurysms is left out for IDRiD_04 (804 px) and IDRiD_43 (914 px). The label map
(uint8, value = position in mask_classes + 1) goes to <raw>/_derived/labelmaps_<tag>/IDRiD_<nn>.png (<tag> = a hash of
the classes, the priority and the visibility setting; rewritten only when its content changes). Pixels in several masks
keep the first class of mask_priority (lesions before the optic disc, so a haemorrhage on the disc stays a haemorrhage).
Measured overlaps are small: Haemorrhages / Optic Disc 3,646 px in 3 images, Haemorrhages / Soft Exudates 1,349 px in 5,
Haemorrhages / Hard Exudates 503 px in 13, Microaneurysms / Soft Exudates 178 px in 1, Microaneurysms / Hard Exudates
175 px in 9, Microaneurysms / Haemorrhages 19 px in 3, Hard / Soft Exudates 8 px in 2. Boxes (registry box_rule) are
the 8-connected components of each kept class's own mask (not the priority-cut label map), largest first per class, that
have at least box_min_area px and a shorter side of at least the class's min_box_side_frac x longer image side: 0.004 by
default (17 px, about 2 px at 512-px storage), 0.015625 for Hard Exudates (67 px = 8 px at 512: 258 of the 7,511
components in 32 images; under the default their boxes had a median shorter side of 3.3 px at 512); a class with
'boxes: false' (Microaneurysms: boxes of 2-6 px at 512) is never boxed and stays mask-grounded (stats
not_boxed:<class>). The detection answer is then the K=10 largest kept boxes per class (docs/compliance.md section 7);
smaller lesions stay in the masks. labels = mask_labels = the kept classes (sorted); size [w, h]; count = number of boxes.

Cross-part test rule (registry split.notes; PENDING a user decision, so every IDRiD entry carries training_hold): the
registry drops segmentation training images that are grading TEST images and grading training images that are
segmentation TEST images. Either needs the other part's testing images hashed as a reference set (docs/compliance.md
section 4). That has not been approved, and no testing member was extracted or read. Since the 81 segmentation images are
drawn from the 516 graded images, the 8 unmatched segmentation images and the 4 other photographs of grading eyes are
probably grading test images, and some segmentation test images are probably grading training images (42 of the 54
segmentation training images are); neither set can be identified without the testing images.
"""
from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing
import os
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.fft import next_fast_len

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.kvasir_seg import near_dup_groups
from data_engine.adapters.masks import components
from data_engine.guard import assert_not_quarantined

SEG, GRAD = "A. Segmentation", "B. Disease Grading"
TRAIN_FOLDER = "a. Training Set"
SEG_IMAGES = f"{SEG}/1. Original Images/{TRAIN_FOLDER}"
SEG_MASKS = f"{SEG}/2. All Segmentation Groundtruths/{TRAIN_FOLDER}"
GRAD_IMAGES = f"{GRAD}/1. Original Images/{TRAIN_FOLDER}"
GRAD_LABELS = f"{GRAD}/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv"
LICENCE_FILES = {"LICENSE.txt", "CC-BY-4.0.txt"}
# folder -> the only entries allowed in it: the official TRAINING members. Anything else (a 'b. Testing Set' folder or
# the testing-labels CSV above all) raises before any file is opened; names are compared, never opened or listed below.
LAYOUT = {
    SEG: {"1. Original Images", "2. All Segmentation Groundtruths"} | LICENCE_FILES,
    GRAD: {"1. Original Images", "2. Groundtruths"} | LICENCE_FILES,
    f"{SEG}/1. Original Images": {TRAIN_FOLDER},
    f"{SEG}/2. All Segmentation Groundtruths": {TRAIN_FOLDER},
    f"{GRAD}/1. Original Images": {TRAIN_FOLDER},
    f"{GRAD}/2. Groundtruths": {GRAD_LABELS.rsplit("/", 1)[1]},
}
SEG_NAME = re.compile(r"^IDRiD_(?P<n>\d{2})\.jpg$")
GRAD_NAME = re.compile(r"^IDRiD_(?P<n>\d{3})\.jpg$")
MODES = ("dr_grading", "dme_grading", "segmentation")
TEST_WORD = re.compile(r"test", re.IGNORECASE)
MASK_CLASS_KEYS = {"native", "folder", "suffix", "boxes", "min_box_side_frac"}


def check_layout(raw: Path) -> None:
    """Raise unless every folder of LAYOUT holds only its allowed entries (a missing part folder is allowed: the other
    part may still be used). Testing material is named in the error and never opened."""
    for folder, allowed in LAYOUT.items():
        d = raw / folder
        if not d.is_dir():
            continue
        extra = sorted(p.name for p in d.iterdir() if p.name not in allowed)
        if extra:
            kind = "official testing material" if any(TEST_WORD.search(n) for n in extra) else "unexpected entries"
            raise AdapterError(f"idrid: {kind} in {folder}: {extra} (only the training members may be on disk)")


def list_images(raw: Path, folder: str, pattern: re.Pattern) -> dict[str, Path]:
    """{stem: path} of one training-image folder; a name outside `pattern` raises (layout drift, e.g. a .part file)."""
    d = raw / folder
    if not d.is_dir():
        raise AdapterError(f"idrid: {folder} is not on disk")
    out = {}
    for p in sorted(d.iterdir()):
        if not pattern.match(p.name):
            raise AdapterError(f"idrid: unexpected file {folder}/{p.name}")
        out[p.stem] = p
    return out


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- same-eye linker (adapter_args.same_eye; module docstring, Groups) ----------------------------------------------
SAME_EYE_METHOD = "masked_ncc_dark_highpass_v1"
SAME_EYE_KEYS = ("work_width", "centre", "crop", "sigma", "max_deg", "step_deg", "max_shift", "report_ncc")
PAIR_BLOCK = 48                          # moving images per batched inverse FFT
EYE_WORKERS = 8                          # shared node: at most 8 processes (one rotation per job)
_EYE: dict = {}                          # per process: the crops, settings and FFT geometry (_eye_init)


def eye_params(spec: dict | None) -> dict:
    """The settings that determine the scores (SAME_EYE_KEYS), normalized for the cache key; min_ncc is read separately
    (it only filters the cached scores, so changing it within report_ncc .. 1 needs no rescoring)."""
    if not spec:
        raise AdapterError("idrid: adapter_args.same_eye (the same-eye linker settings) is missing")
    missing = [k for k in (*SAME_EYE_KEYS, "min_ncc") if k not in spec]
    if missing:
        raise AdapterError(f"idrid: adapter_args.same_eye lacks {missing}")
    p = {"work_width": int(spec["work_width"]), "centre": [float(v) for v in spec["centre"]], "crop": int(spec["crop"]),
         "max_shift": int(spec["max_shift"])}
    p.update({k: float(spec[k]) for k in ("sigma", "max_deg", "step_deg", "report_ncc")})
    if not (0 <= p["max_shift"] < p["crop"] and p["step_deg"] > 0 and p["max_deg"] >= 0 and p["sigma"] > 0):
        raise AdapterError(f"idrid: same_eye settings out of range: {p}")
    if float(spec["min_ncc"]) < p["report_ncc"]:
        raise AdapterError("idrid: same_eye.min_ncc must not be below report_ncc (only pairs >= report_ncc are cached)")
    return p


def eye_angles(p: dict) -> list[float]:
    n = int(round(p["max_deg"] / p["step_deg"]))
    return [round(k * p["step_deg"], 4) for k in range(-n, n + 1)]


def _margin(p: dict) -> int:
    """Pixels around the crop that a rotation by up to max_deg about its centre reads."""
    t = np.deg2rad(p["max_deg"])
    return int(np.ceil(p["crop"] / 2 * (np.cos(t) + np.sin(t) - 1))) + 2


def eye_crop(path: Path, p: dict) -> np.ndarray:
    """The square (crop + 2 x margin px) around the field-of-view centre of the image's dark fine structure: the green
    channel resized to work_width px wide (JPEG draft decoding, then a box filter), its Gaussian blur (sigma px) minus
    itself, clipped at 0. Vessels and haemorrhages stay; bright exudates, which change between visits, drop out."""
    tw = p["work_width"]
    with Image.open(path) as im:
        w, h = im.size
        th = max(1, round(h * tw / w))
        im.draft("RGB", (tw, th))
        g = np.asarray(im.convert("RGB").resize((tw, th), Image.BOX), np.float32)[..., 1]
    f = np.maximum(ndimage.gaussian_filter(g, p["sigma"]) - g, 0.0)
    big = p["crop"] + 2 * _margin(p)
    x0, y0 = round(p["centre"][0] * tw) - big // 2, round(p["centre"][1] * th) - big // 2
    if x0 < 0 or y0 < 0 or x0 + big > tw or y0 + big > th:
        raise AdapterError(f"idrid: the same_eye crop ({big} px) does not fit {path.name} at {tw} x {th} px")
    return np.ascontiguousarray(f[y0:y0 + big, x0:x0 + big])


def _geometry(p: dict) -> dict:
    """FFT size L (a fast length >= crop + max_shift, so the circular correlation equals the linear one for every
    scored shift), the window of scored shifts (-max_shift .. max_shift per axis, as FFT indices), the overlap pixels
    per scored shift and the FFT of the crop frame."""
    c, s = p["crop"], p["max_shift"]
    L = next_fast_len(c + s, real=True)
    win = np.r_[L - s:L, 0:s + 1]
    ov = (c - np.abs(np.arange(-s, s + 1))).astype(np.float32)
    n = np.outer(ov, ov)
    return {"L": L, "win": win, "n": n, "sqn": np.sqrt(n), "one": np.fft.rfft2(np.ones((c, c), np.float32), s=(L, L))}


def _window(a: np.ndarray, win: np.ndarray) -> np.ndarray:
    """The scored shifts of correlation maps (last two axes), ordered from -max_shift to +max_shift."""
    return np.take(np.take(a, win, axis=-2), win, axis=-1)


def _terms(crop: np.ndarray, side: str, g: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FFT terms of one crop for the masked NCC (Padfield): the zero-padded FFT of the standardized crop and, over the
    scored shifts, its sum over the overlap / sqrt(overlap pixels) and 1 / sqrt(its sum of squared deviations over the
    overlap) (0 where the overlap is flat), as the fixed ('a') or the moving ('b') image."""
    L = g["L"]
    z = ((crop - crop.mean()) / (crop.std() + 1e-6)).astype(np.float32)
    fz, fz2 = np.fft.rfft2(z, s=(L, L)), np.fft.rfft2(z * z, s=(L, L))
    one = g["one"]
    if side == "a":
        s1, s2 = np.fft.irfft2(fz * np.conj(one), s=(L, L)), np.fft.irfft2(fz2 * np.conj(one), s=(L, L))
    else:
        s1, s2 = np.fft.irfft2(one * np.conj(fz), s=(L, L)), np.fft.irfft2(one * np.conj(fz2), s=(L, L))
    q = _window(s1, g["win"]) / g["sqn"]
    v = _window(s2, g["win"]) - q * q
    ok = v > 1e-3 * g["n"]
    r = np.zeros(v.shape, np.float32)
    r[ok] = 1.0 / np.sqrt(v[ok])
    return fz.astype(np.complex64), q.astype(np.float32), r


def _eye_init(crops: list[np.ndarray], p: dict) -> None:
    _EYE.clear()
    _EYE.update(crops=crops, p=p, g=_geometry(p))


def _eye_angle(deg: float) -> tuple[float, np.ndarray, np.ndarray]:
    """(deg, best NCC, its shift) for every pair i < j (upper triangle of n x n; shift = (dx, dy) in work px that moves
    image j, rotated by deg about the crop centre, onto image i): the masked NCC maximized over every shift of at most
    max_shift px per axis."""
    crops, p, g = _EYE["crops"], _EYE["p"], _EYE["g"]
    c, s, L, win = p["crop"], p["max_shift"], g["L"], g["win"]
    m = (crops[0].shape[0] - c) // 2

    def cut(b: np.ndarray, d: float) -> np.ndarray:
        return (ndimage.rotate(b, d, reshape=False, order=1) if d else b)[m:m + c, m:m + c]
    n, w = len(crops), 2 * s + 1
    fixed = [_terms(cut(b, 0.0), "a", g) for b in crops]
    fb = np.empty((n, L, L // 2 + 1), np.complex64)
    qb, rb = np.empty((n, w, w), np.float32), np.empty((n, w, w), np.float32)
    for j, b in enumerate(crops):
        fb[j], qb[j], rb[j] = _terms(cut(b, deg), "b", g)
    best = np.full((n, n), -1.0, np.float32)
    shift = np.zeros((n, n, 2), np.int16)
    for i in range(n - 1):
        fa, qa, ra = fixed[i]
        for j0 in range(i + 1, n, PAIR_BLOCK):
            j1 = min(n, j0 + PAIR_BLOCK)
            sab = _window(np.fft.irfft2(fa[None] * np.conj(fb[j0:j1]), s=(L, L)), win)
            ncc = ((sab - qa[None] * qb[j0:j1]) * (ra[None] * rb[j0:j1])).reshape(j1 - j0, -1)
            u = ncc.argmax(1)
            best[i, j0:j1] = ncc[np.arange(j1 - j0), u]
            uy, ux = np.divmod(u, w)
            shift[i, j0:j1, 0], shift[i, j0:j1, 1] = ux - s, uy - s
    return deg, best, shift


def _mp_context():
    """'fork' while this process runs a single thread, else 'forkserver' (a child forked from a multi-threaded process
    can deadlock)."""
    return multiprocessing.get_context("fork" if threading.active_count() == 1 else "forkserver")


def score_pairs(paths: list[Path], p: dict, workers: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(best NCC, [deg, dx, dy] at it) for every pair i < j of `paths` (upper triangles), over eye_angles(p): one job
    per angle, in up to `workers` processes."""
    crops = [eye_crop(path, p) for path in paths]
    angles = eye_angles(p)
    n = len(crops)
    if n < 2:
        return np.full((n, n), -1.0, np.float32), np.zeros((n, n, 3), np.float32)
    if workers <= 1 or n * (n - 1) // 2 * len(angles) < 20000:
        _eye_init(crops, p)
        try:
            results = [_eye_angle(d) for d in angles]
        finally:
            _EYE.clear()
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(angles)), mp_context=_mp_context(),
                                 initializer=_eye_init, initargs=(crops, p)) as ex:
            results = list(ex.map(_eye_angle, angles))
    best = np.full((n, n), -1.0, np.float32)
    arg = np.zeros((n, n, 3), np.float32)
    for deg, b, s in sorted(results, key=lambda r: abs(r[0])):      # ties keep the smallest rotation
        better = b > best
        best[better] = b[better]
        arg[better] = np.concatenate([np.full((int(better.sum()), 1), deg, np.float32), s[better]], axis=1)
    return best, arg


def same_eye_links(paths: dict[str, Path], spec: dict, cache: Path,
                   workers: int = EYE_WORKERS) -> tuple[list[list], int]:
    """([relpath a, relpath b, ncc, deg, dx, dy] for every pair with ncc >= same_eye.min_ncc, number of pairs scored
    >= report_ncc). Every pair with ncc >= report_ncc is cached in `cache` (<raw>/_derived/same_eye_links.json),
    reused while the images (relpath, size) and the scoring settings are unchanged."""
    p = eye_params(spec)
    min_ncc = float(spec["min_ncc"])
    rels = sorted(paths)
    images = [[r, paths[r].stat().st_size] for r in rels]
    scored = None
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("method") == SAME_EYE_METHOD and c.get("params") == p and c.get("images") == images:
            scored = c["scored"]
    if scored is None:
        best, arg = score_pairs([paths[r] for r in rels], p, workers)
        iu, ju = np.nonzero(np.triu(best >= p["report_ncc"], 1))
        scored = sorted(([rels[i], rels[j], round(float(best[i, j]), 4), float(arg[i, j, 0]), int(arg[i, j, 1]),
                          int(arg[i, j, 2])] for i, j in zip(iu, ju)), key=lambda s: (-s[2], s[0], s[1]))
        payload = {"method": SAME_EYE_METHOD, "params": p, "images": images, "pairs": len(rels) * (len(rels) - 1) // 2,
                   "scored": scored}
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f".{cache.stem}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, indent=0))
        tmp.replace(cache)
    return [s for s in scored if s[2] >= min_ncc], len(scored)


def merge_groups(groups: dict[str, str], links: list[list]) -> dict[str, str]:
    """Union-find over the near-duplicate groups and the same-eye links; each merged cluster is named by its smallest
    relpath (as the near-duplicate groups are)."""
    parent = {r: r for r in groups}

    def find(r: str) -> str:
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        return r

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    for r, g in groups.items():
        union(r, g)
    for a, b, *_ in links:
        union(a, b)
    return {r: find(r) for r in groups}


def read_grades(path: Path, id_column: str, label_column: str) -> dict[str, str]:
    """{image id: raw grade} from the training-labels CSV. Header cells are stripped; empty rows and empty trailing
    columns are ignored; a duplicate image id raises."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]] if rows else []
    missing = [c for c in (id_column, label_column) if c not in header]
    if missing:
        raise AdapterError(f"idrid: {path.name} has no column {missing} (header {header})")
    i, j = header.index(id_column), header.index(label_column)
    out: dict[str, str] = {}
    for r in rows[1:]:
        if not any(c.strip() for c in r):
            continue
        key = r[i].strip()
        if key in out:
            raise AdapterError(f"idrid: {path.name} lists {key} twice")
        out[key] = r[j].strip()
    return out


def check_expected(counts: Counter, expected: dict | None) -> None:
    if expected is None:
        return
    want = {str(k): int(v) for k, v in expected.items()}
    got = {k: int(v) for k, v in counts.items()}
    if got != want:
        raise AdapterError(f"idrid: label CSV counts per code {dict(sorted(got.items()))} differ from "
                           f"adapter_args.expected_counts {dict(sorted(want.items()))}")


def select_grading(stems: list[str], grade: dict[str, str], group: dict[str, str], md5: dict[str, str],
                   stats: Counter) -> list[str]:
    """The stems that yield a record (module docstring): per group, all grading images must carry the same grade; then
    byte-identical copies collapse to the lowest stem; otherwise the group's images are all dropped."""
    by_group: dict[str, list[str]] = defaultdict(list)
    for s in sorted(stems):
        by_group[group[s]].append(s)
    keep = set()
    for members in by_group.values():
        if len({grade[s] for s in members}) > 1:
            stats["skip:cluster_label_conflict"] += len(members)
            continue
        seen = set()
        for s in members:
            if md5[s] in seen:
                stats["skip:duplicate_image"] += 1
                continue
            seen.add(md5[s])
            keep.add(s)
    return [s for s in stems if s in keep]


def list_masks(raw: Path, images: dict[str, Path], where: dict[str, tuple[str, str]]) -> dict[str, int]:
    """{class: mask files on disk}. The training ground-truth folder may hold only the class folders, and a class folder
    only 'IDRiD_<nn>_<suffix>.tif' files of images on disk; anything else raises (layout drift)."""
    root = raw / SEG_MASKS
    folders = {folder for folder, _ in where.values()}
    extra = sorted(p.name for p in root.iterdir() if p.name not in folders) if root.is_dir() else []
    if extra:
        raise AdapterError(f"idrid: unexpected entries in {SEG_MASKS}: {extra}")
    out = {}
    for c, (folder, suffix) in where.items():
        d = root / folder
        names = sorted(p.name for p in d.iterdir()) if d.is_dir() else []
        pat = re.compile(rf"^(?P<stem>IDRiD_\d{{2}})_{re.escape(suffix)}\.tif$")
        bad = [n for n in names if not pat.match(n) or pat.match(n)["stem"] not in images]
        if bad:
            raise AdapterError(f"idrid: unexpected files in {SEG_MASKS}/{folder}: {bad[:5]}")
        out[c] = len(names)
    return out


def read_mask(path: Path) -> np.ndarray:
    """bool HxW foreground of one class mask: palette index (mode P, indices 0/1) or grey value (L, 1) above 0."""
    with Image.open(path) as im:
        mode = im.mode
        if mode not in ("P", "L", "1"):
            raise AdapterError(f"idrid: {path.name} has mode {mode}, expected a palette or grey mask")
        a = np.asarray(im)
    if mode == "P" and a.size and int(a.max()) > 1:
        raise AdapterError(f"idrid: {path.name} uses palette indices above 1")
    return a > 0


def settings_tag(classes: list[str], priority: list[str], min_frac: float) -> str:
    payload = json.dumps({"classes": classes, "priority": priority, "min_mask_area_frac": min_frac})
    return hashlib.sha1(payload.encode()).hexdigest()[:10]


def _write_png_if_changed(dst: Path, lm: np.ndarray) -> None:
    if dst.exists():
        with Image.open(dst) as old:
            if np.array_equal(np.asarray(old), lm):
                return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(lm).save(tmp, format="PNG")
    tmp.replace(dst)


def _grading_records(ctx: Context, images: dict[str, Path], groups: dict[str, str]) -> Iterator[dict]:
    a = ctx.args
    codes = {str(k): v for k, v in a["label_codes"].items()}
    grades = read_grades(ctx.raw / GRAD_LABELS, a["id_column"], a["label_column"])
    check_expected(Counter(grades.values()), (a.get("expected_counts") or {}).get("train"))
    unknown = sorted({g for g in grades.values() if g not in codes})
    if unknown:
        raise AdapterError(f"idrid: grades {unknown} in {a['label_column']!r} are not in adapter_args.label_codes")
    orphans = sorted(set(grades) - set(images))
    if orphans:
        raise AdapterError(f"idrid: {len(orphans)} CSV rows without an image (e.g. {orphans[:3]}): incomplete extraction?")
    stems = []
    for s in images:
        if s in grades:
            stems.append(s)
        else:
            ctx.stats["skip:no_label_row"] += 1
    rel = {s: images[s].relative_to(ctx.raw).as_posix() for s in stems}
    keep = select_grading(stems, grades, {s: groups[rel[s]] for s in stems}, {s: _md5(images[s]) for s in stems},
                          ctx.stats)
    for s in keep:
        with Image.open(images[s]) as im:
            w, h = im.size
        native = codes[grades[s]]
        ctx.stats[f"grade:{grades[s]}"] += 1
        yield ctx.record(images[s], rel[s], "train", labels=[native], size=[w, h], group_override=groups[rel[s]],
                         image_id=s)


def _segmentation_records(ctx: Context, images: dict[str, Path], groups: dict[str, str]) -> Iterator[dict]:
    a = ctx.args
    spec = [dict(c) for c in a["mask_classes"]]
    classes = [c["native"] for c in spec]
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(classes) - natives:
        raise AdapterError(f"idrid: mask_classes {sorted(set(classes) - natives)} are not registry natives")
    unknown = sorted({k for c in spec for k in c} - MASK_CLASS_KEYS)
    if unknown:
        raise AdapterError(f"idrid: unknown mask_classes keys {unknown} (allowed: {sorted(MASK_CLASS_KEYS)})")
    where = {c["native"]: (c["folder"], c["suffix"]) for c in spec}
    boxed = {c["native"]: bool(c.get("boxes", True)) for c in spec}            # False: never a detection target
    side_frac = {c["native"]: float(c.get("min_box_side_frac", a.get("min_box_side_frac", 0.0))) for c in spec}
    priority = list(a.get("mask_priority") or classes)
    if sorted(priority) != sorted(classes):
        raise AdapterError("idrid: mask_priority must list every mask class once")
    files = list_masks(ctx.raw, images, where)
    expected = a.get("expected_mask_files")
    if expected is not None and {str(k): int(v) for k, v in expected.items()} != files:
        raise AdapterError(f"idrid: mask files per class {files} differ from adapter_args.expected_mask_files {expected}")
    min_frac = float(a.get("min_mask_area_frac", 0.0))
    box_min_area = int(a.get("box_min_area", 1))
    value = {c: i + 1 for i, c in enumerate(classes)}
    derived = ctx.raw / "_derived" / f"labelmaps_{settings_tag(classes, priority, min_frac)}"
    for stem, path in images.items():
        rel = path.relative_to(ctx.raw).as_posix()
        with Image.open(path) as im:
            w, h = im.size
        min_visible = min_frac * max(w, h) ** 2
        masks: dict[str, np.ndarray] = {}
        for c in classes:
            folder, suffix = where[c]
            mp = ctx.raw / SEG_MASKS / folder / f"{stem}_{suffix}.tif"
            if not mp.is_file():
                ctx.stats[f"missing_mask:{c}"] += 1
                continue
            m = read_mask(mp)
            if m.shape != (h, w):
                raise AdapterError(f"idrid: {mp.name} is {m.shape[1]} x {m.shape[0]}, its image {w} x {h}")
            area = int(np.count_nonzero(m))
            if area == 0:
                ctx.stats[f"empty_mask:{c}"] += 1
                continue
            if area < min_visible:
                ctx.stats[f"small_mask:{c}"] += 1
                continue
            masks[c] = m
        lm = np.zeros((h, w), np.uint8)
        for c in priority:
            if c in masks:
                lm[masks[c] & (lm == 0)] = value[c]
        kept = sorted(c for c in masks if (lm == value[c]).any())
        for c in set(masks) - set(kept):
            ctx.stats[f"covered_by_priority:{c}"] += 1
        if not kept:
            ctx.stats["skip:no_kept_class"] += 1
            continue
        boxes, box_labels = [], []
        for c in classes:
            if c not in kept:
                continue
            if not boxed[c]:
                ctx.stats[f"not_boxed:{c}"] += 1
                continue
            min_side = side_frac[c] * max(w, h)
            for b in components(masks[c].view(np.uint8), 1, box_min_area):
                if min(b[2], b[3]) < min_side:
                    ctx.stats[f"small_box:{c}"] += 1
                    continue
                boxes.append([float(t) for t in b])
                box_labels.append(c)
        dst = derived / f"{stem}.png"
        _write_png_if_changed(dst, lm)
        for c in kept:
            ctx.stats[f"class:{c}"] += 1
        yield ctx.record(path, rel, "train", labels=kept, mask=str(dst), mask_values={str(value[c]): c for c in kept},
                         mask_labels=kept, boxes=boxes, box_labels=box_labels, count=len(boxes), size=[w, h],
                         group_override=groups[rel], image_id=stem)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"idrid: adapter_args.mode must be one of {MODES}, not {mode!r}")
    check_layout(ctx.raw)                        # before anything else is listed or opened
    if not ctx.usable("train"):                  # every file on disk is official train (folder names checked above)
        return
    seg = list_images(ctx.raw, SEG_IMAGES, SEG_NAME)
    grad = list_images(ctx.raw, GRAD_IMAGES, GRAD_NAME)
    paths = {p.relative_to(ctx.raw).as_posix(): p for p in (*seg.values(), *grad.values())}
    near = near_dup_groups(paths, float(a.get("near_dup_max_dist", 0.18)), ctx.raw / "_derived" / "near_dup_groups.json")
    links, _ = same_eye_links(paths, a.get("same_eye"), ctx.raw / "_derived" / "same_eye_links.json")
    groups = merge_groups(near, links)
    sizes = Counter(groups.values())
    ctx.stats["groups_both_parts"] += len(sizes)
    ctx.stats["images_in_shared_groups"] += sum(k for k in sizes.values() if k > 1)
    ctx.stats["same_eye_links"] += len(links)
    ctx.stats["same_eye_links_beyond_long_hash"] += sum(1 for s in links if near[s[0]] != near[s[1]])
    if mode == "segmentation":
        yield from _segmentation_records(ctx, seg, groups)
    else:
        yield from _grading_records(ctx, grad, groups)
