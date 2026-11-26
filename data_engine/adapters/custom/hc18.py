"""HC18 adapter (registry entry hc18_fetal_head; download_group hc18).

Layout (verified 2026-11-26 on Zenodo 1327317 training_set.zip and training_set_pixel_size_and_HC.csv, md5 as registered):
  <raw>/training_set/<N>_HC.png, <N>_<k>HC.png     999 images, 8-bit L; 975 are 800 x 540, the others 782-800 x 540-544
  <raw>/training_set/<stem>_Annotation.png         one per image, same size, values 0/255: the sonographer's ellipse drawn
                                                   as a ring (one 8-connected component of 1,116-4,524 px)
  <raw>/_downloads/training_set_pixel_size_and_HC.csv   'filename,pixel size(mm),head circumference (mm)', CRLF, one row
                                                   per image (999)
  N = 000-805 is the echographic examination: 806 examinations, 642 with one image, 141 with two, 17 with three and 6 with
  four; k = 2-4 numbers the further images of one examination (challenge page). The official test set (test_set.zip,
  test_set_pixel_size.csv; 335 images) is in separate files that were never fetched; the archive holds no other member.
  Any other file in training_set/, an image without exactly one annotation (or the reverse), a size mismatch or an image
  without a CSV row raises.

Mask (label 'HC', the registry native; target 'fetal head'): the region inside the head-circumference ellipse. A direct
least-squares conic fit (Halir and Flusser 1998, the numerically stable form of Fitzgibbon's ellipse fit) to the ring's
pixel coordinates gives the ellipse; the mask is every pixel inside it plus the ring itself. Measured 2026-11-26 on all
999 images: on the 995 closed rings this equals the hole-filled ring exactly (IoU 1.0000 for every image), and the
fitted perimeter (Ramanujan) times the CSV pixel size reproduces the CSV head circumference within 0.024% (median 0.000%).
Four rings run off the frame (186, 346, 628_2 and 787: the head is cut by the image border), where hole filling finds no
interior but the fit still holds (their masks cover 44-48% of the frame). Guards (raise): a ring of more than one
component, a fitted circumference more than max_hc_rel_error (0.001) off the CSV value (measured: 948 images within
0.01%, the other 51 within 0.024%), a mask outside 1-90% of the frame (measured 3.7-58%; the smallest are first-trimester
heads), or a mask of more than one component.
The 0/1 label map is written once to <raw>/_derived/masks_ellipse_v1/<stem>.png (atomic rename; existing files are
reused, so a change of the mask rule must change the folder name).

Records: one per image: mask + mask_values {1: 'HC'} + mask_labels, one box (the mask's extent) + box_labels, size, and
examination, pixel_size_mm and hc_mm from the file name and the CSV (the CSV values are cross-checks, not labels).
Splits: official training split only (split.use [train]); there is no official validation split.
Groups: the examination number N; core's holdout hash keyed by the download group 'hc18' holds out whole examinations.
Near-duplicate check (2026-11-26, 1023-bit long hash over all 999 images): no two images of different examinations are
closer than 0.2815 (the closest six pairs, inspected, show different fetuses), while 9 of the 228 same-examination pairs
are within 0.1, so the examination grouping already holds every near-duplicate and no hash grouping is added.
"""
from __future__ import annotations

import csv
import os
import re
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import EIGHT, components
from data_engine.guard import assert_not_quarantined

IMAGE = re.compile(r"^(?P<n>\d{3})_(?P<k>[2-9]?)HC\.png$")
ANNOTATION = re.compile(r"^(?P<stem>\d{3}_[2-9]?HC)_Annotation\.png$")
DERIVED = "_derived/masks_ellipse_v1"


def fit_conic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ellipse fit (Halir and Flusser 1998): conic coefficients (A, B, C, D, E, F) of A x^2 + B xy + C y^2 + D x + E y + F
    = 0 for points (x, y). The points are centred first for conditioning, and the result is mapped back."""
    mx, my = float(x.mean()), float(y.mean())
    u, v = x - mx, y - my
    d1 = np.vstack([u * u, u * v, v * v]).T
    d2 = np.vstack([u, v, np.ones_like(u)]).T
    s1, s2, s3 = d1.T @ d1, d1.T @ d2, d2.T @ d2
    t = -np.linalg.solve(s3, s2.T)
    m = s1 + s2 @ t
    m = np.array([m[2] / 2.0, -m[1], m[0] / 2.0])         # inv(C1) @ m for the ellipse constraint 4AC - B^2 = 1
    _, vec = np.linalg.eig(m)
    ok = np.nonzero(4 * vec[0] * vec[2] - vec[1] ** 2 > 0)[0]
    if len(ok) != 1:
        raise AdapterError("hc18: the ring does not fit an ellipse")
    a, b, c = vec[:, ok[0]].real
    d, e, f = t @ np.array([a, b, c])
    return np.array([a, b, c, d - 2 * a * mx - b * my, e - 2 * c * my - b * mx,
                     f + a * mx * mx + b * mx * my + c * my * my - d * mx - e * my])


def conic_axes(q: np.ndarray) -> tuple[float, float, float, float]:
    """(centre x, centre y, semi-major, semi-minor) of an ellipse conic."""
    a, b, c, d, e, f = q
    den = b * b - 4 * a * c
    if den >= 0:
        raise AdapterError("hc18: the fitted conic is not an ellipse")
    cx, cy = (2 * c * d - b * e) / den, (2 * a * e - b * d) / den
    root = np.sqrt((a - c) ** 2 + b * b)
    num = 2 * (a * e * e + c * d * d - b * d * e + den * f)
    r1, r2 = -np.sqrt(num * (a + c + root)) / den, -np.sqrt(num * (a + c - root)) / den
    return float(cx), float(cy), float(max(r1, r2)), float(min(r1, r2))


def ellipse_perimeter(a: float, b: float) -> float:
    """Ramanujan's approximation."""
    return float(np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b))))


def head_mask(ring: np.ndarray) -> tuple[np.ndarray, float]:
    """(bool mask = inside the fitted ellipse or on the ring, fitted perimeter in pixels) for a 2-D bool ring image."""
    ys, xs = np.nonzero(ring)
    q = fit_conic(xs.astype(np.float64), ys.astype(np.float64))
    cx, cy, a, b = conic_axes(q)
    h, w = ring.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    value = q[0] * xx * xx + q[1] * xx * yy + q[2] * yy * yy + q[3] * xx + q[4] * yy + q[5]
    centre = q[0] * cx * cx + q[1] * cx * cy + q[2] * cy * cy + q[3] * cx + q[4] * cy + q[5]
    return (np.sign(value) == np.sign(centre)) | ring, ellipse_perimeter(a, b)


def read_table(path: Path) -> dict[str, tuple[float, float]]:
    """{filename: (pixel size mm, head circumference mm)}."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out = {r["filename"].strip(): (float(r["pixel size(mm)"]), float(r["head circumference (mm)"])) for r in rows}
    if len(out) != len(rows):
        raise AdapterError(f"hc18: repeated file names in {path.name}")
    return out


def _atomic_png(arr: np.ndarray, dst: Path) -> None:
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp, format="PNG")
    tmp.replace(dst)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a.get("root", "training_set")
    native = a.get("label", "HC")
    if native not in {lab["native"] for lab in ctx.entry["labels"]}:
        raise AdapterError(f"hc18: label {native!r} is not a registry native")
    table = read_table(ctx.raw / a.get("table", "_downloads/training_set_pixel_size_and_HC.csv"))
    max_err = float(a.get("max_hc_rel_error", 0.001))
    images, annotations = {}, set()
    for p in root.iterdir():
        if IMAGE.match(p.name):
            images[p.stem] = p
        elif ANNOTATION.match(p.name):
            annotations.add(ANNOTATION.match(p.name)["stem"])
        else:
            raise AdapterError(f"hc18: unexpected file {p}")
    if annotations != set(images):
        raise AdapterError(f"hc18: {len(set(images) - annotations)} images without and {len(annotations - set(images))} "
                           "annotations without a partner")
    if set(table) != {p.name for p in images.values()}:
        raise AdapterError("hc18: the CSV rows differ from the training images")
    expected = a.get("expected_counts") or {}
    exams = {IMAGE.match(p.name)["n"] for p in images.values()}
    if expected.get("train_images") not in (None, len(images)) or expected.get("examinations") not in (None, len(exams)):
        raise AdapterError(f"hc18: {len(images)} images in {len(exams)} examinations, expected {expected}")
    derived = ctx.raw / DERIVED
    derived.mkdir(parents=True, exist_ok=True)
    for stem in sorted(images):
        img = images[stem]
        rel = img.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel)
        if not ctx.usable(split):
            continue
        with Image.open(img) as im:
            size = im.size
        ring = np.asarray(Image.open(root / f"{stem}_Annotation.png").convert("L")) > 127
        if (ring.shape[1], ring.shape[0]) != size:
            raise AdapterError(f"hc18: {stem} image and annotation sizes differ")
        if ndimage.label(ring, structure=EIGHT)[1] != 1:
            raise AdapterError(f"hc18: the annotation of {stem} is not one ring")
        mask, perimeter = head_mask(ring)
        px, hc = table[img.name]
        err = abs(perimeter * px - hc) / hc
        if err > max_err:
            raise AdapterError(f"hc18: {stem}: fitted circumference {perimeter * px:.2f} mm vs CSV {hc} mm")
        frac = float(mask.mean())
        if not 0.01 <= frac <= 0.9:
            raise AdapterError(f"hc18: {stem}: the head mask covers {frac:.1%} of the frame")
        boxes = components(mask.astype(np.uint8), 1)
        if len(boxes) != 1:
            raise AdapterError(f"hc18: {stem}: the head mask has {len(boxes)} components")
        dst = derived / f"{stem}.png"
        if not dst.exists():
            _atomic_png(mask.astype(np.uint8), dst)
        ctx.stats["hc_within_0.01pct" if err <= 1e-4 else "hc_within_0.1pct"] += 1
        if ring[0].any() or ring[-1].any() or ring[:, 0].any() or ring[:, -1].any():
            ctx.stats["ring_touches_frame_border"] += 1
        n = IMAGE.match(img.name)["n"]
        yield ctx.record(img, rel, split, mask=str(dst), mask_values={"1": native}, mask_labels=[native],
                         boxes=[[float(v) for v in boxes[0]]], box_labels=[native], size=[size[0], size[1]],
                         group_override=n, examination=n, pixel_size_mm=px, hc_mm=hc)

