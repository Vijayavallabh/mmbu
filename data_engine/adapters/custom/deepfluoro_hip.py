"""DeepFluoro adapter (registry entry deepfluoro_hip_anatomy; download_group deepfluoro_hip).

Layout (verified 2026-11-27 with h5py on <raw>/ipcai_2020_ds_2x.h5, 659,375,365 bytes, extracted from
ipcai_2020_ds_2x.zip, 659,376,757 bytes, sha256 73fdc407...; the zip's only other member is LICENSE, CC BY-NC 4.0;
fetch_config deepfluoro_hip.extract):
  /land-names/land-00 .. land-13, num-lands  the 14 landmark names (FH-l, FH-r, GSN-l, ..., ASIS-r); not read
  /<spec>/projs   (N, 718, 718) float32, gzip, one chunk per image: log-corrected projections ('bone is bright'), values
                  -0.002 .. 2.63; air beyond the body edge is ~0 (up to 33% of an image)
  /<spec>/segs    (N, 718, 718) uint8, values 0-6 only (0 = background)
  /<spec>/lands   (N, 2, 14) float32 landmark positions; not read (no point task)
  <spec> = '01'-'06' with N = 111, 104, 24, 48, 55, 24: the paper's 366 verified images. Any other top-level group or
  specimen member, or another image count (adapter_args.specimens), raises before an image is read.
There is no official split (the paper's leave-one-specimen-out cross-validation) and so no test material: every image is
official 'train', decided (ctx.usable) before the file is opened.

Labels (segs values; README Annotations): 1 Left Hemipelvis, 2 Right Hemipelvis, 3 Vertebrae, 4 Upper Sacrum, 5 Left
Femur, 6 Right Femur. Checked on the label centroids of all 366 images: Vertebrae lies above Upper Sacrum (360 of 360
images with both) and Upper Sacrum above the femurs (365 of 365); each femur lies nearer its own side's hemipelvis
(left 244 of 244, right 222 of 222); and the Left Hemipelvis lies right of the Right Hemipelvis in all 342 images with
both, so every image shows the patient's left on the viewer's right (no image is mirrored relative to another; labels
are kept as given and never mirrored). Overlapping bones: each pixel carries one label (the femoral head is drawn over
the acetabulum), so a bone's visible area can be split into pieces.

Rendering: each projection is windowed linearly between its window_pct percentiles (1st and 99th, over all pixels) to an
8-bit grey PNG at the native 718 x 718, bone bright as question.context says (no inverted copy: the context sentence
states that bone appears bright). Images go to <raw>/_derived/images/<spec>_<idx>.png, label maps to
<raw>/_derived/masks/<entry id>/<spec>_<idx>.png (atomic writes, rewritten on every run).

Cleaning and records: per class, 8-connected pieces under fragment_min_area px are erased (projection speckle: 1,136 of
the 1,535 non-largest pieces in the release are under 50 px, 617 of them Upper Sacrum; only 209 are >= 200 px), then a
class with fewer than min_area px left is erased (the registry's presence threshold). One record per image: labels =
mask_labels = the classes left; one box per class over all its remaining pixels (a bone is one object even when other
bones split its visible area), never for mask_only_labels (Vertebrae: one or more vertebrae with their processes in one
class). The box set is complete for every boxable class, so detection_ok stays true. Records carry 'specimen' and
'index' (the image's position in its specimen group).

Groups and holdout: the group is the specimen; relpaths are '<hdf5>#<spec>/<idx>' and adapter_args.group_from must
give the specimen (else AdapterError). Core's group-hash slice holds out no specimen at the default holdout_frac 0.08
(the six hashes sha1('deepfluoro_hip::<spec>') are 0.204 (01), 0.696 (03), 0.733 (02), 0.738 (04), 0.918 (06) and 0.943
(05)), so a whole-specimen holdout replaces it: specimens are taken in that hash order and the first holdout_specimens
of them are held out whose share of the images is at most holdout_max_share and whose own records hold at least
holdout_min_per_class records of every native, while the specimens left for training keep at least as many. Specimen
01 holds 30% of the images (above the 0.15 share), so specimen 03 (24 images, 6.6%) is held out. holdout_frac is
refused, so the two rules cannot be confused; holdout_specimens 0 trains on every specimen.
"""
from __future__ import annotations

import hashlib
import os
from collections import Counter
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import EIGHT
from data_engine.guard import assert_not_quarantined

NAME = "deepfluoro_hip"
SPEC_MEMBERS = {"lands", "projs", "segs"}
LAND_NAMES = "land-names"


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    tmp.replace(path)


def check_layout(f, expected: dict[str, int]) -> None:
    """Raise unless the file holds exactly 'land-names' plus the expected specimen groups, each with lands / projs /
    segs of the expected image count and matching image shapes (nothing but metadata is read)."""
    top = set(f.keys())
    if top != set(expected) | {LAND_NAMES}:
        raise AdapterError(f"{NAME}: HDF5 groups {sorted(top)}, expected {sorted(expected)} + {LAND_NAMES!r}")
    for spec, n in expected.items():
        g = f[spec]
        if set(g.keys()) != SPEC_MEMBERS:
            raise AdapterError(f"{NAME}: specimen {spec} holds {sorted(g.keys())}, expected {sorted(SPEC_MEMBERS)}")
        projs, segs = g["projs"], g["segs"]
        if projs.ndim != 3 or projs.shape != segs.shape or projs.shape[0] != n:
            raise AdapterError(f"{NAME}: specimen {spec}: projs {projs.shape}, segs {segs.shape}, expected {n} images")


def window(proj: np.ndarray, pct: tuple[float, float]) -> np.ndarray:
    """8-bit grey image: linear window between the image's pct percentiles (bone bright)."""
    if not np.isfinite(proj).all():
        raise AdapterError(f"{NAME}: non-finite projection values")
    lo, hi = (float(v) for v in np.percentile(proj, pct))
    hi = hi if hi > lo else lo + 1.0
    return (np.clip((proj - lo) / (hi - lo), 0.0, 1.0) * 255).round().astype(np.uint8)


def clean_labels(seg: np.ndarray, values: list[int], fragment_min: int,
                 min_area: int) -> tuple[np.ndarray, int, list[int]]:
    """Label map without the 8-connected pieces of each class under fragment_min px and without the classes left with
    fewer than min_area px; (map, pieces erased, values of the classes erased whole)."""
    out, n_pieces, erased = seg.astype(np.uint8, copy=True), 0, []
    for v in values:
        m = out == v
        if not m.any():
            continue
        lab, _ = ndimage.label(m, structure=EIGHT)
        small = np.nonzero(np.bincount(lab.ravel()) < fragment_min)[0]
        small = small[small > 0]
        if len(small):
            out[np.isin(lab, small)] = 0
            n_pieces += int(len(small))
        if 0 < int((out == v).sum()) < min_area:
            out[out == v] = 0
            erased.append(v)
    return out, n_pieces, erased


def union_box(m: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def specimen_order(key: str, specimens) -> list[str]:
    """Specimens in core's group-hash order: sha1('<key>::<spec>'), the quantity behind Context.assign."""
    return sorted(specimens, key=lambda s: (int(hashlib.sha1(f"{key}::{s}".encode()).hexdigest()[:8], 16), s))


def holdout_specimens(counts: dict[str, Counter], images: dict[str, int], natives: list[str], key: str, n: int,
                      max_share: float, min_per_class: int) -> list[str]:
    """The first n specimens in hash order with at most max_share of the images whose own records hold >= min_per_class
    records of every native while the specimens left for training keep >= min_per_class of every native. Fewer than n
    such specimens raise."""
    if n <= 0:
        return []
    total, n_images = sum(counts.values(), Counter()), sum(images.values())
    chosen: list[str] = []
    for s in specimen_order(key, counts):
        rest = total - sum((counts[c] for c in [*chosen, s]), Counter())
        if images[s] <= max_share * n_images and \
                all(counts[s][lab] >= min_per_class and rest[lab] >= min_per_class for lab in natives):
            chosen.append(s)
            if len(chosen) == n:
                return chosen
    per = {s: (images[s], {lab: counts[s][lab] for lab in natives}) for s in specimen_order(key, counts)}
    raise AdapterError(f"{NAME}: only {len(chosen)} of {n} specimens qualify for the holdout (share <= {max_share}, "
                       f">= {min_per_class} records of every class on both sides): {per}")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    if "holdout_frac" in a:
        raise AdapterError(f"{NAME}: holdout_frac is not used; whole specimens are held out by holdout_specimens, "
                           "holdout_max_share and holdout_min_per_class")
    n_hold = int(a.get("holdout_specimens", -1))
    if n_hold < 0 or (n_hold and not {"holdout_max_share", "holdout_min_per_class"} <= set(a)):
        raise AdapterError(f"{NAME}: adapter_args.holdout_specimens (0 = no holdout) and, above 0, holdout_max_share "
                           "and holdout_min_per_class are required")
    values = {int(k): v for k, v in a["mask_values"].items()}
    natives = sorted(lab["native"] for lab in ctx.entry["labels"])
    if sorted(values.values()) != natives:
        raise AdapterError(f"{NAME}: mask_values {sorted(values.values())} must name exactly the natives {natives}")
    mask_only = set(a.get("mask_only_labels") or [])
    if not mask_only <= set(natives):
        raise AdapterError(f"{NAME}: mask_only_labels {sorted(mask_only - set(natives))} are not natives")
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                  # every image is official train; decided before the file is opened
        return
    expected = {str(k): int(v) for k, v in a["specimens"].items()}
    pct = tuple(float(v) for v in a.get("window_pct", [1, 99]))
    fragment_min, min_area = int(a.get("fragment_min_area", 50)), int(a.get("min_area", 200))
    vals = sorted(values)
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    h5_path = ctx.raw / a["hdf5"]
    assert_not_quarantined(h5_path)
    if not h5_path.is_file():
        raise AdapterError(f"{NAME}: {h5_path} is missing")
    derived = ctx.raw / "_derived"
    records: list[dict] = []
    counts: dict[str, Counter] = {s: Counter() for s in expected}
    with h5py.File(h5_path, "r") as f:
        check_layout(f, expected)
        for spec in expected:
            projs, segs = f[spec]["projs"], f[spec]["segs"]
            for i in range(projs.shape[0]):
                rel = f"{a['hdf5']}#{spec}/{i:03d}"
                if ctx.group(rel) != spec:
                    raise AdapterError(f"{NAME}: adapter_args.group_from must give the specimen {spec!r}, "
                                       f"not {ctx.group(rel)!r}")
                seg = segs[i]
                stray = set(np.unique(seg).tolist()) - set(vals) - {0}
                if stray:
                    raise AdapterError(f"{NAME}: {rel} holds label values {sorted(stray)} outside mask_values")
                lm, n_pieces, erased = clean_labels(seg, vals, fragment_min, min_area)
                ctx.stats["fragments_erased"] += n_pieces
                for v in erased:
                    ctx.stats[f"class_erased_below_min_area:{values[v]}"] += 1
                present = [v for v in vals if (lm == v).any()]
                if not present:
                    ctx.stats["skip:no_label_left"] += 1
                    continue
                img8 = window(projs[i], pct)
                stem = f"{spec}_{i:03d}"
                ipath, mpath = derived / "images" / f"{stem}.png", derived / "masks" / ctx.entry["id"] / f"{stem}.png"
                _write_png(img8, ipath)
                _write_png(lm, mpath)
                labels = sorted(values[v] for v in present)
                boxed = [v for v in present if values[v] not in mask_only]
                counts[spec].update(labels)
                records.append(ctx.record(
                    ipath, rel, "train", labels=labels, boxes=[union_box(lm == v) for v in boxed],
                    box_labels=[values[v] for v in boxed], mask=str(mpath),
                    mask_values={str(v): values[v] for v in present}, mask_labels=labels, count=None,
                    size=[int(lm.shape[1]), int(lm.shape[0])], group_override=spec, specimen=spec, index=i,
                    detection_ok=True))
    images = Counter(r["specimen"] for r in records)
    held = set(holdout_specimens(counts, {s: images[s] for s in expected}, natives, key, n_hold,
                                 float(a.get("holdout_max_share", 0)), int(a.get("holdout_min_per_class", 0))))
    for r in records:
        r["split"] = "holdout" if r["specimen"] in held else "train"
        ctx.stats[f"images:{r['split']}:{r['specimen']}"] += 1
    for s in sorted(held):
        ctx.stats[f"holdout_specimen:{s}"] = 1
    yield from records
