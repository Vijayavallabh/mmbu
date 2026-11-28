"""Shared slicer for multi-structure label-map volumes (custom adapters word, imagetaad and topcow).

A case = one image volume + one label map on the same grid (shape and affine must agree; else the case is skipped and
counted). Both are reoriented to RAS (nibabel as_closest_canonical) and axial slices are shown in radiological convention
(generic._display: anterior up, patient right on the viewer's left; never flipped left-right). Pixels are resampled to
square (bilinear image, nearest-neighbour labels).

Per slice, in order:
  1. optional crop (canonical voxel box x0:x1, y0:y1; slices outside z0..z1 are never candidates);
  2. labels outside `values` are zeroed; 8-connected pieces of a class smaller than its present threshold
     (min_px[class], default min_px_default) are erased, so every outlined class is visible;
  3. boxes per class rule:  union        one box over all pixels of the class (>= box_min_area px, else none);
                            instances:k  up to k boxes (paired organs held in one class): the k largest pieces are the
                                         instances, every other piece joins the nearest instance (centroid distance);
                                         an instance under box_min_area px leaves the class unboxed on that slice;
                            components   one box per piece (separate objects, e.g. tears); a piece under box_min_area
                                         px leaves the class unboxed on that slice;
                            mask         never boxed (many separate pieces, e.g. bone, bowel loops).
     A class left unboxed by a rule stays mask-grounded; detection_ok is false then, or with more than max_boxes boxes;
  4. region vote (regions: {class: body part}; default_region for classes not listed, None = no vote): the record's
     body_part is the region shared by the most present classes (ties: larger total area, then name) and labels[0] is
     the largest class of that region, so build.metadata reads that region's per_class_overrides; require_region drops
     slices without any voting class.
Slice choice per case:
  even       up to max_slices slices evenly spaced over the candidate slices (all labelled classes together >=
             min_area px), as generic nifti_seg;
  per_class  per class present in the case (>= its present threshold on a slice): its largest cross-section plus up to
             per_class_slices more, evenly spaced over its slices; the union is capped at max_slices, filled with every
             class's largest section first (rarest classes first: fewest slices), then the extra picks rarest first.
msv_ok = the slice is some class's largest cross-section (per_class) or the case's middle candidate (even).
Windows: CT, one [center, width] per slice from a generator seeded by (seed key, case, slice index); MRI, one percentile
window per volume (lo/hi percentiles drawn once per case over voxels above the volume minimum).
Lateral check (lateral_pairs [[right class, left class], ...] present in a case): in RAS voxel coordinates the right
structure's mean x index must exceed the left structure's (axis 0 grows toward the patient's right); a case that fails
any pair is skipped whole (stats skip:laterality, lateral_fail:<pair>).
Label bands (label_band_mm {class value: mm}, label_band_groups): see apply_label_bands; applied after the lateral check
and before slice choice, so slices below a band never count that class.
Header turn (job rotate_180, opt-in, default off): right after reorientation both volumes are turned 180 degrees about the
long axis (RAS axes 0 and 1 reversed), for a case whose header was written as if supine although the patient lay prone
(btcv_cervix); every later step (lateral check, crop, slices) works on the turned volumes.
"""
from __future__ import annotations

import itertools
import os
import random
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.adapters.generic import _display, _square_pixels
from data_engine.adapters.masks import EIGHT

MAX_WORKERS = 8                       # the node is shared


def erase_small(lab2d: np.ndarray, min_px: dict[int, int], default: int) -> np.ndarray:
    from scipy import ndimage
    out = lab2d.copy()
    for v in np.unique(out):
        if v == 0:
            continue
        t = int(min_px.get(int(v), default))
        if t <= 1:
            continue
        cc, n = ndimage.label(out == v, structure=EIGHT)
        sizes = np.bincount(cc.ravel())
        small = np.nonzero(sizes < t)[0]
        small = small[small > 0]
        if len(small):
            out[np.isin(cc, small)] = 0
    return out


def _bbox(m: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def class_boxes(mask: np.ndarray, rule: str, min_area: int) -> tuple[list[list[float]], str]:
    """Boxes of one class on one slice under its rule; (boxes, 'ok' | 'mask' | 'small')."""
    from scipy import ndimage
    if rule == "mask":
        return [], "mask"
    if rule == "union":
        return ([_bbox(mask)], "ok") if int(mask.sum()) >= min_area else ([], "small")
    cc, n = ndimage.label(mask, structure=EIGHT)
    sizes = np.bincount(cc.ravel())[1:]
    if rule == "components":
        if (sizes < min_area).any():
            return [], "small"
        return [_bbox(cc == i + 1) for i in range(n)], "ok"
    if rule.startswith("instances:"):
        k = int(rule.split(":")[1])
        order = sorted(range(n), key=lambda i: (-int(sizes[i]), i))
        heads = order[:k]
        cents = ndimage.center_of_mass(mask, cc, [i + 1 for i in range(n)])
        groups = {h: [h] for h in heads}
        for i in order[k:]:
            near = min(heads, key=lambda h: (cents[i][0] - cents[h][0]) ** 2 + (cents[i][1] - cents[h][1]) ** 2)
            groups[near].append(i)
        out = []
        for h in heads:
            m = np.isin(cc, [i + 1 for i in groups[h]])
            if int(m.sum()) < min_area:
                return [], "small"
            out.append(_bbox(m))
        return sorted(out, key=lambda b: (b[0], b[1])), "ok"
    raise ValueError(f"unknown box rule {rule!r}")


def slice_region(px: dict[str, int], regions: dict[str, str | None], default: str | None) -> tuple[str | None, str | None]:
    """(body part, lead class) of a slice from its visible pixels per class (see module docstring)."""
    votes: dict[str, list[int]] = {}
    for name, a in px.items():
        r = regions.get(name, default)
        if r:
            votes.setdefault(r, []).append(a)
    if not votes:
        return None, None
    body = max(votes, key=lambda r: (len(votes[r]), sum(votes[r]), r))
    lead = max((n for n in px if regions.get(n, default) == body), key=lambda n: (px[n], n))
    return body, lead


def even_picks(cands: list[int], k: int) -> list[int]:
    if len(cands) <= k:
        return list(cands)
    return [cands[round(j * (len(cands) - 1) / (k - 1))] for j in range(k)] if k > 1 else [cands[len(cands) // 2]]


def per_class_picks(area: dict[int, np.ndarray], cands: set[int], per_class: int, max_slices: int) -> tuple[list[int], set[int]]:
    """(sorted chosen slices, slices that are some class's largest section). area[v][z] = present px of class v."""
    firsts, extras = [], []
    for v in sorted(area, key=lambda v: (int((area[v] > 0).sum()), v)):          # rarest class first
        zs = [z for z in np.nonzero(area[v] > 0)[0].tolist() if z in cands]
        if not zs:
            continue
        best = max(zs, key=lambda z: (int(area[v][z]), -z))
        firsts.append(best)
        rest = [z for z in zs if z != best]
        extras.append(even_picks(rest, per_class) if per_class > 0 else [])
    chosen: list[int] = []
    for z in firsts + [z for ex in extras for z in ex]:
        if len(chosen) >= max_slices:
            break
        if z not in chosen:
            chosen.append(z)
    return sorted(chosen), set(firsts) & set(chosen)


def lateral_failures(lab: np.ndarray, pairs: list[tuple[int, int]]) -> list[str]:
    bad = []
    xs = np.arange(lab.shape[0], dtype=np.float64)
    for rv, lv in pairs:
        cnt_r = (lab == rv).sum(axis=(1, 2))
        cnt_l = (lab == lv).sum(axis=(1, 2))
        if cnt_r.sum() == 0 or cnt_l.sum() == 0:
            continue
        if float((xs * cnt_r).sum() / cnt_r.sum()) <= float((xs * cnt_l).sum() / cnt_l.sum()):
            bad.append(f"{rv}/{lv}")
    return bad


def slice_counts(lab: np.ndarray) -> np.ndarray:
    """[z, value] pixel counts of a non-negative integer label volume (x, y, z), one bincount per axial slice."""
    nv = int(lab.max(initial=0)) + 1
    return np.stack([np.bincount(np.ascontiguousarray(lab[:, :, z]).ravel(), minlength=nv)[:nv]
                     for z in range(lab.shape[2])]) if lab.shape[2] else np.zeros((0, nv), np.int64)


def apply_label_bands(lab: np.ndarray, band_mm: dict[int, float], groups: list[list[int]], dz: float,
                      stats: Counter) -> np.ndarray:
    """Label-band rule (structures contoured beyond their name by a planning convention, e.g. femoral 'heads' drawn
    down to the proximal shaft): a class keeps its voxels only on slices within band_mm below the superior extent of its
    largest 3D piece (RAS axis 2 grows superiorly); the classes of one group share the highest of their limits, so they
    are labelled down to the same slice. Voxels below the limit are cleared (unlabelled, never outlined or boxed)."""
    from scipy import ndimage
    limits = {}
    for v, mm in band_mm.items():
        m = lab == v
        if not m.any():
            continue
        cc, n = ndimage.label(m)
        big = int(np.argmax(np.bincount(cc.ravel())[1:])) + 1
        top = int(np.nonzero((cc == big).any(axis=(0, 1)))[0].max())
        limits[v] = top - int(round(float(mm) / dz))
    for g in groups:
        have = [v for v in g if v in limits]
        if have:
            shared = max(limits[v] for v in have)
            for v in have:
                limits[v] = shared
    if not limits:
        return lab
    out = lab.copy()
    for v, lim in limits.items():
        if lim > 0:
            below = out[:, :, :lim]
            stats[f"band_voxels_cleared:{v}"] += int((below == v).sum())
            below[below == v] = 0
    return out


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


def slice_case(job: dict) -> tuple[list[dict], dict]:
    """Worker: one case -> [record fields + image/mask paths], stats. job: image, label, case, out_dir, seed, params,
    optional crop {x0, x1, y0, y1, z0, z1} in RAS voxel indices."""
    import nibabel as nib
    p = job["params"]
    stats: Counter = Counter()
    vol = nib.as_closest_canonical(nib.load(job["image"]))
    seg = nib.as_closest_canonical(nib.load(job["label"]))
    if vol.shape[:3] != seg.shape[:3] or len(vol.shape) != 3 or not np.allclose(vol.affine, seg.affine, atol=1e-3):
        stats["skip:shape_or_affine_mismatch"] += 1
        return [], dict(stats)
    data = np.asanyarray(vol.dataobj)
    lab = np.asanyarray(seg.dataobj)
    if job.get("rotate_180"):                                      # prone scan with a supine header (module docstring)
        data, lab = data[::-1, ::-1, :], lab[::-1, ::-1, :]
    if lab.dtype.kind == "f" and not np.array_equal(lab, np.round(lab)):
        stats["skip:non_integer_labels"] += 1
        return [], dict(stats)
    lab = lab.astype(np.int16, copy=False)
    values = {int(k): v for k, v in p["values"].items()}
    if int(lab.min()) < 0:
        raise ValueError(f"{job['case']}: negative label values")
    counts = slice_counts(lab)                                     # [z, value] pixels per axial slice
    extra = set(np.nonzero(counts.sum(axis=0))[0].tolist()) - set(values) - {0}
    if extra:
        raise ValueError(f"{job['case']}: label values {sorted(extra)} not in mask_values")
    offset = float(p.get("hu_offset", 0.0))                       # stored value + offset = HU (e.g. -1024)
    if p["intensity"] == "ct" and float(data.min()) + offset > -500:
        stats["skip:no_air_not_hu"] += 1
        return [], dict(stats)
    fails = lateral_failures(lab, [(int(r), int(l)) for r, l in p.get("lateral_pairs") or []])
    if fails:
        stats["skip:laterality"] += 1
        stats.update(f"lateral_fail:{f}" for f in fails)
        return [], dict(stats)
    zooms = [float(z) for z in vol.header.get_zooms()[:3]]
    if p.get("label_band_mm"):
        lab = apply_label_bands(lab, {int(k): float(v) for k, v in p["label_band_mm"].items()},
                                [[int(v) for v in g] for g in p.get("label_band_groups") or []], zooms[2], stats)
    crop = job.get("crop")
    if crop:
        x0, x1, y0, y1 = crop["x0"], crop["x1"], crop["y0"], crop["y1"]
        z_ok = set(range(max(0, crop["z0"]), min(lab.shape[2], crop["z1"] + 1)))
    else:
        x0, x1, y0, y1 = 0, lab.shape[0], 0, lab.shape[1]
        z_ok = set(range(lab.shape[2]))
    if crop or p.get("label_band_mm"):
        counts = slice_counts(lab[x0:x1, y0:y1, :])
    min_px = {int(k): int(v) for k, v in (p.get("min_px") or {}).items()}
    default_px = int(p.get("min_px_default", 20))
    area = {v: counts[:, v] for v in values if v < counts.shape[1] and counts[:, v].any()}
    area = {v: np.where(a >= min_px.get(v, default_px), a, 0) for v, a in area.items()}
    fg = counts[:, 1:].sum(axis=1)
    cands = sorted(z for z in z_ok if fg[z] >= int(p.get("min_area", 30)))
    if p.get("superior_limit_values"):
        lim = np.isin(lab, np.array(p["superior_limit_values"], dtype=np.int16)).any(axis=(0, 1)).nonzero()[0]
        if len(lim):
            stats["slices_above_limit_dropped"] += sum(1 for z in cands if z > int(lim.max()))
            cands = [z for z in cands if z <= int(lim.max())]
    if p["select"] == "per_class":
        picks, firsts = per_class_picks(area, set(cands), int(p.get("per_class_slices", 2)), int(p["max_slices"]))
    else:
        picks = even_picks(cands, int(p["max_slices"]))
        firsts = {picks[len(picks) // 2]} if picks else set()
    rng_v = random.Random(f"{job['seed']}::volume")
    if p["intensity"] != "ct":
        vmin = float(data.min())
        sample = data[x0:x1, y0:y1][data[x0:x1, y0:y1] > vmin][::7].astype(np.float32)
        lo = float(np.percentile(sample, rng_v.uniform(*p["mri_percentiles"][0])))
        hi = float(np.percentile(sample, rng_v.uniform(*p["mri_percentiles"][1])))
        hi = hi if hi > lo else lo + 1.0
    rules = p["box_rules"]
    regions = p.get("regions") or {}
    out = []
    out_dir = Path(job["out_dir"])
    for z in picks:
        img2d = _display(np.asarray(data[x0:x1, y0:y1, z], dtype=np.float32) + np.float32(offset))
        lab2d = _display(np.asarray(lab[x0:x1, y0:y1, z], dtype=np.int32))
        if p["intensity"] == "ct":
            c, w = random.Random(f"{job['seed']}::{z}").choice(p["ct_windows"])
            wlo, whi = c - w / 2.0, c + w / 2.0
            window = [float(c), float(w)]
        else:
            wlo, whi, window = lo, hi, [round(lo, 3), round(hi, 3)]
        img8 = (np.clip((img2d - wlo) / (whi - wlo), 0, 1) * 255).round().astype(np.uint8)
        img8, lab2d = _square_pixels(np.ascontiguousarray(img8), np.ascontiguousarray(lab2d),
                                     row_sp=zooms[1], col_sp=zooms[0])
        lab2d = np.where(np.isin(lab2d, list(values)), lab2d, 0).astype(np.int32)
        lab2d = erase_small(lab2d, min_px, default_px)
        present = [int(v) for v in np.unique(lab2d) if v]
        if not present:
            stats["skip:empty_slice"] += 1
            continue
        px = {values[v]: int((lab2d == v).sum()) for v in present}
        body, lead = slice_region(px, regions, p.get("default_region"))
        if p.get("require_region") and body is None:
            stats["skip:no_region_class"] += 1
            continue
        boxes, box_labels, complete = [], [], True
        for v in present:
            name = values[v]
            bs, status = class_boxes(lab2d == v, rules.get(name, "union"), int(p.get("box_min_area", 16)))
            if status == "small":
                complete = False
                stats[f"unboxed_small:{name}"] += 1
            boxes += bs
            box_labels += [name] * len(bs)
        names = sorted(px)
        labels = ([lead] + [n for n in names if n != lead]) if lead else names
        stem = f"{job['case']}_axi{z:04d}"
        ipath, mpath = out_dir / job["case"] / f"{stem}.png", out_dir / job["case"] / f"{stem}_mask.png"
        _write_png(img8, ipath)
        _write_png(lab2d.astype(np.uint8 if lab2d.max() <= 255 else np.uint16), mpath)
        out.append({"image": str(ipath), "mask": str(mpath), "z": int(z),
                    "mask_values": {str(v): values[v] for v in present}, "mask_labels": names, "labels": labels,
                    "boxes": boxes, "box_labels": box_labels, "count": None,
                    "size": [int(lab2d.shape[1]), int(lab2d.shape[0])],
                    "detection_ok": bool(complete and boxes and len(boxes) <= int(p.get("max_boxes", 10))),
                    "msv_ok": z in firsts, "body_part": body, "window": window,
                    "pixel_mm": round(min(zooms[0], zooms[1]), 4), "slice_mm": round(zooms[2], 4)})
    stats["cases_sliced"] += 1
    return out, dict(stats)


def run_jobs(jobs: list[dict], workers: int, fn=None):
    """(job, fn(job)) in job order (fn defaults to slice_case; a module-level function so that it pickles); at most
    2 x workers jobs in flight; pending ones cancelled on early exit."""
    fn = fn or slice_case
    workers = max(1, min(int(workers), MAX_WORKERS))
    if workers <= 1:
        for job in jobs:
            yield job, fn(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(fn, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(fn, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
