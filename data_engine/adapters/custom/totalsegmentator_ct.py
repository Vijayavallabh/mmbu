"""TotalSegmentator CT v3.0.0 adapter (registry entry totalsegmentator_ct; download_group totalsegmentator_ct).

Layout (verified 2026-10-18): <raw>/Totalsegmentator_dataset_v300/ = meta.csv (';'-separated, UTF-8 BOM; 1,939 rows:
1,830 'train', 109 'test', no 'val') + 1,939 folders sNNNN/ (ids s0000-s2140 with gaps), each with ct.nii.gz (3D int16,
RAS, resampled to 1.5 mm isotropic) and segmentations/<class>.nii.gz: 117 uint8 masks named by the registry natives
(class_map total_v3), on the image's grid and present even when the structure is absent.

Splits (registry split.notes): meta.csv 'split' per image_id, plus a HARD EXCLUSION of every id that was 'test' in
v2.0.1. The v2.0.1 meta.csv was never downloaded. From the v3 meta.csv: the ids below s1430 are exactly 1,228 (= the
v2.0.1 size; 1,163 v3 'train' + 65 v3 'test', matching the registry's v2->v3 transitions), and s1430-s2140 is one
contiguous block of 711 ids (= the ids v3 added; 263 with age < 18, matching the registry note). adapter_args:
  v2_last_id: last id that existed in v2.0.1 (s1429);
  v2_test_ids: the v2.0.1 'test' ids that are v3 'train' (treated as test, never opened);
  v2_test_ids_confirmed: until true, EVERY v2-era id is unusable (split 'unknown'), because its v2.0.1 split is not on
    disk; only v3-new ids are used. Set it to true after checking v2_test_ids against the v2.0.1 meta.csv.
  exclude_ids: further ids treated as test.
The split is decided from meta.csv before any file of a case is opened. Group (split.group_key case_id) = image_id.

Label map per case (masks are cropped to their bounding boxes to keep memory small):
  - every mask must have the image's shape and lie on its voxel grid (displacement <= align_tol x the smallest spacing);
    voxels > 0 are foreground (one sampled mask holds stray values 16).
  - promiscuous masks: a structure covering >= promiscuous_frac of the volume of >= promiscuous_n other structures of
    >= promiscuous_min_voxels each is a broken mask and is dropped for the case (8 of the 667 v3-new train cases: a
    'skull' smeared over ribs, hips, kidneys or sacrum, e.g. s1836 from the pelvis to the head). Pairs in nested_ok and
    contact_ok (fnmatch patterns, either order; structures that meet at anatomical junctions: rib ends and sternum with
    the costal cartilages, caval and pulmonary veins and the aortic root with the heart, arch branches with the aorta) are
    not counted, and neither are fragments below promiscuous_min_voxels (tiny iliac vessel pieces inside small bowel).
  - nested_frac: a structure with >= this fraction of its voxels inside another remaining structure is dropped (both,
    if they are left/right counterparts), unless [smaller, larger] is in nested_ok (anatomical containment such as the
    portal vein in the liver or a renal cyst inside the kidney mask); e.g. an 11-voxel 'liver' inside the brain of a head
    CT, a 'skull' blob inside the sacrum, a 'left kidney cyst' inside the spleen.
  - laterality: if a left/right pair (any native with '_left'/'_right', so ribs pair too) is present on both sides and
    the right centroid is not on the patient's right (+x in RAS), both are dropped for the case.
  - body region: on every axial plane, the majority region of the structures with >= speck_area voxels is taken (count,
    then area); a structure whose region can never share an axial plane with it (incompatible_regions) loses there, and
    one losing on >= conflict_min_slices planes is dropped for the case (e.g. s1444, a knee CT whose 'skull' mask lies
    on the femur's planes and below them).
  - remaining masks are painted largest first (smaller structures keep their overlap); value = 1 + registry index.
  In v3, S1 lies inside 'sacrum' (in 53/54 sampled cases the sacrum reaches into the L5 level) and 'vertebrae_L6' is a
  lumbosacral transitional vertebra between L5 and the sacrum (1/120 sampled cases).
Slices: axial only (registry: 'resliced to axial 2D'), RAS volume shown in radiological convention by
generic._display (anterior up, patient right on the viewer's left), square pixels. Candidate slices have >= min_area
labelled voxels; base slices are evenly spaced over them, one per spacing_mm of candidate extent, clamped to
[min_slices, max_slices]; then up to max_extra coverage slices are added greedily for structures present in the case
(>= cover_area px on some slice) that no chosen slice shows with >= cover_area px, so small or rare structures
(adrenals, L6, renal cysts, first ribs) are sampled. On each slice, components < speck_area px are erased, wrong-side
components < lateral_speck_area px of left/right pairs are erased (amos22._lateral_cleanup), structures whose region can never share
an axial plane with the slice's majority region (adapter_args.incompatible_regions, e.g. head vs pelvis, chest vs lower
limb) are erased as label errors (sampled cases: a 'femur_left' beside the lungs, a 'vertebrae_C3' at kidney level, a
'skull' at knee level), and when the slice shows only structures of one side and no unpaired structure (a single-limb
field of view), all its left/right labels are erased, since the image does not show which side it is; components
>= box_min_area px get a box. Window: drawn per slice from window_sets[region of the slice] (else window_sets['default']), or with bone_prob from
window_sets['bone']; chest slices get lung windows half of the time so the lobar fissures are visible.
Body part (record field body_part): the region of metadata.per_class_overrides shared by the most structures on the
slice (ties -> larger total area; None when no present structure has an override); labels[0] = the largest structure of
that region, so build.metadata reads that region's override; the other labels follow sorted. meta.csv study_type is kept
on the record (field study_type) but not used: mapping it to the vocabulary is not defined in the registry.
Slices are written to <raw>/_derived/slices/. Cases are processed by a process pool (adapter_args.workers) and yielded
in sorted order.
"""
from __future__ import annotations

import csv
import itertools
import math
import random
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from fnmatch import fnmatch
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.amos22 import _erase_specks, _lateral_cleanup
from data_engine.adapters.custom.totalsegmentator_mri import grid_offset
from data_engine.adapters.generic import _display, _mask_record_fields, _square_pixels
from data_engine.guard import assert_not_quarantined

DEFAULT_WINDOWS = {"default": [[40, 400], [50, 350], [60, 300], [40, 350]],
                   "chest": [[-600, 1500], [-550, 1600], [40, 400], [50, 350]],
                   "head": [[40, 80], [40, 120], [40, 400], [50, 350]],
                   "bone": [[400, 1800], [500, 2000]]}


def partner(name: str) -> str | None:
    """'rib_left_3' -> 'rib_right_3', 'kidney_right' -> 'kidney_left'; None without a side token."""
    if "_left" in name:
        return name.replace("_left", "_right")
    if "_right" in name:
        return name.replace("_right", "_left")
    return None


def lateral_pairs(names: list[str]) -> list[tuple[int, int]]:
    """[(index of the right structure, index of its left counterpart), ...] over the class list."""
    pos = {n: i for i, n in enumerate(names)}
    return [(pos[n], pos[partner(n)]) for n in names if "_right" in n and partner(n) in pos]


def _bbox(a: np.ndarray) -> tuple[list[int], list[int]]:
    lo, hi = [], []
    for ax in range(3):
        idx = np.flatnonzero(a.any(axis=tuple(d for d in range(3) if d != ax)))
        lo.append(int(idx[0]))
        hi.append(int(idx[-1]) + 1)
    return lo, hi


def _region(lab2d: np.ndarray, values: dict[int, str], regions: dict) -> tuple[str | None, dict[str, int]]:
    """Majority region of the structures on a slice (ties: larger total area) and pixel counts per present native."""
    px = {values[int(v)]: int(n) for v, n in zip(*np.unique(lab2d[lab2d > 0], return_counts=True))}
    votes: dict[str, list[int]] = {}
    for n, a in px.items():
        if regions.get(n):
            votes.setdefault(regions[n], []).append(a)
    return (max(votes, key=lambda r: (len(votes[r]), sum(votes[r]), r)) if votes else None), px


def _sided(name: str) -> str | None:
    return "left" if "_left" in name else "right" if "_right" in name else None


def _context_cleanup(lab2d: np.ndarray, values: dict[int, str], regions: dict, incompatible: set, stats: Counter):
    """Per displayed slice: (1) erase structures whose region can never share an axial plane with the slice's majority
    region (label errors such as a 'femur_left' beside the lungs or a 'skull' at knee level); (2) erase every left/right
    label when the slice shows structures of one side only and no unpaired structure, since such a field of view (one
    limb) does not show which side of the body it is."""
    body_part, px = _region(lab2d, values, regions)
    inv = {n: v for v, n in values.items()}
    erase = set()
    if body_part:
        for n in px:
            if regions.get(n) and frozenset((regions[n], body_part)) in incompatible:
                erase.add(n)
                stats[f"region_conflict_erased:{n}"] += 1
    rest = [n for n in px if n not in erase]
    sides = {_sided(n) for n in rest} - {None}
    if len(sides) == 1 and all(_sided(n) for n in rest):
        erase |= set(rest)
        stats["one_sided_slices_erased"] += 1
    if erase:
        lab2d = np.where(np.isin(lab2d, [inv[n] for n in erase]), 0, lab2d)
    return lab2d


def _slice_case(job: dict) -> tuple[list[tuple[str, str, int, dict]], dict]:
    """Worker: build the case label map, choose and render axial slices; returns [(image, mask, z, fields)] + stats."""
    import nibabel as nib
    p = job["params"]
    names: list[str] = p["classes"]
    stats: Counter = Counter()
    vol = nib.as_closest_canonical(nib.load(job["image"]))
    data = np.ascontiguousarray(np.asanyarray(vol.dataobj))
    if data.ndim != 3:
        stats["skip:not_3d"] += 1
        return [], dict(stats)
    zooms = [float(z) for z in vol.header.get_zooms()[:3]]
    crops: dict[int, tuple[list[int], list[int], np.ndarray]] = {}
    float_noise = False
    for k, name in enumerate(names):
        f = Path(job["seg_dir"]) / f"{name}.nii.gz"
        if not f.exists():
            stats["missing_mask_file"] += 1
            continue
        m = nib.as_closest_canonical(nib.load(str(f)))
        if m.shape != data.shape:
            stats["skip:mask_shape_mismatch"] += 1
            return [], dict(stats)
        raw = np.asanyarray(m.dataobj)
        a = raw > 0
        if not a.any():                                         # an empty mask has no geometry to check
            continue
        if raw.max() > 1:
            stats["masks_with_values_above_1"] += 1
        off = grid_offset(m.affine, vol.affine, data.shape)
        if off > p["align_tol"] * min(zooms):
            stats["skip:mask_affine_mismatch"] += 1
            return [], dict(stats)
        float_noise |= off > 1e-3
        lo, hi = _bbox(a)
        crops[k] = (lo, hi, np.ascontiguousarray(a[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]))
        del raw, a
    if float_noise:
        stats["cases_mask_affine_float_noise"] += 1
    if not crops:
        stats["skip:no_labelled_voxels"] += 1
        return [], dict(stats)
    ks = sorted(crops)
    size = {k: int(crops[k][2].sum()) for k in ks}
    ov: dict[tuple[int, int], int] = {}
    for i, a in enumerate(ks):
        la, ha, ca = crops[a]
        for b in ks[i + 1:]:
            lb, hb, cb = crops[b]
            lo = [max(la[d], lb[d]) for d in range(3)]
            hi = [min(ha[d], hb[d]) for d in range(3)]
            if any(lo[d] >= hi[d] for d in range(3)):
                continue
            inter = int((ca[tuple(slice(lo[d] - la[d], hi[d] - la[d]) for d in range(3))]
                         & cb[tuple(slice(lo[d] - lb[d], hi[d] - lb[d]) for d in range(3))]).sum())
            if inter:
                ov[(a, b)] = inter
    nested_ok = {tuple(x) for x in p["nested_ok"]}
    contact = {(i, j) for i, a in enumerate(names) for j, b in enumerate(names)
               if any((fnmatch(a, x) and fnmatch(b, y)) or (fnmatch(a, y) and fnmatch(b, x)) for x, y in p["contact_ok"])}
    pairs = lateral_pairs(names)
    partner_of = {r: l for r, l in pairs} | {l: r for r, l in pairs}
    drop: set[int] = set()
    covers = Counter()                                         # broken masks spread over many other structures
    for (a, b), inter in ov.items():
        for x, y in ((a, b), (b, a)):
            if inter >= p["promiscuous_frac"] * size[y] and size[y] >= p["promiscuous_min_voxels"] \
                    and (names[y], names[x]) not in nested_ok and (x, y) not in contact:
                covers[x] += 1
    for x, n in sorted(covers.items()):
        if n >= p["promiscuous_n"]:
            drop.add(x)
            stats[f"dropped_promiscuous:{names[x]}"] += 1
    for (a, b), inter in sorted(ov.items()):
        if a in drop or b in drop or inter < p["nested_frac"] * min(size[a], size[b]):
            continue
        small = a if (size[a], a) < (size[b], b) else b
        big = b if small == a else a
        if (names[small], names[big]) in nested_ok:            # anatomically expected containment
            stats[f"kept_nested:{names[small]}"] += 1
            continue
        hit = {a, b} if partner_of.get(a) == b else {small}
        drop |= hit
        for k in hit:
            stats[f"dropped_nested:{names[k]}"] += 1
    for r, l in pairs:                                         # whole-case laterality: the right side lies at +x
        if r in crops and l in crops and r not in drop and l not in drop and min(size[r], size[l]) >= 50:
            xr = crops[r][2].sum(axis=(1, 2)) @ np.arange(crops[r][0][0], crops[r][1][0]) / size[r]
            xl = crops[l][2].sum(axis=(1, 2)) @ np.arange(crops[l][0][0], crops[l][1][0]) / size[l]
            if xr <= xl:
                drop |= {r, l}
                stats[f"dropped_lateral_swap:{names[r].replace('_right', '')}"] += 1
    if p["incompatible"]:                                      # case level: structures out of their body region
        regions = p["regions"]
        keep = [k for k in ks if k not in drop]
        per_z = np.zeros((len(names), data.shape[2]), np.int64)
        for k in keep:
            lo, hi, c = crops[k]
            per_z[k, lo[2]:hi[2]] = c.sum(axis=(0, 1))
        lose = Counter()
        for z in range(data.shape[2]):
            on = [k for k in keep if per_z[k, z] >= p["speck_area"]]
            votes: dict[str, list[int]] = {}
            for k in on:
                if regions.get(names[k]):
                    votes.setdefault(regions[names[k]], []).append(int(per_z[k, z]))
            if len(votes) < 2:
                continue
            major = max(votes, key=lambda r: (len(votes[r]), sum(votes[r]), r))
            for k in on:
                if regions.get(names[k]) and frozenset((regions[names[k]], major)) in p["incompatible"]:
                    lose[k] += 1
        for k, n in sorted(lose.items()):
            if n >= p["conflict_min_slices"]:
                drop.add(k)
                stats[f"dropped_region_conflict:{names[k]}"] += 1
    lab = np.zeros(data.shape, np.uint8)
    for k in sorted((k for k in ks if k not in drop), key=lambda k: (-size[k], k)):
        lo, hi, c = crops[k]
        lab[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]][c] = k + 1
    del crops
    values = {k + 1: n for k, n in enumerate(names)}
    pairs_v = [(r + 1, l + 1) for r, l in pairs]
    nz = data.shape[2]
    area = np.stack([np.bincount(lab[:, :, z].ravel(), minlength=len(names) + 1) for z in range(nz)], axis=1)
    total = area[1:].sum(axis=0)
    cand = [z for z in range(nz) if total[z] >= p["min_area"]]
    if not cand:
        stats["skip:no_qualifying_slice"] += 1
        return [], dict(stats)
    n_base = min(len(cand), max(p["min_slices"], min(p["max_slices"], math.ceil(len(cand) * zooms[2] / p["spacing_mm"]))))
    base = [cand[round(j * (len(cand) - 1) / (n_base - 1))] for j in range(n_base)] if n_base > 1 else [cand[len(cand) // 2]]
    chosen = set(base)
    seen = area[1:, cand] >= p["cover_area"]                    # structure x candidate slice
    present = np.flatnonzero(seen.any(axis=1))
    covered = np.zeros(len(names), bool)
    for z in chosen:
        covered |= area[1:, z] >= p["cover_area"]
    for _ in range(p["max_extra"]):
        unc = [k for k in present if not covered[k]]
        if not unc:
            break
        gain = seen[unc].sum(axis=0)
        px = area[np.asarray(unc) + 1][:, cand].sum(axis=0)
        j = int(np.lexsort((-np.arange(len(cand)), px, gain))[-1])    # most uncovered structures, then most pixels
        if gain[j] == 0:
            break
        chosen.add(cand[j])
        covered |= area[1:, cand[j]] >= p["cover_area"]
        stats["coverage_slices"] += 1
    rng = random.Random(job["seed"])
    regions = p["regions"]
    windows = p["windows"]
    out_dir = Path(job["out_dir"])
    out = []
    for z in sorted(chosen):
        img2d = _display(data[:, :, z]).astype(np.float32)
        lab2d = _display(lab[:, :, z]).astype(np.int32)
        reg0, _ = _region(lab2d, values, regions)
        wset = windows["bone"] if rng.random() < p["bone_prob"] else windows.get(reg0 or "", windows["default"])
        c, w = rng.choice(wset)
        img8 = (np.clip((img2d - (c - w / 2)) / w, 0, 1) * 255).round().astype(np.uint8)
        img8, lab2d = _square_pixels(np.ascontiguousarray(img8), np.ascontiguousarray(lab2d),
                                     row_sp=zooms[1], col_sp=zooms[0])
        lab2d = _erase_specks(lab2d, sorted(values), p["speck_area"])
        lab2d, n_erased = _lateral_cleanup(lab2d, pairs_v, p["lateral_speck_area"])   # columns run patient right -> left
        if n_erased:
            stats["lateral_specks_erased"] += n_erased
        lab2d = _context_cleanup(lab2d, values, regions, p["incompatible"], stats)
        fields = _mask_record_fields(lab2d, values, p["box_min_area"])
        if not fields["mask_labels"]:
            stats["skip:empty_slice"] += 1
            continue
        body_part, px = _region(lab2d, values, regions)
        lead = max((n for n in px if body_part and regions.get(n) == body_part), key=lambda n: (px[n], n), default=None)
        fields["labels"] = ([lead] if lead else []) + [n for n in fields["mask_labels"] if n != lead]
        fields["body_part"] = body_part
        fields["ct_window"] = [c, w]
        stem = f"{job['case']}_axi{z:04d}"
        ipath, mpath = out_dir / f"{stem}.png", out_dir / f"{stem}_mask.png"
        Image.fromarray(img8).save(ipath)
        Image.fromarray(lab2d.astype(np.uint8)).save(mpath)
        out.append((str(ipath), str(mpath), z, fields))
    return out, dict(stats)


def _run(jobs: list[dict], workers: int):
    """(job, _slice_case(job)) in job order; at most 2 x workers cases in flight, pending ones cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, _slice_case(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(_slice_case, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(_slice_case, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a.get("root", "Totalsegmentator_dataset_v300")
    names = [lab["native"] for lab in ctx.entry["labels"]]
    if len(names) > 255:
        raise AdapterError("totalsegmentator_ct: more than 255 classes do not fit the uint8 label map")
    with open(ctx.raw / a.get("meta_csv", f"{root.name}/meta.csv"), newline="", encoding="utf-8-sig") as f:
        meta = {r["image_id"].strip(): r for r in csv.DictReader(f, delimiter=a.get("meta_sep", ";"))}
    num = lambda cid: int(cid.lstrip("s"))                     # noqa: E731
    v2_last = num(a.get("v2_last_id", "s1429"))
    v2_test = set(a.get("v2_test_ids") or [])
    if any(num(c) > v2_last for c in v2_test):
        raise AdapterError("totalsegmentator_ct: v2_test_ids must be ids that existed in v2.0.1 (<= v2_last_id)")
    confirmed = bool(a.get("v2_test_ids_confirmed", False))
    exclude = set(a.get("exclude_ids") or []) | v2_test
    cases = []
    for cid in sorted(meta):
        row = meta[cid]
        split = ctx._alias(row.get("split", "")) or "unknown"
        if cid in exclude:
            split = "test"
        elif split != "test" and num(cid) <= v2_last and not confirmed:
            split = "unknown"                                    # v2.0.1 split of this id not verified
            ctx.stats["v2_era_ids_unconfirmed"] += 1
        if not ctx.usable(split):                                # decided from meta.csv, before any file is opened
            continue
        img = root / cid / "ct.nii.gz"
        if not img.exists():
            ctx.stats["skip:missing_volume"] += 1
            continue
        cases.append((cid, img, split, row.get("study_type", "").strip() or None))
    regions = {n: (o or {}).get("body_part") for n, o in
               ((ctx.entry.get("metadata") or {}).get("per_class_overrides") or {}).items()}
    unknown = sorted({n for pair in a.get("nested_ok") or [] for n in pair} - set(names))
    if unknown:
        raise AdapterError(f"totalsegmentator_ct: nested_ok names unknown classes {unknown}")
    unmatched = sorted({x for pair in a.get("contact_ok") or [] for x in pair if not any(fnmatch(n, x) for n in names)})
    if unmatched:
        raise AdapterError(f"totalsegmentator_ct: contact_ok patterns match no class: {unmatched}")
    bad_regions = sorted({r for pair in a.get("incompatible_regions") or [] for r in pair} - set(regions.values()))
    if bad_regions:
        raise AdapterError(f"totalsegmentator_ct: incompatible_regions names unknown regions {bad_regions}")
    windows = {**DEFAULT_WINDOWS, **(a.get("window_sets") or {})}
    out_dir = ctx.raw / "_derived" / "slices"
    out_dir.mkdir(parents=True, exist_ok=True)
    params = {"classes": names, "regions": regions, "windows": windows,
              "nested_frac": float(a.get("nested_frac", 0.5)), "nested_ok": [list(x) for x in a.get("nested_ok") or []],
              "promiscuous_frac": float(a.get("promiscuous_frac", 0.05)), "promiscuous_n": int(a.get("promiscuous_n", 3)),
              "promiscuous_min_voxels": int(a.get("promiscuous_min_voxels", 1000)),
              "contact_ok": [list(x) for x in a.get("contact_ok") or []],
              "align_tol": float(a.get("align_tol", 0.25)), "min_area": int(a.get("min_area", 30)),
              "spacing_mm": float(a.get("spacing_mm", 30.0)), "min_slices": int(a.get("min_slices", 6)),
              "max_slices": int(a.get("max_slices", 24)), "max_extra": int(a.get("max_extra", 6)),
              "cover_area": int(a.get("cover_area", 50)), "speck_area": int(a.get("speck_area", 20)),
              "box_min_area": int(a.get("box_min_area", 16)),
              "lateral_speck_area": int(a.get("lateral_speck_area", a.get("box_min_area", 16))),
              "bone_prob": float(a.get("bone_prob", 0.1)),
              "incompatible": {frozenset(x) for x in a.get("incompatible_regions") or []},
              "conflict_min_slices": int(a.get("conflict_min_slices", 3))}
    jobs = [{"image": str(img), "seg_dir": str(img.parent / "segmentations"), "case": cid, "out_dir": str(out_dir),
             "params": params, "seed": f"{ctx.entry['id']}::{cid}", "meta": (split, study)}
            for cid, img, split, study in cases]
    for job, (slices, stats) in _run(jobs, int(a.get("workers", 8))):
        ctx.stats.update(stats)
        split, study = job["meta"]
        ctx.stats[f"cases:{split}"] += 1
        if not slices:
            ctx.stats["cases_without_slices"] += 1
        rel_case = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for ipath, mpath, z, fields in slices:
            yield ctx.record(Path(ipath), f"{rel_case}#axial{z}", split, mask=mpath, group_override=job["case"],
                             study_type=study, **fields)
