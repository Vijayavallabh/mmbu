"""AMOS22 adapter (registry entries amos22_ct and amos22_mri; download_group amos22). One module serves both
entries: adapter_args.modality selects the CT or the MRI cases, so each entry emits only its own modality.

Layout (verified 2026-10-04): amos22.zip extracts to <raw>/amos22/ = dataset.json, readme.md, imagesTr/ (240 volumes
+ .DS_Store), labelsTr/ (240), imagesVa/ (120), labelsVa/ (120), imagesTs/ (240, images only), labelsTs/ (empty), plus a
<raw>/__MACOSX/ tree of resource forks that is never read. Volumes are amos_<NNNN>.nii.gz. dataset.json 'training',
'validation' and 'test' list exactly the files of imagesTr, imagesVa and imagesTs. readme.md: 'id numbers less than 500
belong to CT data, otherwise they belong to MRI data' (Tr 200 CT + 40 MRI, Va 100 CT + 20 MRI; amos_0500, the id the
registry calls ambiguous, is a test case). CT volumes are int16 HU with LAS headers, MRI volumes int16 with RAS headers.
Label maps are uint8/uint16, values 0-15, with the shape and affine of their image.
labeled_data_meta_0000_0599.csv (adapter_args.meta_csv) gives Patient's Birth Date / Sex / Site per amos_id. It has
no row for amos_0600 (an MRI training case).

Splits: a case's split comes from the dataset.json lists, and its folder (adapter_args.split_dirs) must agree. Both are
decided from the file name, before any file of the case is read. imagesTs cases are 'test' and are never opened.
Labels: voxel value -> adapter_args.mask_values. Those hold the dataset.json 'labels' strings verbatim (= the registry
natives), and the adapter checks them against dataset.json at run time.
Group: the patient key (Patient's Birth Date, Patient's Sex, Site) from the meta CSV, i.e. split.group_key patient_id,
as a short hash so birth dates do not leave the raw directory. It is computed only from rows of train/val cases.
Both entries derive it the same way and the holdout is keyed by download_group, so a patient scanned with CT and
MRI gets the same holdout assignment in both entries. A case without a meta row is its own group.
Slices: as in generic nifti_seg. Volumes are reoriented to RAS, and axial slices are displayed in radiological
convention (anterior up, patient right on the viewer's left, never flipped left-right). Pixels are resampled to
square (bilinear image, nearest-neighbour labels). Up to max_slices slices per case, evenly spaced over the slices
with >= min_area labelled voxels. With superior_limit_values (liver, spleen, stomach), slices above the highest voxel of
those organs are dropped. Above the diaphragm only esophagus and aorta are labelled and the slice shows the heart and
lungs, which contradicts the registry context ('... of the human abdomen'). Components smaller than speck_area px are
erased from the slice label map, so every listed label is visible. With lateral_pairs ([[right value, left value], ...]:
kidneys and adrenal glands), a component of one side smaller than lateral_speck_area px (default box_min_area) whose
centroid lies at or beyond the centroid of the other side's largest component on the slice is a source speck on the
wrong side and is erased (amos_0550 axial 49: 10 px of 'left adrenal gland' beside the right adrenal gland, on the
patient's right). Components >= box_min_area px get a box. CT uses one of ct_windows per slice. MRI uses one
percentile window per volume (lo/hi percentiles drawn once per case from mri_percentiles, over voxels above the
volume minimum). A CT case must contain air (min < -500 HU) and an MRI case must not (min >= 0), else it is skipped.
adapter_args.relabel_cases ({case: {old value: new value}}) applies documented label fixes before slicing.
amos_0156 has its adrenal labels swapped (label 11 lies on the patient's left next to the aorta and spleen, label 12 on
the right next to the IVC and liver, while every other organ agrees with the anatomy). In the 359 other train/val
cases, liver vs spleen, right vs left kidney, right vs left adrenal and IVC vs aorta agree with the anatomy.
Records carry patient_sex (M/F/None from the meta CSV) for the registry's prostate/uterus rendering rule.
Slices are written once to <raw>/_derived/slices/ and shared by reruns. Cases are sliced by a small process pool
(adapter_args.workers) and yielded in sorted order.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import random
import re
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.generic import AXES, CT_WINDOWS, _display, _mask_record_fields, _square_pixels
from data_engine.adapters.masks import EIGHT
from data_engine.guard import assert_not_quarantined

CASE = re.compile(r"^amos_(?P<id>\d{4})\.nii\.gz$")


def _json_splits(root: Path, spec: dict) -> dict[str, str]:
    """volume file name -> official split from the dataset.json lists (spec: {file, train: key, val: key, test: key})."""
    ds = json.loads((root / spec.get("file", "dataset.json")).read_text())
    out: dict[str, str] = {}
    for split in ("train", "val", "test"):
        for item in ds.get(spec[split], []) if spec.get(split) else []:
            name = Path(item["image"] if isinstance(item, dict) else item).name
            out[name] = "test" if "test" in (split, out.get(name)) else split
    return out


def _check_label_map(root: Path, spec: dict, values: dict[int, str]) -> None:
    labels = json.loads((root / spec.get("file", "dataset.json")).read_text())["labels"]
    found = {int(k): v for k, v in labels.items() if int(k) != 0}
    if found != values:
        raise AdapterError(f"amos22: adapter_args.mask_values {values} differ from dataset.json labels {found}")


def _patient_groups(path: Path, ids: set[int], cols: list[str], sex_col: str) -> tuple[dict[int, str], dict[int, str]]:
    """amos_id -> hashed patient key and -> sex, from the rows of the given (train/val) ids only."""
    keys: dict[int, tuple] = {}
    sex: dict[int, str] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            i = int(row["amos_id"])
            if i not in ids:
                continue
            k = tuple(row[c].strip() for c in cols)
            if i in keys and keys[i] != k:
                raise AdapterError(f"amos22: conflicting meta rows for train/val case amos_{i:04d}")
            keys[i] = k
            sex[i] = row[sex_col].strip() or None
    groups = {i: "patient-" + hashlib.sha1("|".join(k).encode()).hexdigest()[:12] for i, k in keys.items()}
    return groups, sex


def _erase_specks(lab2d: np.ndarray, values: list[int], speck_area: int) -> np.ndarray:
    from scipy import ndimage
    out = lab2d.copy()
    for v in values:
        m = out == v
        if not m.any():
            continue
        cc, n = ndimage.label(m, structure=EIGHT)
        sizes = np.bincount(cc.ravel())
        small = np.nonzero(sizes < speck_area)[0]
        small = small[small > 0]
        if len(small):
            out[np.isin(cc, small)] = 0
    return out


def _lateral_cleanup(lab2d: np.ndarray, pairs: list[tuple[int, int]], max_area: int) -> tuple[np.ndarray, int]:
    """Erase small wrong-side components of strictly paired organs on a displayed axial/coronal slice (patient right =
    small x). For each (right value, left value) pair present on the slice, a component of the right organ smaller than
    max_area px whose centroid lies at or beyond the centroid of the left organ's largest component is erased, and vice
    versa. Larger components are never touched (whole-case swaps are fixed by relabel_cases). Returns (map, erased)."""
    from scipy import ndimage
    out, erased = lab2d, 0
    for rv, lv in pairs:
        comps = {}
        for v in (rv, lv):
            m = out == v
            cc, n = ndimage.label(m, structure=EIGHT)
            if not n:
                break
            idx = np.arange(1, n + 1)
            cx = np.array([c[1] for c in ndimage.center_of_mass(m, cc, idx)])
            comps[v] = (cc, idx, np.bincount(cc.ravel(), minlength=n + 1)[1:], cx)
        if len(comps) < 2:
            continue
        main_x = {v: c[3][int(np.argmax(c[2]))] for v, c in comps.items()}
        for v, wrong_side in ((rv, comps[rv][3] >= main_x[lv]), (lv, comps[lv][3] <= main_x[rv])):
            cc, idx, areas, _ = comps[v]
            bad = idx[(areas < max_area) & wrong_side]
            if len(bad):
                out = out.copy() if out is lab2d else out
                out[np.isin(cc, bad)] = 0
                erased += len(bad)
    return out, erased


def _slice_case(job: dict) -> tuple[list[tuple[str, str, int, dict]], dict]:
    """Worker: slice one case, write PNGs, return [(image path, mask path, slice index, record fields)] + stats."""
    import nibabel as nib
    p = job["params"]
    stats: Counter = Counter()
    vol = nib.as_closest_canonical(nib.load(job["image"]))
    seg = nib.as_closest_canonical(nib.load(job["label"]))
    data = np.asanyarray(vol.dataobj)
    lab = np.asanyarray(seg.dataobj).astype(np.int16)
    if job.get("relabel"):                                         # documented per-case label fixes (adapter_args.relabel_cases)
        src = lab.copy()
        for old, new in job["relabel"].items():
            lab[src == int(old)] = int(new)
        stats["relabeled_cases"] += 1
    if data.ndim != 3 or data.shape != lab.shape or not np.allclose(vol.affine, seg.affine, atol=1e-3):
        stats["skip:shape_or_affine_mismatch"] += 1
        return [], dict(stats)
    vmin = float(data.min())
    if (p["intensity"] == "ct") != (vmin < -500):
        stats["skip:modality_mismatch"] += 1
        return [], dict(stats)
    values = {int(k): v for k, v in p["values"].items()}
    vals = np.array(sorted(values), dtype=np.int16)
    rng = random.Random(job["seed"])
    if p["intensity"] == "mri":
        sample = data[data > vmin][::7].astype(np.float32)
        lo = float(np.percentile(sample, rng.uniform(*p["mri_percentiles"][0])))
        hi = float(np.percentile(sample, rng.uniform(*p["mri_percentiles"][1])))
        hi = hi if hi > lo else lo + 1.0
    zooms = [float(z) for z in vol.header.get_zooms()[:3]]
    fg = np.isin(lab, vals)
    out_dir = Path(job["out_dir"])
    out = []
    cap = None                                                      # most superior slice of the diaphragm-level organs
    if p.get("superior_limit_values"):
        zs = np.nonzero(np.isin(lab, np.array(p["superior_limit_values"], dtype=np.int16)).any(axis=(0, 1)))[0]
        cap = int(zs.max()) if len(zs) else None
    for axis_name in p["axes"]:
        ax = AXES[axis_name]
        area = fg.sum(axis=tuple(d for d in range(3) if d != ax))
        idx = [i for i in range(data.shape[ax]) if area[i] >= p["min_area"]]
        if axis_name == "axial" and cap is not None:               # RAS axis 2 grows superiorly: drop thoracic slices
            stats["slices_above_diaphragm_dropped"] += sum(1 for i in idx if i > cap)
            idx = [i for i in idx if i <= cap]
        k = p["max_slices"]
        if len(idx) > k:
            idx = [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)] if k > 1 else [idx[len(idx) // 2]]
        rem = [d for d in range(3) if d != ax]
        for i in idx:
            img2d = _display(np.take(data, i, axis=ax)).astype(np.float32)
            lab2d = _display(np.take(lab, i, axis=ax)).astype(np.int32)
            if p["intensity"] == "ct":
                c, w = rng.choice(p["ct_windows"])
                wlo, whi = c - w / 2, c + w / 2
            else:
                wlo, whi = lo, hi
            img8 = (np.clip((img2d - wlo) / (whi - wlo), 0, 1) * 255).round().astype(np.uint8)
            img8, lab2d = _square_pixels(np.ascontiguousarray(img8), np.ascontiguousarray(lab2d),
                                         row_sp=zooms[rem[1]], col_sp=zooms[rem[0]])
            lab2d = np.where(np.isin(lab2d, vals), lab2d, 0).astype(np.int32)
            lab2d = _erase_specks(lab2d, sorted(values), p["speck_area"])
            if p["lateral_pairs"] and axis_name in ("axial", "coronal"):   # columns run patient right -> left
                lab2d, n_erased = _lateral_cleanup(lab2d, p["lateral_pairs"], p["lateral_speck_area"])
                if n_erased:
                    stats["lateral_specks_erased"] += n_erased
            fields = _mask_record_fields(lab2d, values, p["box_min_area"])
            if not fields["mask_labels"]:
                stats["skip:empty_slice"] += 1
                continue
            stem = f"{job['case']}_{axis_name[:3]}{i:04d}"
            ipath, mpath = out_dir / f"{stem}.png", out_dir / f"{stem}_mask.png"
            Image.fromarray(img8).save(ipath)
            Image.fromarray(lab2d.astype(np.uint8)).save(mpath)
            out.append((str(ipath), str(mpath), i, fields))
    return out, dict(stats)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a.get("root", "amos22")
    modality = a["modality"]                                        # ct | mri
    if modality not in ("ct", "mri"):
        raise AdapterError(f"amos22: modality must be ct or mri, got {modality!r}")
    mri_from = int(a.get("mri_from_id", 500))                       # readme: ids < 500 are CT, the rest MRI
    values = ctx.mask_value_map()
    spec = a.get("split_json") or {"file": "dataset.json", "train": "training", "val": "validation", "test": "test"}
    _check_label_map(root, spec, values)
    json_split = _json_splits(root, spec)
    dirs = a.get("split_dirs") or {"imagesTr": "train", "imagesVa": "val", "imagesTs": "test"}
    pairs = a.get("label_dirs") or {"imagesTr": "labelsTr", "imagesVa": "labelsVa"}
    cases = []
    for d, dir_split in dirs.items():
        for img in sorted((root / d).glob("amos_*.nii.gz")):
            m = CASE.match(img.name)
            if not m:
                ctx.stats["skip:unparsed_name"] += 1
                continue
            cid = int(m["id"])
            if (cid >= mri_from) != (modality == "mri"):
                ctx.stats["skip:other_modality"] += 1                 # decided from the id, nothing read
                continue
            listed = json_split.get(img.name)
            split = dir_split if listed == dir_split else ("test" if "test" in (listed, dir_split) else "unknown")
            if not ctx.usable(split):                                 # decided from names and lists, before any read
                continue
            lab = root / pairs.get(d, "") / img.name if d in pairs else None
            if lab is None or not lab.exists():
                ctx.stats["skip:no_label_volume"] += 1
                continue
            cases.append((cid, img, lab, split))
    groups, sex = _patient_groups(ctx.raw / a["meta_csv"], {c[0] for c in cases},
                                  a.get("group_cols", ["Patient's Birth Date", "Patient's Sex", "Site"]),
                                  a.get("sex_col", "Patient's Sex"))
    out_dir = ctx.raw / "_derived" / "slices"
    out_dir.mkdir(parents=True, exist_ok=True)
    params = {"intensity": modality, "values": {str(k): v for k, v in values.items()},
              "ct_windows": [tuple(w) for w in a.get("ct_windows", CT_WINDOWS)],
              "mri_percentiles": [tuple(x) for x in a.get("mri_percentiles", [[0.0, 1.0], [99.0, 99.9]])],
              "axes": list(a.get("axes", ["axial"])), "max_slices": int(a.get("max_slices", 12)),
              "min_area": int(a.get("min_area", 30)), "speck_area": int(a.get("speck_area", 20)),
              "box_min_area": int(a.get("box_min_area", 16)),
              "superior_limit_values": [int(v) for v in a.get("superior_limit_values") or []],
              "lateral_pairs": [(int(r), int(l)) for r, l in a.get("lateral_pairs") or []],
              "lateral_speck_area": int(a.get("lateral_speck_area", a.get("box_min_area", 16)))}
    fixes = {str(k): v for k, v in (a.get("relabel_cases") or {}).items()}
    jobs = [{"image": str(img), "label": str(lab), "case": img.name[:-7], "out_dir": str(out_dir), "params": params,
             "seed": f"{ctx.entry['id']}::{img.name[:-7]}", "meta": (cid, split), "relabel": fixes.get(img.name[:-7])}
            for cid, img, lab, split in cases]
    for job, (slices, stats) in _run(jobs, int(a.get("workers", 8))):
        ctx.stats.update(stats)
        cid, split = job["meta"]
        g = groups.get(cid)
        if g is None:
            ctx.stats["group:no_meta_row"] += 1
            g = job["case"]
        ctx.stats[f"cases:{split}"] += 1
        rel_case = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for ipath, mpath, i, fields in slices:
            yield ctx.record(Path(ipath), f"{rel_case}#axial{i}", split, mask=mpath, group_override=g,
                             patient_sex=sex.get(cid), **fields)


def _run(jobs: list[dict], workers: int):
    """(job, result) in job order; at most 2 x workers cases in flight, pending ones cancelled on early exit."""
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
