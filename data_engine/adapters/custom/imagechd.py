"""ImageCHD adapter (registry imagechd_structures; download_group imagechd).

Layout (verified 2026-11-26) under <raw>/_fetch/kaggle/ImageCHD_dataset/ (adapter_args.root), written by
data_engine.download (fetchers.kaggle_split_zip_members with split_zip.wrapped; fetch_lists/imagechd_members.json):
ct_<N>_image.nii.gz + ct_<N>_label.nii.gz for the 110 case ids N of the release (1001-1178 with gaps;
adapter_args.case_ids) and two tables: imageCHD_dataset_info.xlsx (CHD types per case, for a later diagnosis entry; not
read here) and imagechd_dataset_image_info.xlsx (adapter_args.spacing_table): one row per case of key/value pairs idx
(= N - 1000), PatientBirthDate, AcquisitionDate, PatientSex, PixelSpacing, calculate_z_thick, ManufacturerModelName
(the first row is a case too, not a header). Only PixelSpacing and calculate_z_thick are read; no other value leaves the
table. The release has no official split (three-fold CV in the paper, no fold lists), so every listed case is official
'train'; an id outside case_ids is 'unknown' and never opened. One CT per patient (paper section 2): group = CHD_<N>;
holdout by core's group hash under download_group imagechd.
Volumes: int16 512 x 512 x Z (one case 181 x 170, cropped around the heart) with an identity affine (no orientation,
1 mm voxels; origin 1) although the arrays are stored as adapter_args.stored_axes (checked per case, see the registry)
with the spacing of the image-info table (0.21-0.92 mm pixels, 0.75 mm slices in 101 cases). Each case is rewritten once,
uncompressed and with the true affine (identity_affine.write_pair, RAM-backed temporary directory), before
organ_slices.slice_case reorients it to RAS: records show radiological convention and carry the true pixel_mm /
slice_mm. Intensities are HU + 1024 (0 = air; contrast blood pool about 1,600 = ~580 HU): hu_offset -1024. Label maps
int8: 1-7 = the seven structures of adapter_args.mask_values (Kaggle description: 'left ventricle (label: 1), ...,
pulmonary artery (label: 7)'). The description adds 'You notice other labels such 14 etc., you can just ignore them as
they are labels corresponding to airways etc.': the values in ignore_values (measured on all 110 label maps) become
background in the rewritten copy (voxels counted per value); any other value raises.
exclude_cases {CHD_<N>: reason}: reviewed defective cases, skipped before any read.
Vessel extensions (measured, registry adapter_args.piece_floor_evidence): the release labels the right atrium together
with the venae cavae and brachiocephalic veins, the left atrium together with the pulmonary veins and the pulmonary
artery with its intrapulmonary branches, so on an axial slice these classes can be a cava or a scatter of vessel
cross-sections in the lungs (a 'left atrium' union box then spans the chest). Two rules, applied to the rewritten label
copy before slicing (never to raw), keep each class to the structure its name denotes; no class is merged, split or
renamed and every removed voxel just becomes unlabelled:
  piece_floor {class: f}: on every axial slice, the class's 8-connected pieces smaller than f x the class's largest
    axial piece in the case are cleared (a relative erase_small: the caval, venous and branch cross-sections are a few
    per cent of the chamber or trunk cross-section);
  cardiac_band [classes]: only slices from the lowest to the highest slice holding any of these classes (after the
    floor) are candidates (organ_slices crop z0..z1), so no record lies below the heart (abdomen: the aorta and the
    inferior vena cava) or above the pulmonary arteries (neck: the arch branches labelled aorta, the brachiocephalic
    veins labelled right atrium); every record then shows the heart or its great arteries (metadata body_part heart).
Slices (organ_slices, select 'per_class'): per class present in the case, its largest axial cross-section plus
per_class_slices more evenly spaced over its slices, capped at max_slices per case (rarest class first); a class counts
on a slice with >= min_area px (smaller 8-connected pieces erased). Boxes: one per class over all its pixels, up to k for
box_instances classes (an axial slice can cut the aorta or the pulmonary artery twice), none for mask_only_labels (the
myocardium is a ring around the ventricles). No laterality pairs: left/right chambers are named by anatomy, and CHD
anatomy can be transposed or mirrored, so no side check is applied.
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Iterator

import numpy as np

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.identity_affine import stored_affine, tmp_root, write_pair
from data_engine.adapters.custom.organ_slices import run_jobs, slice_case
from data_engine.adapters.masks import EIGHT
from data_engine.guard import assert_not_quarantined

IMG = re.compile(r"^ct_(?P<id>\d+)_image\.nii\.gz$")
TABLE_KEYS = {"idx", "PatientBirthDate", "AcquisitionDate", "PatientSex", "PixelSpacing", "calculate_z_thick",
              "ManufacturerModelName"}


def case_split(cid: int, args: dict) -> str:
    """No official split: a case of the release is 'train'; any other id is 'unknown' (never opened)."""
    return "train" if cid in set(int(i) for i in args["case_ids"]) else "unknown"


def spacing_table(path: Path, offset: int = 1000) -> dict[int, tuple[float, float]]:
    """{case id: (PixelSpacing mm, calculate_z_thick mm)} from imagechd_dataset_image_info.xlsx: every row, the first
    included, is a case of key/value pairs (custom.bmcells49's stdlib reader takes row 1 as the header, so it is
    re-joined); case id = idx + offset."""
    from data_engine.adapters.custom.bmcells49 import read_xlsx
    rows = next(iter(read_xlsx(path).values()))
    if not rows:
        raise AdapterError(f"imagechd: {path.name} has no rows")
    out = {}
    for cells in [list(rows[0])] + [list(r.values()) for r in rows]:
        kv = dict(zip(cells[0::2], cells[1::2]))
        if len(cells) != 2 * len(TABLE_KEYS) or set(kv) != TABLE_KEYS:     # e.g. a repeated value in row 1 (its keys)
            raise AdapterError(f"imagechd: {path.name}: unexpected key/value row (keys {cells[0::2]})")   # never values (birth dates)
        cid = int(float(kv["idx"])) + offset
        if cid in out:
            raise AdapterError(f"imagechd: {path.name} lists idx {kv['idx']} twice")
        out[cid] = (float(kv["PixelSpacing"]), float(kv["calculate_z_thick"]))
    return out


def piece_floor(lab: np.ndarray, floors: dict[int, float]) -> tuple[np.ndarray, dict[int, int], dict[int, int]]:
    """Relative piece floor on a label volume whose axis 2 is axial (cleared in place): for each value v in floors, the
    8-connected pieces of v on an axial slice smaller than floors[v] x the largest axial piece of v in the volume become
    0. Returns (lab, {v: voxels cleared}, {v: voxels before}). Two passes (sizes, then clearing), so no per-slice piece
    map is held for the whole volume."""
    from scipy import ndimage
    cleared, before = {}, {}
    for v, f in floors.items():
        zs = np.nonzero((lab == v).any(axis=(0, 1)))[0]
        if not len(zs):
            continue
        biggest = 0
        for z in zs:
            cc, n = ndimage.label(lab[:, :, z] == v, structure=EIGHT)
            if n:
                biggest = max(biggest, int(np.bincount(cc.ravel())[1:].max()))
        floor_px = float(f) * biggest
        cut = total = 0
        for z in zs:
            sl = lab[:, :, z]
            cc, n = ndimage.label(sl == v, structure=EIGHT)
            sizes = np.bincount(cc.ravel())
            total += int(sizes[1:].sum())
            small = np.nonzero(sizes < floor_px)[0]
            small = small[small > 0]
            if len(small):
                m = np.isin(cc, small)
                sl[m] = 0
                cut += int(m.sum())
        cleared[int(v)], before[int(v)] = cut, total
    return lab, cleared, before


def band_limits(lab: np.ndarray, values) -> tuple[int, int] | None:
    """(lowest, highest) index along axis 2 holding any of `values`, or None when none is present."""
    present = np.zeros(lab.shape[2], bool)
    for v in values:
        present |= (lab == v).any(axis=(0, 1))
    zs = np.nonzero(present)[0]
    return (int(zs.min()), int(zs.max())) if len(zs) else None


def slice_chd(job: dict) -> tuple[list[dict], dict]:
    """Worker (module level, so it pickles): rewrite the case with its true affine (ignored label values set to
    background), apply the piece floor and the cardiac band to the rewritten label copy, then organ_slices.slice_case
    on the rewritten pair (the band as crop z0..z1 in the canonical grid, whose axial axis grows superiorly)."""
    import nibabel as nib
    xy, dz = job["spacing"]
    axes = job["stored_axes"]
    aff = stored_affine(axes, xy, dz)
    keep = {int(k) for k in job["params"]["values"]}
    floors = {int(k): float(f) for k, f in (job.get("piece_floor") or {}).items()}
    band = [int(v) for v in job.get("cardiac_band") or []]
    extra = {}
    with tempfile.TemporaryDirectory(prefix="imagechd-", dir=tmp_root()) as td:
        try:
            img_p, lab_p, data, dropped = write_pair(job["image"], job["label"], aff, Path(td),
                                                     ignore=job["ignore_values"], keep=keep)
        except ValueError as e:
            if "outside mask_values and ignore_values" in str(e):
                raise AdapterError(f"imagechd: {e}") from e
            return [], {f"skip:unreadable_case:{type(e).__name__}": 1, f"unreadable:{job['case']}": 1}
        del data
        crop = None
        if floors or band:
            seg = nib.load(str(lab_p))
            lab = np.array(np.asanyarray(seg.dataobj))   # an in-memory copy (the file is rewritten below)
            lab, cleared, before = piece_floor(lab, floors)
            for v in cleared:
                extra[f"floor_voxels_cleared:{v}"] = cleared[v]
                extra[f"floor_voxels_before:{v}"] = before[v]
            if band:
                lim = band_limits(lab, band)
                if lim is None:
                    return [], {"skip:no_band_class": 1}
                nz = lab.shape[2]
                labelled = np.nonzero((lab > 0).any(axis=(0, 1)))[0]
                extra["band_labelled_slices_outside"] = int(((labelled < lim[0]) | (labelled > lim[1])).sum())
                extra["band_labelled_slices"] = int(len(labelled))
                z0, z1 = lim if axes[2] == "S" else (nz - 1 - lim[1], nz - 1 - lim[0])
                crop = {"x0": 0, "x1": lab.shape[0], "y0": 0, "y1": lab.shape[1], "z0": z0, "z1": z1}
            if floors:
                nib.save(nib.Nifti1Image(lab, seg.affine), str(lab_p))
            del lab
        out, stats = slice_case({**job, "image": str(img_p), "label": str(lab_p), **({"crop": crop} if crop else {})})
    for k, c in extra.items():
        stats[k] = stats.get(k, 0) + c
    for v, c in dropped.items():
        stats[f"ignored_voxels:{v}"] = stats.get(f"ignored_voxels:{v}", 0) + c
        stats[f"ignored_value_cases:{v}"] = stats.get(f"ignored_value_cases:{v}", 0) + 1
    return out, stats


def params(ctx: Context) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    inv = {v: k for k, v in values.items()}
    rules = {n: f"instances:{int(k)}" for n, k in (a.get("box_instances") or {}).items()}
    rules.update({n: "mask" for n in a.get("mask_only_labels") or []})
    return {"values": {str(k): v for k, v in values.items()}, "intensity": "ct", "hu_offset": float(a["hu_offset"]),
            "ct_windows": [list(w) for w in a["ct_windows"]], "select": "per_class",
            "per_class_slices": int(a.get("per_class_slices", 2)), "max_slices": int(a.get("max_slices", 16)),
            "min_area": int(a.get("min_area", 30)), "min_px_default": int(a.get("min_area", 30)),
            "min_px": {str(inv[n]): int(px) for n, px in (a.get("min_area_overrides") or {}).items()},
            "box_min_area": int(a.get("box_min_area", 16)), "box_rules": rules,
            "regions": {}, "default_region": None, "lateral_pairs": []}


def vessel_rules(ctx: Context) -> tuple[dict[int, float], list[int]]:
    """(piece_floor {value: fraction}, cardiac_band [values]) from adapter_args (class names -> label values)."""
    a = ctx.args
    inv = {v: k for k, v in ctx.mask_value_map().items()}
    for name in list(a.get("piece_floor") or {}) + list(a.get("cardiac_band") or []):
        if name not in inv:
            raise AdapterError(f"imagechd: {name!r} (piece_floor / cardiac_band) is not a mask_values class")
    floors = {inv[n]: float(f) for n, f in (a.get("piece_floor") or {}).items()}
    if any(not 0.0 <= f < 1.0 for f in floors.values()):
        raise AdapterError("imagechd: piece_floor fractions must lie in [0, 1)")
    return floors, [inv[n] for n in a.get("cardiac_band") or []]


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a["root"]
    spacing = spacing_table(root / a["spacing_table"])
    if set(spacing) != {int(i) for i in a["case_ids"]}:
        raise AdapterError(f"imagechd: {a['spacing_table']} ids differ from adapter_args.case_ids")
    stored_affine(a["stored_axes"], 1.0, 1.0)            # validates the code before any case is opened
    floors, band = vessel_rules(ctx)
    cases = []
    for img in sorted(root.glob("ct_*_image.nii.gz")):
        m = IMG.match(img.name)
        if not m:
            ctx.stats["skip:unparsed_name"] += 1
            continue
        cid = int(m["id"])
        split = case_split(cid, a)
        if not ctx.usable(split):                       # decided from the id, before any read
            continue
        if f"CHD_{cid}" in (a.get("exclude_cases") or {}):
            ctx.stats["skip:excluded_case"] += 1        # reviewed defects (adapter_args.exclude_cases), never read
            continue
        lab = root / f"ct_{cid}_label.nii.gz"
        if not lab.exists():
            ctx.stats["skip:no_label_volume"] += 1
            continue
        cases.append((cid, img, lab, split))
    out_dir = ctx.raw / "_derived" / "slices"
    p = params(ctx)
    ignore = sorted(int(v) for v in a.get("ignore_values") or [])
    jobs = [{"image": str(img), "label": str(lab), "case": f"CHD_{cid}", "out_dir": str(out_dir), "params": p,
             "seed": f"imagechd::CHD_{cid}", "ignore_values": ignore, "spacing": spacing[cid],
             "stored_axes": a["stored_axes"], "piece_floor": floors, "cardiac_band": band, "meta": (split, cid)}
            for cid, img, lab, split in sorted(cases)]
    for job, (slices, stats) in run_jobs(jobs, int(a.get("workers", 3)), fn=slice_chd):
        ctx.stats.update(stats)
        split, cid = job["meta"]
        ctx.stats[f"cases:{split}"] += 1
        rel_case = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            f.pop("body_part", None)
            f["ct_window"] = f.pop("window")
            yield ctx.record(image, f"{rel_case}#axial{f['z']}", split, group_override=job["case"], **f)
