"""Vestibular-Schwannoma-SEG adapter (registry vestibular_schwannoma_seg; download_group vestibular_schwannoma_seg).

Layout (fetched 2026-11-26 through data_engine.download; fetch_config vestibular_schwannoma_seg) under
<raw> = /home/prachh/work/mmbu/raw/vestibular_schwannoma_seg:
  _fetch/tcia/VS-SEG-<nnn>/<SeriesInstanceUID>/   per patient one ceT1 ('t1_*') and one hrT2 ('t2_*') MR series (one DICOM
      file per axial slice) and two RTSTRUCT series, each with the fetcher's .done marker; only the 196 training and
      validation patients of the authors' split (fetch_lists/vestibular_schwannoma_seg_series.json). Seven patients have
      no ceT1 series and one no hrT2 series on TCIA (8 series fewer than the collection page counts).
  contours/vs_gk_<n>_t1/contours.json, contours/vs_gk_<n>_t2/contours.json   the authors' export of every structure in
      the frame of that patient's ceT1 / hrT2 image: structure_name, MR_SeriesInstanceUID (the image), the image each
      contour was drawn on (original_contour_created_on_image_name) and LPS_contour_points (closed planar polygons in
      DICOM patient coordinates, mm). These are the contours the authors rasterise (VS_Seg preprocessing/
      data_conversion.py, SlicerRT 'Planar contour' -> labelmap); the RTSTRUCT series hold the same structure sets and
      are not read. registration_matrices/ and the NBIA digest are not read.
Split: the authors' params/split_TCIA.csv is the official split (user ruling 2026-11-26, registry batch 4 item 4c):
training -> official_split 'train', validation -> 'val' (evaluation only: build_shards trains on official 'train'), test
-> never fetched, never read. The patient's split is decided from the fetch list (cross-checked against
_downloads/split_TCIA.csv when present) BEFORE any of its files is opened. Group = PatientID (one MR session per
patient); holdout = core's group hash keyed by the download group.
Labels (adapter_args.structures: structure_name -> registry native): the treated tumour carries several names across
patients ('TV', 'tv', 'TvT1', 'AN', 'an', 'Rt AN', 'tumour'; it is the first structure of every file that has one, as
the authors' converter assumes) and is the native 'TV'; 'Cochlea' / 'cochlea' is 'cochlea'. Every other structure
('Vol 2y', 'Vol2016', ... = other time points, 'Men' = a second lesion (meningioma), 'Modiolus', ...) is ignored and
counted (structure_ignored:<name>). Two structures of one file mapping to one native drop that native for the image.
Rasterisation, per image and structure, on the image's own grid:
  drawn   every contour lies on a slice plane of the image (|offset| <= aligned_tol_mm along the slice normal): the
          contours of each slice are filled together by the even-odd rule at pixel centres (a nested contour is a
          hole) on that slice only. This is the structure as the clinician drew it on this image.
  copied  the structure was drawn on the other sequence and copied into this frame by GammaPlan's co-registration, so its
          planes fall between this image's slices (offsets up to about half a slice). The planes (contours within
          0.1 mm along the normal) are filled on this grid as above, and each slice between two planes gets the
          shape-based interpolation of the two (signed distance maps blended linearly along the normal, inside where
          the blend is negative); slices up to half a plane step beyond the first / last plane take that plane (end
          caps), and a gap wider than 2.5 plane steps is not bridged. This approximates SlicerRT's planar contour ->
          closed surface -> labelmap conversion that the authors use; record field structure_source names the method
          per label.
  A contour that is not planar (spread along the normal > planar_tol_mm) drops the structure for that image (stats).
  8-connected pieces under speck_px are erased; a structure with < min_px pixels on a rendered slice is not labelled.
Label map: 1 = TV, 2 = cochlea (adapter_args.mask_values); the cochlea is painted last (overlap counted).
Slices: axial only. Candidates hold >= min_area labelled pixels; per image, each structure's largest cross-section plus
per_class_slices evenly spaced picks over its slices (organ_slices.per_class_picks, rarest structure first), at most
max_slices. msv_ok = the slice is some structure's largest cross-section.
Boxes: one box per structure and slice around all its pixels (one tumour, one cochlea), when it holds >= box_min_area px.
detection_ok only when the slice's boxes are exactly one TV box: only the treated side's cochlea is contoured, so a
cochlea slice is never a detection item (box- and mask-grounded only).
Display: radiological convention from ImageOrientationPatient (nsclc_radiomics.display_flips; non-axial series skipped);
square pixels; window per image from percentiles of the voxels above the image minimum (lo in mri_percentiles[0], hi in
mri_percentiles[1]), drawn with a generator seeded by (patient, sequence). Slice PNGs and label maps are written
atomically to <raw>/_derived/slices/<PatientID>/. Patients are processed by a process pool (adapter_args.workers,
capped at 4 here: shared node) and yielded in patient order.
"""
from __future__ import annotations

import bisect
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.nsclc_radiomics import display_flips, flip, rasterize_even_odd, slice_normal, to_pixels
from data_engine.adapters.custom.organ_slices import _write_png, erase_small, per_class_picks, run_jobs
from data_engine.adapters.generic import _square_pixels
from data_engine.guard import assert_not_quarantined

LISTS = Path(__file__).resolve().parents[2] / "fetch_lists"
PATIENT = re.compile(r"^VS-SEG-(\d{3})$")
SEQS = {"t1": ("ceT1", "t1_"), "t2": ("hrT2", "t2_")}
MAX_WORKERS = 4


def split_table(raw: Path) -> dict[str, str]:
    """PatientID -> 'train' | 'val' | 'test' from the fetch list; the downloaded split_TCIA.csv must agree."""
    lst = json.loads((LISTS / "vestibular_schwannoma_seg_series.json").read_text())
    table = {p: s for p, s in lst["patients"].items()}
    for p in lst["test_patients"]:
        table[p] = "test"
    csv_path = raw / "_downloads" / "split_TCIA.csv"
    if csv_path.exists():
        from data_engine.fetch_lists.vestibular_schwannoma_seg_series import parse_split
        if parse_split(csv_path.read_text()) != table:
            raise AdapterError("vestibular_schwannoma_seg: _downloads/split_TCIA.csv differs from the fetch list")
    return table


# ---- image ----------------------------------------------------------------------------------------------------------
def read_mr(series_dir: Path) -> dict:
    """One MR series -> {"vol" (z, rows, cols) float32 sorted along the slice normal, "ipp", "pos", "iop", "normal",
    "row_sp", "col_sp", "uid"} or {"error"}."""
    import pydicom
    slices, geo = [], None
    for p in sorted(series_dir.glob("*.dcm")):
        ds = pydicom.dcmread(p)
        if str(ds.get("Modality", "")) != "MR":
            return {"error": "non_mr_file"}
        ipp, iop, ps = ds.get("ImagePositionPatient"), ds.get("ImageOrientationPatient"), ds.get("PixelSpacing")
        if not (ipp and iop and ps and len(ipp) == 3 and len(iop) == 6 and len(ps) == 2):
            return {"error": "slice_without_geometry"}
        if int(ds.get("SamplesPerPixel", 1) or 1) != 1 or str(ds.get("PhotometricInterpretation", "")) != "MONOCHROME2":
            return {"error": "not_monochrome2"}
        g = (tuple(round(float(x), 4) for x in iop), round(float(ps[0]), 5), round(float(ps[1]), 5), int(ds.Rows),
             int(ds.Columns), str(ds.SeriesInstanceUID))
        if geo is None:
            geo = g
        elif g != geo:
            return {"error": "mixed_geometry"}
        arr = ds.pixel_array.astype(np.float32) * float(ds.get("RescaleSlope", 1) or 1) + \
            float(ds.get("RescaleIntercept", 0) or 0)
        slices.append(([float(x) for x in ipp], arr))
    if not slices:
        return {"error": "no_slices"}
    normal = slice_normal(geo[0])
    slices.sort(key=lambda s: float(np.dot(s[0], normal)))
    pos = np.array([float(np.dot(s[0], normal)) for s in slices])
    if len(pos) > 1 and float(np.diff(pos).min()) < 1e-3:
        return {"error": "duplicate_slice_position"}
    return {"vol": np.stack([s[1] for s in slices]), "ipp": [s[0] for s in slices], "pos": pos, "iop": list(geo[0]),
            "normal": normal, "row_sp": geo[1], "col_sp": geo[2], "uid": geo[5]}


# ---- contours -------------------------------------------------------------------------------------------------------
def _sdf(m: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    return ndimage.distance_transform_edt(~m) - ndimage.distance_transform_edt(m)


def blend(a: np.ndarray, b: np.ndarray, f: float, margin: int = 4) -> np.ndarray:
    """Shape-based interpolation between two plane masks at fraction f (0 -> a, 1 -> b), on their joint bounding box."""
    u = a | b
    if not u.any():
        return np.zeros_like(a)
    ys, xs = np.nonzero(u)
    y0, y1 = max(0, ys.min() - margin), min(a.shape[0], ys.max() + margin + 1)
    x0, x1 = max(0, xs.min() - margin), min(a.shape[1], xs.max() + margin + 1)
    ca, cb = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    if not ca.any() or not cb.any():                     # one side empty: keep the other, unblended
        out = np.zeros_like(a)
        out[y0:y1, x0:x1] = ca if f < 0.5 else cb
        return out
    s = (1.0 - f) * _sdf(ca) + f * _sdf(cb)
    out = np.zeros_like(a)
    out[y0:y1, x0:x1] = s < 0
    return out


def structure_masks(regions: list, geo: dict, shape: tuple[int, int], aligned_tol: float, planar_tol: float,
                    max_gap_steps: float = 2.5) -> tuple[dict[int, np.ndarray] | None, str]:
    """{slice index: bool mask} of one structure on one image, and 'drawn' | 'copied' (or None, reason)."""
    pos, normal = geo["pos"], geo["normal"]
    planes = []
    for reg in regions:
        p = np.asarray(reg, float).reshape(-1, 3)
        if len(p) < 3:
            continue
        d = p @ normal
        if float(d.max() - d.min()) > planar_tol:
            return None, "not_planar"
        planes.append((float(d.mean()), p))
    if not planes:
        return None, "no_contour"
    near = [int(np.argmin(np.abs(pos - z))) for z, _ in planes]
    if all(abs(pos[k] - z) <= aligned_tol for k, (z, _) in zip(near, planes)):
        polys = defaultdict(list)
        for k, (_, p) in zip(near, planes):
            polys[k].append(to_pixels(p, geo["ipp"][k], geo["iop"], geo["row_sp"], geo["col_sp"]))
        return {k: rasterize_even_odd(v, shape) for k, v in polys.items()}, "drawn"
    groups: list[list] = []                              # contour planes of the copied structure (within 0.1 mm)
    for z, p in sorted(planes, key=lambda t: t[0]):
        if groups and z - groups[-1][0] <= 0.1:
            groups[-1][1].append(p)
        else:
            groups.append([z, [p]])
    zs = [g[0] for g in groups]
    pm = []
    for z, ps in groups:
        k = int(np.argmin(np.abs(pos - z)))              # in-plane coordinates via the nearest slice (planes parallel)
        pm.append(rasterize_even_odd([to_pixels(p, geo["ipp"][k], geo["iop"], geo["row_sp"], geo["col_sp"]) for p in ps],
                                     shape))
    step = float(np.median(np.diff(zs))) if len(zs) > 1 else float(np.median(np.diff(pos))) if len(pos) > 1 else 1.0
    out = {}
    for k, zt in enumerate(pos):
        if zt < zs[0] - step / 2 - 1e-6 or zt > zs[-1] + step / 2 + 1e-6:
            continue
        if zt <= zs[0]:
            m = pm[0]
        elif zt >= zs[-1]:
            m = pm[-1]
        else:
            i = bisect.bisect_right(zs, zt) - 1
            za, zb = zs[i], zs[i + 1]
            if zb - za > max_gap_steps * step:           # a gap is not bridged: nearest plane within half a step only
                j = i if zt - za <= zb - zt else i + 1
                if abs(zt - zs[j]) > step / 2:
                    continue
                m = pm[j]
            else:
                m = blend(pm[i], pm[i + 1], (zt - za) / (zb - za))
        if m.any():
            out[k] = m
    return out, "copied"


# ---- one patient ----------------------------------------------------------------------------------------------------
def process_patient(job: dict) -> tuple[list[dict], dict]:
    st: Counter = Counter()
    p = job["params"]
    names = p["structures"]
    values = {int(k): v for k, v in p["mask_values"].items()}
    value_of = {v: k for k, v in values.items()}
    out = []
    for seq, (seq_name, prefix) in SEQS.items():
        cpath = Path(job["contours"]) / f"vs_gk_{job['n']}_{seq}" / "contours.json"
        if not cpath.exists():
            st[f"skip_image:no_contours_{seq}"] += 1
            continue
        structs = json.loads(cpath.read_text())
        uids = {s.get("MR_SeriesInstanceUID") for s in structs}
        if len(uids) != 1 or {s.get("PatientID") for s in structs} != {job["patient"]}:
            st["skip_image:contours_name_several_images_or_patients"] += 1
            continue
        uid = uids.pop()
        sdir = Path(job["pdir"]) / uid
        done = sdir / ".done"
        if not done.exists():
            st[f"skip_image:{seq_name}_series_not_on_disk"] += 1      # e.g. the 7 patients without a ceT1 series
            continue
        meta = json.loads(done.read_text())
        if meta.get("Modality") != "MR" or prefix not in (meta.get("SeriesDescription") or ""):
            st["skip_image:contours_reference_other_sequence"] += 1
            continue
        geo = read_mr(sdir)
        if "error" in geo:
            st[f"skip_image:{geo['error']}"] += 1
            continue
        flips = display_flips(geo["iop"])
        if flips is None:
            st["skip_image:non_axial"] += 1
            continue
        vol = geo["vol"]
        shape = vol.shape[1:]
        chosen: dict[str, list] = defaultdict(list)
        for s in structs:
            nat = names.get(s.get("structure_name"))
            if nat is None:
                st[f"structure_ignored:{s.get('structure_name')}"] += 1
                continue
            chosen[nat].append(s)
        lab = np.zeros(vol.shape, np.uint8)
        source = {}
        for nat in sorted(chosen, key=lambda n: value_of[n]):           # TV first, cochlea painted last
            if len(chosen[nat]) > 1:
                st[f"skip_structure:several_named_{nat}"] += 1
                continue
            masks, how = structure_masks(chosen[nat][0]["LPS_contour_points"], geo, shape, p["aligned_tol_mm"],
                                         p["planar_tol_mm"])
            if masks is None:
                st[f"skip_structure:{how}"] += 1
                continue
            st[f"structure_{how}:{nat}:{seq_name}"] += 1
            source[nat] = how
            v = value_of[nat]
            for k, m in masks.items():
                if (lab[k][m] != 0).any():
                    st["overlap_px"] += int((lab[k][m] != 0).sum())
                lab[k][m] = v
        if not source:
            st["skip_image:no_labelled_structure"] += 1
            continue
        speck = int(p.get("speck_px", 3))
        min_px = int(p.get("min_px", 10))
        area = {}
        for v in values:
            a = np.array([int((lab[k] == v).sum()) for k in range(lab.shape[0])])
            if a.any():
                area[v] = np.where(a >= min_px, a, 0)
        fg = sum(area.values()) if area else np.zeros(lab.shape[0], int)
        cands = {k for k in range(lab.shape[0]) if fg[k] >= int(p.get("min_area", 10))}
        picks, firsts = per_class_picks(area, cands, int(p.get("per_class_slices", 3)), int(p.get("max_slices", 8)))
        rng = random.Random(f"vestibular_schwannoma_seg::{job['patient']}::{seq}")
        sample = vol[vol > vol.min()][::7]
        if sample.size == 0:
            st["skip_image:constant"] += 1
            continue
        lo = float(np.percentile(sample, rng.uniform(*p["mri_percentiles"][0])))
        hi = float(np.percentile(sample, rng.uniform(*p["mri_percentiles"][1])))
        hi = hi if hi > lo else lo + 1.0
        st[f"images_used:{seq_name}"] += 1
        for k in picks:
            img8 = (np.clip((vol[k] - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)
            img8, lab2d = flip(img8, *flips), flip(lab[k].astype(np.int32), *flips)
            img8, lab2d = _square_pixels(img8, lab2d, row_sp=geo["row_sp"], col_sp=geo["col_sp"])
            lab2d = erase_small(np.asarray(lab2d, np.int32), {}, speck)          # specks: pieces under speck_px
            for v in [int(v) for v in np.unique(lab2d) if v]:
                if int((lab2d == v).sum()) < min_px:                          # too small to outline: not labelled
                    lab2d[lab2d == v] = 0
                    st[f"unlabelled_small:{values[v]}"] += 1
            present = [int(v) for v in np.unique(lab2d) if v]
            if not present:
                st["skip_slice:empty_after_resample"] += 1
                continue
            boxes, box_labels = [], []
            for v in present:
                ys, xs = np.nonzero(lab2d == v)
                if len(ys) < int(p.get("box_min_area", 9)):
                    st[f"unboxed_small:{values[v]}"] += 1
                    continue
                boxes.append([float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)])
                box_labels.append(values[v])
            labels = sorted(values[v] for v in present)
            stem = f"{job['patient']}_{seq_name}_axi{k:03d}"
            ipath = Path(job["out_dir"]) / job["patient"] / f"{stem}.png"
            mpath = Path(job["out_dir"]) / job["patient"] / f"{stem}_mask.png"
            _write_png(img8, ipath)
            _write_png(lab2d.astype(np.uint8), mpath)
            out.append({"image": str(ipath), "mask": str(mpath), "relpath": f"_fetch/tcia/{job['patient']}/{uid}#axial{k:03d}",
                        "labels": labels, "mask_values": {str(v): values[v] for v in present}, "mask_labels": labels,
                        "boxes": boxes, "box_labels": box_labels, "size": [int(lab2d.shape[1]), int(lab2d.shape[0])],
                        "detection_ok": box_labels == ["TV"] and labels == ["TV"], "msv_ok": k in firsts,
                        "sequence": seq_name, "z": int(k), "window": [round(lo, 3), round(hi, 3)],
                        "pixel_mm": round(min(geo["row_sp"], geo["col_sp"]), 4),
                        "slice_mm": round(float(np.median(np.diff(geo["pos"]))) if len(geo["pos"]) > 1 else 0.0, 4),
                        "structure_source": {values[v]: source[values[v]] for v in present}})
    return out, dict(st)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    params = {k: a[k] for k in ("structures", "mask_values", "aligned_tol_mm", "planar_tol_mm", "mri_percentiles")}
    params.update({k: a[k] for k in ("speck_px", "min_px", "min_area", "per_class_slices", "max_slices", "box_min_area")
                   if k in a})
    if set(params["structures"].values()) != natives or set(params["mask_values"].values()) != natives:
        raise AdapterError("vestibular_schwannoma_seg: structures / mask_values must map onto the registry natives")
    split = split_table(ctx.raw)
    root = ctx.raw / a.get("root", "_fetch/tcia")
    out_dir = ctx.raw / "_derived" / "slices"
    jobs = []
    for pdir in sorted(root.iterdir()) if root.is_dir() else []:
        m = PATIENT.match(pdir.name)
        if not pdir.is_dir() or not m:
            continue
        s = split.get(pdir.name, "unknown")                  # decided before any file of the patient is opened
        if not ctx.usable(s):
            continue
        jobs.append({"patient": pdir.name, "n": int(m.group(1)), "pdir": str(pdir), "split": s,
                     "contours": str(ctx.raw / a.get("contours_dir", "contours")), "out_dir": str(out_dir),
                     "params": params})
    workers = min(MAX_WORKERS, int(a.get("workers", 4)))
    for job, (recs, st) in run_jobs(jobs, workers, fn=process_patient):
        ctx.stats.update(st)
        ctx.stats["patients:" + job["split"]] += 1
        for f in recs:
            rel = f.pop("relpath")
            image = Path(f.pop("image"))
            yield ctx.record(image, rel, job["split"], group_override=job["patient"], count=None, **f)
