"""UT-EndoMRI adapter (registry ut_endomri_pelvic_organs; download_group ut_endomri).

Source: the record's archive UT-EndoMRI.zip (Zenodo 15750762), placed unchanged in <raw>/_downloads/ (bytes and md5 = the
Zenodo record JSON). The members are READ IN PLACE from the archive and never extracted: when the member list was reviewed
(2026-12-01) the raw staging budget (400 GB) was already exceeded, and reading in place writes nothing but the rendered
slices. A member is read only when it passes the group's reviewed extract rules (fetch_config ut_endomri.extract,
manual_reviewed: true; the same matcher as an extraction, data_engine.download._excluded), so the RAovSeg development
subjects D2-000 to D2-037 are never opened (user condition of the 2026-12-01 approval); a D2 member numbered 000-037 that
passes the rules stops the run before anything is read (adapter_args.never_use_d2, a second guard).

Layout (verified 2026-12-01 on the central directory and the NIfTI headers; registry adapter_args.layout):
  UT-EndoMRI/D1_MHS/D1-<nnn>/D1-<nnn>_{T2,T1FS}.nii.gz           Dataset 1 (Memorial Hermann, 15 sites; 51 subjects)
  UT-EndoMRI/D1_MHS/D1-<nnn>/D1-<nnn>_{ut,ov,em}_r<1-3>.nii.gz   one binary mask per structure and rater ('ut_re3' in
                                                                 D1-026 is rater 3's uterus); values 0/1 (three masks
                                                                 also use 2, read as the structure)
  UT-EndoMRI/D2_TCPW/D2-<nnn>/D2-<nnn>_{T1,T1FS,T2,T2FS}.nii.gz  Dataset 2 (Texas Children's, one Philips 1.5 T scanner)
  UT-EndoMRI/D2_TCPW/D2-<nnn>/D2-<nnn>_{ut,ov,em,cy}.nii.gz      single-rater masks, values 0/1
  'pat' (D2-068, D2-069: their only image) is not a documented sequence and is never rendered (stats).
Every image is an axial acquisition. A mask lives on the voxel grid (shape and affine) of the series it was contoured on,
and in Dataset 1 that series is often not in the release (its grid matches no image of the subject): such a mask is
never resampled onto another series (different slices, patient motion between series), it is skipped and counted.
Structures: one mask per structure and subject. Dataset 1: the first rater in rater_priority (3, 2, 1: rater 3 contoured
nearly every subject, so one rater's style dominates) whose mask lies on an image grid of the subject. Dataset 2: its
single rater. The chosen masks are grouped by grid; each grid is rendered from ONE image on it: Dataset 2 prefers T2FS
(the contouring sequence, data article) then T2, T1FS, T1; Dataset 1 prefers T2 for a grid holding the uterus or ovary
(contoured on T2 first) and T1FS for a grid holding only endometriomas (contoured on T1FS first). Masks merge into one
label map in paint_order (uterus, ovary, cyst, endometrioma): a lesion inside an ovary keeps the lesion value (overlap
voxels counted in stats).
Splits: no official split for the subjects used (D1, and D2-038 to D2-080), so every record is official 'train'. Group:
the subject folder (D1-<nnn> / D2-<nnn>; the raters of a Dataset 1 subject stay together); holdout by core's group hash
under download_group ut_endomri.
Slices: volumes and label maps are reoriented to RAS (nibabel as_closest_canonical) and axial slices are shown in
radiological convention (generic._display: anterior up, patient right on the viewer's left) at square pixels. Per
class present (>= mask_min_px on a slice): its largest axial section plus per_class_slices more, capped at max_slices per
rendered volume (rarest classes first; organ_slices.per_class_picks); candidates need >= min_area labelled px. Pieces of
a class under mask_min_px px are erased on the rendered slice; boxes per box_rules (organ_slices.class_boxes: uterus one
union box, ovary up to two instances, lesions one box per piece); detection_ok with 1..max_boxes boxes. msv_ok = some
class's largest section. MRI window: one percentile window per rendered volume (seeded by subject and sequence).
Records carry the sequence, the Dataset 1 rater per structure and the Dataset 1 scanner (SiteScannerInfo.csv).
"""
from __future__ import annotations

import csv
import gzip
import io
import random
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import _write_png, class_boxes, erase_small, per_class_picks, run_jobs
from data_engine.adapters.generic import _display, _square_pixels
from data_engine.guard import assert_not_quarantined

MEMBER = re.compile(r"^UT-EndoMRI/(?P<ds>D1_MHS|D2_TCPW)/(?P<sid>D(?P<d>[12])-(?P<n>\d{3}))/(?P=sid)_"
                    r"(?P<kind>T1|T1FS|T2|T2FS|pat|(?P<st>ut|ov|em|cy|cds)(?:_re?(?P<r>[1-3]))?)\.nii\.gz$")
SEQUENCES = ("T1", "T1FS", "T2", "T2FS")
D2_ID = re.compile(r"D2-(\d{3})")
GZIP = b"\x1f\x8b"


def member_rules() -> dict:
    """The group's reviewed extract rules (fetch_config ut_endomri.extract)."""
    from data_engine.fetchers import load_config
    return (load_config().get("ut_endomri") or {}).get("extract") or {}


def readable_members(names: list[str], rules: dict, never_d2: tuple[int, int], stats: Counter) -> list[str]:
    """Member names the adapter may open: those an extraction under the reviewed rules would write. Decided on names
    only, before any member is read; a development subject that passes the rules stops the run."""
    from data_engine.download import _excluded
    if rules.get("manual_reviewed") is not True:
        raise AdapterError("fetch_config ut_endomri.extract.manual_reviewed is not true: the member list is not reviewed")
    exclude = list(rules.get("exclude") or ())
    lo, hi = never_d2
    out = []
    for n in names:
        if n.endswith("/"):
            continue
        if _excluded(n, exclude):
            stats["members_not_read:extract_rules"] += 1
            continue
        m = D2_ID.search(n)
        if m and lo <= int(m.group(1)) <= hi:
            raise AdapterError(f"{n}: a RAovSeg development subject (D2-{lo:03d}..D2-{hi:03d}) passes the extract rules")
        out.append(n)
    return out


def read_nifti(z: zipfile.ZipFile, name: str):
    import nibabel as nib
    data = z.read(name)
    if data[:2] == GZIP:
        data = gzip.decompress(data)
    return nib.Nifti1Image.from_bytes(data)


def read_header(z: zipfile.ZipFile, name: str):
    """(shape, affine) from the first 352 bytes of the (gzipped) NIfTI-1 member; nothing else is decompressed."""
    import nibabel as nib
    with z.open(name) as raw:
        head = raw.read(2)
    with z.open(name) as raw:
        if head == GZIP:
            with gzip.GzipFile(fileobj=raw) as g:
                b = g.read(352)
        else:
            b = raw.read(352)
    h = nib.Nifti1Header.from_fileobj(io.BytesIO(b))
    return tuple(int(s) for s in h.get_data_shape()), h.get_best_affine()


def same_grid(a, b, atol: float) -> bool:
    return a[0][:3] == b[0][:3] and len(a[0]) == len(b[0]) and np.allclose(a[1], b[1], atol=atol)


def plan_subject(z: zipfile.ZipFile, subj: dict, p: dict, stats: Counter) -> list[dict]:
    """Choose one mask per structure (on an image grid of the subject) and one image per grid: [{image, sequence,
    masks: {structure: (member, rater)}}]."""
    grids = {name: read_header(z, name) for name in list(subj["images"].values()) + [m for r in subj["masks"].values()
                                                                                      for m in r.values()]}
    atol = float(p["grid_atol"])
    chosen = {}
    for st, by_rater in sorted(subj["masks"].items()):
        order = [r for r in p["rater_priority"] if r in by_rater] if subj["dataset"] == "D1" else [None]
        for r in order:
            name = by_rater[r]
            if any(same_grid(grids[name], grids[img], atol) for img in subj["images"].values()):
                chosen[st] = (name, r)
                break
        else:
            stats[f"skip:mask_off_image_grids:{subj['dataset']}:{st}"] += 1
            continue
        if subj["dataset"] == "D1" and r != order[0]:
            stats[f"rater_fallback:{st}:r{order[0]}->r{r}"] += 1
    plans: list[dict] = []
    for st, (name, r) in sorted(chosen.items()):
        for pl in plans:
            if same_grid(grids[name], pl["grid"], atol):
                pl["masks"][st] = (name, r)
                break
        else:
            plans.append({"grid": grids[name], "masks": {st: (name, r)}})
    out = []
    for pl in plans:
        on_grid = [s for s, img in subj["images"].items() if same_grid(grids[img], pl["grid"], atol)]
        if subj["dataset"] == "D2":
            pref = p["sequence_priority"]["D2"]
        elif {"ut", "ov"} & set(pl["masks"]):
            pref = p["sequence_priority"]["D1"]
        else:
            pref = p["sequence_priority"]["D1_lesion_only"]
        seq = next((s for s in pref if s in on_grid), None)
        if seq is None:
            raise AdapterError(f"{subj['sid']}: images {sorted(on_grid)} on a mask grid, none in sequence_priority {pref}")
        out.append({"image": subj["images"][seq], "sequence": seq, "masks": pl["masks"]})
        stats[f"volumes:{subj['dataset']}:{seq}"] += 1
    return out


def slice_subject(job: dict) -> tuple[list[dict], dict]:
    """Worker: one subject -> axial slice records (image/mask paths + fields), stats. Opens the archive itself."""
    import nibabel as nib
    p = job["params"]
    stats: Counter = Counter()
    out = []
    values = {int(k): v for k, v in p["values"].items()}
    code = {st: int(v) for st, v in p["structure_values"].items()}
    code_of = {v: st for st, v in code.items()}
    with zipfile.ZipFile(job["archive"]) as z:
        for plan in plan_subject(z, job["subject"], p, stats):
            img = read_nifti(z, plan["image"])
            if len(img.shape) != 3:
                stats["skip:not_3d"] += 1
                continue
            lab = np.zeros(img.shape, np.int16)
            for st in p["paint_order"]:
                if st not in plan["masks"]:
                    continue
                m = np.asanyarray(read_nifti(z, plan["masks"][st][0]).dataobj)
                if m.shape != img.shape:
                    raise AdapterError(f"{plan['masks'][st][0]}: shape {m.shape} != image {img.shape}")
                if m.dtype.kind == "f" and not np.array_equal(m, np.round(m)):
                    raise AdapterError(f"{plan['masks'][st][0]}: non-integer mask values")
                if int(np.min(m)) < 0 or int(np.max(m)) > 2:
                    raise AdapterError(f"{plan['masks'][st][0]}: mask values outside 0..2")
                on = m > 0
                under = lab[on]
                under = under[under > 0]
                stats["overlap_voxels_repainted"] += int(under.size)
                for v, c in zip(*np.unique(under, return_counts=True)):
                    stats[f"overlap_voxels:{st}_over_{code_of[int(v)]}"] += int(c)
                lab[on] = code[st]
            vol = nib.as_closest_canonical(nib.Nifti1Image(np.asanyarray(img.dataobj), img.affine))
            seg = nib.as_closest_canonical(nib.Nifti1Image(lab, img.affine))
            data = np.asanyarray(vol.dataobj).astype(np.float32)
            lab = np.asanyarray(seg.dataobj).astype(np.int16)
            zooms = [float(x) for x in vol.header.get_zooms()[:3]]
            if int(np.argmax(zooms)) != 2:
                stats["skip:not_axial"] += 1
                continue
            nv = max(values) + 1
            counts = np.stack([np.bincount(np.ascontiguousarray(lab[:, :, k]).ravel(), minlength=nv)[:nv]
                               for k in range(lab.shape[2])])                              # [z, value]
            min_px = int(p["mask_min_px"])
            area = {v: np.where(counts[:, v] >= min_px, counts[:, v], 0) for v in values if counts[:, v].any()}
            cands = {k for k in range(lab.shape[2]) if counts[k, 1:].sum() >= p["min_area"]}
            picks, firsts = per_class_picks(area, cands, p["per_class_slices"], p["max_slices"])
            rng = random.Random(f"ut_endomri::{job['subject']['sid']}::{plan['sequence']}")
            vmin = float(data.min())
            sample = data[data > vmin][::7]
            if sample.size == 0:
                stats["skip:blank_volume"] += 1
                continue
            lo = float(np.percentile(sample, rng.uniform(*p["mri_percentiles"][0])))
            hi = float(np.percentile(sample, rng.uniform(*p["mri_percentiles"][1])))
            hi = hi if hi > lo else lo + 1.0
            member = plan["image"]
            stem_dir = Path(job["out_dir"]) / job["subject"]["sid"]
            for k in picks:
                img2d = _display(data[:, :, k])
                lab2d = _display(lab[:, :, k]).astype(np.int32)
                img8 = (np.clip((img2d - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)
                img8, lab2d = _square_pixels(np.ascontiguousarray(img8), np.ascontiguousarray(lab2d),
                                             row_sp=zooms[1], col_sp=zooms[0])
                lab2d = erase_small(lab2d.astype(np.int32), {}, min_px)
                present = [int(v) for v in np.unique(lab2d) if v]
                if not present:
                    stats["skip:empty_slice"] += 1
                    continue
                boxes, box_labels, complete = [], [], True
                for v in present:
                    bs, status = class_boxes(lab2d == v, p["box_rules"].get(values[v], "union"), p["box_min_area"])
                    if status == "small":
                        complete = False
                        stats[f"unboxed_small:{values[v]}"] += 1
                    boxes += bs
                    box_labels += [values[v]] * len(bs)
                names = sorted(values[v] for v in present)
                stem = f"{job['subject']['sid']}_{plan['sequence']}_axi{k:04d}"
                ipath, mpath = stem_dir / f"{stem}.png", stem_dir / f"{stem}_mask.png"
                _write_png(img8, ipath)
                _write_png(lab2d.astype(np.uint8), mpath)
                out.append({"image": str(ipath), "mask": str(mpath), "member": member, "z": int(k),
                            "mask_values": {str(v): values[v] for v in present}, "mask_labels": names, "labels": names,
                            "boxes": boxes, "box_labels": box_labels, "count": None,
                            "size": [int(lab2d.shape[1]), int(lab2d.shape[0])],
                            "detection_ok": bool(complete and boxes and len(boxes) <= p["max_boxes"]),
                            "msv_ok": k in firsts, "sequence": plan["sequence"], "source_dataset": job["subject"]["ds"],
                            "raters": ({values[v]: f"r{plan['masks'][code_of[v]][1]}" for v in present}
                                       if job["subject"]["dataset"] == "D1" else None),
                            "scanner": job["subject"].get("scanner"),
                            "mri_window": [round(lo, 3), round(hi, 3)],
                            "pixel_mm": round(min(zooms[0], zooms[1]), 4), "slice_mm": round(zooms[2], 4)})
            stats["volumes_sliced"] += 1
    stats["subjects_sliced"] += 1
    return out, dict(stats)


def params(ctx: Context) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    inv = {v: k for k, v in values.items()}
    structures = dict(a["structures"])                     # file-name code -> native label
    return {"values": {str(k): v for k, v in values.items()},
            "structure_values": {st: inv[native] for st, native in structures.items()},
            "paint_order": list(a["paint_order"]), "rater_priority": [int(r) for r in a["rater_priority"]],
            "sequence_priority": {k: list(v) for k, v in a["sequence_priority"].items()},
            "grid_atol": float(a.get("grid_atol", 1e-3)),
            "per_class_slices": int(a.get("per_class_slices", 2)), "max_slices": int(a.get("max_slices", 10)),
            "min_area": int(a.get("min_area", 30)), "mask_min_px": int(a.get("mask_min_px", 16)),
            "box_min_area": int(a.get("box_min_area", 16)), "max_boxes": int(a.get("max_boxes", 10)),
            "box_rules": dict(a.get("box_rules") or {}),
            "mri_percentiles": [list(map(float, x)) for x in a.get("mri_percentiles", [[0.0, 1.0], [99.0, 99.9]])]}


def scanners(path: Path) -> dict[str, str]:
    """Dataset 1 subject -> 'MR Scanner' from SiteScannerInfo.csv ('unknown' rows and missing subjects: no entry)."""
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["ID"].strip(): r["MR Scanner"].strip() for r in csv.DictReader(f)
                if r.get("ID") and (r.get("MR Scanner") or "").strip().lower() not in ("", "unknown")}


def subjects(names: list[str], ctx: Context, structures: dict) -> dict[str, dict]:
    subj: dict[str, dict] = {}
    for n in names:
        m = MEMBER.match(n)
        if not m:
            ctx.stats["members_ignored:not_a_volume"] += 1          # UT-EndoMRI/README.md
            continue
        s = subj.setdefault(m["sid"], {"sid": m["sid"], "ds": m["ds"], "dataset": f"D{m['d']}", "images": {},
                                       "masks": {}})
        kind = m["kind"]
        if kind in SEQUENCES:
            s["images"][kind] = n
        elif kind == "pat":
            ctx.stats["members_ignored:undocumented_sequence_pat"] += 1
        elif m["st"] not in structures:
            ctx.stats[f"members_ignored:no_label:{m['st']}"] += 1
        else:
            rater = int(m["r"]) if m["r"] else None
            if (s["dataset"] == "D1") != (rater is not None):
                raise AdapterError(f"{n}: rater suffix {'missing' if rater is None else 'unexpected'} for {s['dataset']}")
            if rater in s["masks"].setdefault(m["st"], {}):
                raise AdapterError(f"{n}: a second {m['st']} mask of rater {rater}")
            s["masks"][m["st"]][rater] = n
    return subj


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    archive = ctx.raw / a.get("archive", "_downloads/UT-EndoMRI.zip")
    assert_not_quarantined(archive)
    p = params(ctx)
    lo, hi = (int(x) for x in a["never_use_d2"])
    with zipfile.ZipFile(archive) as z:
        names = readable_members([i.filename for i in z.infolist()], member_rules(), (lo, hi), ctx.stats)
    scan = scanners(ctx.raw / a.get("site_scanner_csv", "_downloads/SiteScannerInfo.csv"))
    jobs = []
    for sid, s in sorted(subjects(names, ctx, dict(a["structures"])).items()):
        split = ctx.official_split(f"{s['ds']}/{sid}")             # no official split for the subjects used: 'train'
        if not ctx.usable(split):
            continue
        if not s["images"] or not s["masks"]:
            ctx.stats[f"skip:subject_without_{'image' if not s['images'] else 'mask'}:{s['dataset']}"] += 1
            continue
        if s["dataset"] == "D1":
            s["scanner"] = scan.get(sid)
        jobs.append({"subject": s, "split": split, "params": p, "archive": str(archive),
                     "out_dir": str(ctx.raw / "_derived" / "slices")})
    for job, (slices, stats) in run_jobs(jobs, int(a.get("workers", 4)), slice_subject):
        ctx.stats.update(stats)
        ctx.stats[f"subjects:{job['subject']['dataset']}"] += 1
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            member = f.pop("member")
            yield ctx.record(image, f"{member}#axial{f['z']}", job["split"], group_override=job["subject"]["sid"], **f)
