"""FedBCa adapter (registry fedbca_muscle_invasion; download_group fedbca).

Layout (Zenodo 13622759 FedBCa.rar, extracted 2026-11-26 by data_engine.download with the member list
fetch_lists/fedbca_members.json: all 500 files, since the release has no split) under <raw> = /home/prachh/work/mmbu/raw/fedbca:
  Center<k>/Center<k>/T2WI/<case>.nii.gz            one axial T2-weighted bladder volume per case (221: 119 / 47 / 24 / 31)
  Center<k>/Center<k>/Annotation/<case>[_<j>].nii.gz one binary tumour mask per tumour on that case's grid (275); several
                                                    tumours of one case are <case>_1, <case>_2, ...
  Center<k>/Center<k>/Center<k>_label.xlsx          one row per tumour: label (0 / 1), the image and mask file names
                                                    (centres 2-4: image_name, mask_name; centre 1: image, mask_new), age,
                                                    gender, pathological T stage and grade, tumour number.
Split: no official split (no member, folder or spreadsheet column names one; registry batch 4 item 4d), so every case is
official 'train'; holdout = core's group hash keyed by the download group.
Group (item 4d): the image stem the mask row points to ('Center<k>/<case>': the tumours of one case share its image),
merged with every voxel-identical image of the same centre (smallest stem kept; stats group_merged_identical). Two
different scans of one patient cannot be linked: the release discloses no patient IDs.
Labels: the spreadsheet 'label' through adapter_args.label_values (0 -> NMIBC, 1 -> MIBC). Checked on every row against
the pathological T stage (Ta / T1 = non-muscle-invasive, T2-T4 = muscle-invasive): a disagreement drops the row
(stats label_t_stage_mismatch); 2026-11-26 all 275 agree and the totals equal the descriptor's Table 1 (NMIBC 190, MIBC
85). A row whose mask or image is missing, or whose mask is empty or on another grid, is dropped (stats).
Slices: volumes reoriented to RAS (nibabel as_closest_canonical) and shown as axial slices in radiological convention
(generic._display), square pixels. Candidates hold >= min_area px of some tumour; per case, each tumour's largest cross-
section plus per_class_slices evenly spaced picks over its slices (organ_slices.per_class_picks over the tumours), at most
max_slices. Per slice: label map with one value per class (mask_values {1: NMIBC, 2: MIBC}); mask_labels / box_labels
per tumour present (>= min_px px after erasing 8-connected specks < speck_px); one box per tumour around all its pixels
on the slice (>= box_min_area px). labels = every class among ALL the case's tumours, so a case with tumours of both
classes never gives an ungrounded item (ungrounded classification needs exactly one label). detection_ok = every tumour
on the slice is boxed (the entry has no detection task). msv_ok = some tumour's largest cross-section.
Window: per case, percentiles of the voxels above the volume minimum (lo in mri_percentiles[0], hi in [1]) drawn with a
generator seeded by the case. Slice PNGs and label maps are written atomically to <raw>/_derived/slices/Center<k>/.
Cases are processed by a process pool (adapter_args.workers, capped at 4: shared node) and yielded in case order.
"""
from __future__ import annotations

import hashlib
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import _write_png, erase_small, per_class_picks, run_jobs
from data_engine.adapters.generic import _display, _square_pixels
from data_engine.guard import assert_not_quarantined

MAX_WORKERS = 4
NON_INVASIVE, INVASIVE = {"Ta", "Tis", "T1"}, {"T2", "T3", "T4"}
_M = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PR = "http://schemas.openxmlformats.org/package/2006/relationships"


def _col(ref: str | None, fallback: int) -> int:
    if not ref:
        return fallback
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path: Path) -> list[dict[str, str]]:
    """Rows of the first worksheet as {header: cell text}: shared/inline strings and numbers, stripped."""
    with zipfile.ZipFile(path) as z:
        sheet = ET.fromstring(z.read("xl/workbook.xml")).findall(f"{{{_M}}}sheets/{{{_M}}}sheet")[0]
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels")).findall(f"{{{_PR}}}Relationship")
        target = next(r.get("Target") for r in rels if r.get("Id") == sheet.get(f"{{{_R}}}id"))
        part = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = ["".join(t.text or "" for t in si.iter(f"{{{_M}}}t"))
                      for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{{{_M}}}si")]
        rows = []
        for r in ET.fromstring(z.read(part)).iter(f"{{{_M}}}row"):
            cells: dict[int, str] = {}
            for c in r.findall(f"{{{_M}}}c"):
                t, v = c.get("t"), c.find(f"{{{_M}}}v")
                if t == "s":
                    val = shared[int(v.text)]
                elif t == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter(f"{{{_M}}}t"))
                else:
                    val = v.text if v is not None else ""
                cells[_col(c.get("r"), max(cells, default=-1) + 1)] = (val or "").strip()
            if cells:
                rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
    if not rows:
        return []
    header = rows[0]
    return [dict(zip(header, row + [""] * (len(header) - len(row)))) for row in rows[1:]]


def _int_text(v: str) -> str:
    try:
        f = float(v)
    except ValueError:
        return v.strip()
    return str(int(f)) if f.is_integer() else v.strip()


def centre_rows(base: Path, centre: int, label_values: dict[str, str], stats: Counter) -> list[dict]:
    """Usable tumour rows of one centre's sheet: {image, mask, label (native), t_stage}."""
    rows = read_xlsx(base / f"Center{centre}_label.xlsx")
    if not rows:
        raise AdapterError(f"fedbca: Center{centre}_label.xlsx is empty")
    head = set(rows[0])
    img_col = "image" if "image" in head else "image_name"
    mask_col = "mask_new" if "mask_new" in head else "mask_name"
    for need in ("label", img_col, mask_col, "Pathological T stage"):
        if need not in head:
            raise AdapterError(f"fedbca: Center{centre}_label.xlsx has no column {need!r}")
    out = []
    for r in rows:
        raw_label, img, mask, ts = _int_text(r["label"]), r[img_col].strip(), r[mask_col].strip(), r["Pathological T stage"].strip()
        if not raw_label and not img and not mask:
            stats["sheet_blank_rows"] += 1
            continue
        if raw_label not in label_values:
            raise AdapterError(f"fedbca: Center{centre} label value {raw_label!r} not in label_values")
        native = label_values[raw_label]
        if native is None:
            stats[f"skip_row:label_{raw_label}_unmapped"] += 1
            continue
        if not re.fullmatch(r"\d{2,3}\.nii\.gz", img) or not re.fullmatch(r"\d{2,3}(?:_\d{1,2})?\.nii\.gz", mask) or \
                mask.split(".")[0].split("_")[0] != img.split(".")[0]:
            stats["skip_row:bad_file_names"] += 1
            continue
        expect = "MIBC" if ts in INVASIVE else "NMIBC" if ts in NON_INVASIVE else None
        if expect is None or expect != native:
            stats["skip_row:label_t_stage_mismatch"] += 1
            continue
        out.append({"image": img, "mask": mask, "label": native, "t_stage": ts})
    return out


def volume_digest(path: Path) -> str:
    import nibabel as nib
    a = np.ascontiguousarray(np.asanyarray(nib.load(str(path)).dataobj))
    return hashlib.sha1(str(a.shape).encode() + str(a.dtype).encode() + a.tobytes()).hexdigest()


def process_case(job: dict) -> tuple[list[dict], dict]:
    import nibabel as nib
    from nibabel.orientations import apply_orientation, io_orientation
    st: Counter = Counter()
    p = job["params"]
    values = {int(k): v for k, v in p["mask_values"].items()}
    value_of = {v: k for k, v in values.items()}
    raw_img = nib.load(job["image"])
    img = nib.as_closest_canonical(raw_img)
    data = np.asanyarray(img.dataobj).astype(np.float32)
    if data.ndim != 3:
        st["skip_case:not_3d"] += 1
        return [], dict(st)
    ornt = io_orientation(raw_img.affine)                 # the image's reorientation, applied to its masks too
    tumours = []
    for t in job["tumours"]:
        mk = nib.load(t["mask"])
        # same grid: the masks store the image's affine as a qform (quaternion precision, up to 5e-4 off the image's
        # sform), so the raw affines are compared, and each mask is reoriented exactly like its image
        if mk.shape != raw_img.shape or not np.allclose(mk.affine, raw_img.affine, atol=1e-3):
            st["skip_tumour:grid_mismatch"] += 1
            continue
        m = apply_orientation(np.asanyarray(mk.dataobj), ornt) != 0
        if not m.any():
            st["skip_tumour:empty_mask"] += 1
            continue
        tumours.append({**t, "m": m})
    if not tumours:
        st["skip_case:no_tumour"] += 1
        return [], dict(st)
    zooms = [float(z) for z in img.header.get_zooms()[:3]]
    min_area = int(p.get("min_area", 20))
    area = {i: np.where(t["m"].sum(axis=(0, 1)) >= min_area, t["m"].sum(axis=(0, 1)), 0) for i, t in enumerate(tumours)}
    area = {i: a for i, a in area.items() if a.any()}
    cands = {int(z) for a in area.values() for z in np.nonzero(a)[0]}
    picks, firsts = per_class_picks(area, cands, int(p.get("per_class_slices", 2)), int(p.get("max_slices", 6)))
    rng = random.Random(f"fedbca::{job['case']}")
    sample = data[data > data.min()][::7]
    if sample.size == 0:
        st["skip_case:constant"] += 1
        return [], dict(st)
    lo = float(np.percentile(sample, rng.uniform(*p["mri_percentiles"][0])))
    hi = float(np.percentile(sample, rng.uniform(*p["mri_percentiles"][1])))
    hi = hi if hi > lo else lo + 1.0
    case_labels = sorted({t["label"] for t in tumours})
    speck, min_px, box_min = int(p.get("speck_px", 3)), int(p.get("min_px", 20)), int(p.get("box_min_area", 16))
    out = []
    for z in picks:
        img8 = (np.clip((_display(data[:, :, z]) - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)
        inst = np.zeros(img8.shape, np.int32)                    # tumour index + 1 per pixel (display frame)
        for i, t in enumerate(tumours):
            mz = _display(t["m"][:, :, z])
            if (inst[mz] != 0).any():
                st["overlap_px"] += int((inst[mz] != 0).sum())
            inst[mz] = i + 1
        img8, inst = _square_pixels(np.ascontiguousarray(img8), np.ascontiguousarray(inst), row_sp=zooms[1],
                                    col_sp=zooms[0])
        inst = erase_small(np.asarray(inst, np.int32), {}, speck)
        lab2d = np.zeros(inst.shape, np.uint8)
        boxes, box_labels, mask_labels, complete = [], [], set(), True
        for i, t in enumerate(tumours):
            m = inst == i + 1
            n = int(m.sum())
            if n == 0:
                continue
            if n < min_px:
                st["unlabelled_small_tumour_section"] += 1
                complete = False
                continue
            lab2d[m] = value_of[t["label"]]
            mask_labels.add(t["label"])
            if n < box_min:
                st["unboxed_small_tumour_section"] += 1
                complete = False
                continue
            ys, xs = np.nonzero(m)
            boxes.append([float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)])
            box_labels.append(t["label"])
        if not mask_labels:
            st["skip_slice:no_tumour_after_resample"] += 1
            continue
        present = sorted({int(v) for v in np.unique(lab2d) if v})
        stem = f"{job['case'].replace('/', '_')}_axi{z:03d}"
        ipath = Path(job["out_dir"]) / f"{stem}.png"
        mpath = Path(job["out_dir"]) / f"{stem}_mask.png"
        _write_png(img8, ipath)
        _write_png(lab2d, mpath)
        out.append({"image": str(ipath), "mask": str(mpath), "z": int(z), "labels": case_labels,
                    "mask_values": {str(v): values[v] for v in present}, "mask_labels": sorted(values[v] for v in present),
                    "boxes": boxes, "box_labels": box_labels, "size": [int(lab2d.shape[1]), int(lab2d.shape[0])],
                    "detection_ok": complete and bool(boxes), "msv_ok": z in firsts, "window": [round(lo, 3), round(hi, 3)],
                    "pixel_mm": round(min(zooms[0], zooms[1]), 4), "slice_mm": round(zooms[2], 4),
                    "tumours_on_slice": len(box_labels), "t_stages": sorted({t["t_stage"] for t in tumours})})
    st["cases_sliced"] += 1
    return out, dict(st)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_values = {str(k): v for k, v in a["label_values"].items()}
    if {v for v in label_values.values() if v} != natives or set(a["mask_values"].values()) != natives:
        raise AdapterError("fedbca: label_values / mask_values must map onto the registry natives")
    if not ctx.usable("train"):                          # no official split: every case is official training data
        return
    params = {k: a[k] for k in ("mask_values", "mri_percentiles")}
    params.update({k: a[k] for k in ("min_area", "per_class_slices", "max_slices", "speck_px", "min_px", "box_min_area")
                   if k in a})
    jobs = []
    for centre in a.get("centres", [1, 2, 3, 4]):
        base = ctx.raw / f"Center{centre}" / f"Center{centre}"
        rows = centre_rows(base, int(centre), label_values, ctx.stats)
        per_image: dict[str, list] = defaultdict(list)
        for r in rows:
            mask = base / "Annotation" / r["mask"]
            if not mask.exists():
                ctx.stats["skip_row:mask_missing"] += 1
                continue
            per_image[r["image"]].append({"mask": str(mask), "label": r["label"], "t_stage": r["t_stage"]})
        images = {}
        for name in sorted(per_image):
            path = base / "T2WI" / name
            if not path.exists():
                ctx.stats["skip_case:image_missing"] += len(per_image[name])
                continue
            images[name] = path
        group = {name: f"Center{centre}/{name.split('.')[0]}" for name in images}
        if a.get("merge_identical", True):
            first: dict[str, str] = {}
            for name in sorted(images):
                d = volume_digest(images[name])
                if d in first:
                    group[name] = group[first[d]]
                    ctx.stats["group_merged_identical"] += 1
                else:
                    first[d] = name
        out_dir = ctx.raw / "_derived" / "slices" / f"Center{centre}"
        for name in sorted(images):
            case = f"Center{centre}/{name.split('.')[0]}"
            jobs.append({"case": case, "group": group[name], "image": str(images[name]), "tumours": per_image[name],
                         "rel": images[name].relative_to(ctx.raw).as_posix(), "out_dir": str(out_dir), "params": params})
    ctx.stats["cases"] += len(jobs)
    workers = min(MAX_WORKERS, int(a.get("workers", 4)))
    for job, (recs, st) in run_jobs(jobs, workers, fn=process_case):
        ctx.stats.update(st)
        for f in recs:
            image = Path(f.pop("image"))
            yield ctx.record(image, f"{job['rel']}#axial{f['z']:03d}", "train", group_override=job["group"], count=None,
                             case=job["case"], **f)
