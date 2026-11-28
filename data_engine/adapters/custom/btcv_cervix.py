"""BTCV-Cervix adapter (registry btcv_cervix_organs; download_group btcv_cervix).

Written 2026-11-28 from the challenge's Cervix page before any member name was seen; the layout was then confirmed on the
member list of CervixRawData.zip (Synapse syn3546986 v2; fetch_config btcv_cervix: 30 Training images + 30 label maps
kept, 20 Testing images skipped, top folder RawData) and on the volumes (int16 HU, 512 x 512 x 125-242, label values 0-4,
image and label affines equal). The adapter refuses to run on any other layout: an unparsed image name, a training image
without its label map, or a training count other than adapter_args.expected_train_cases raises AdapterError before a
volume is opened.

Layout below <raw>/<root>/ (root 'RawData'):
  Training/img/<id>-Image.nii.gz, Training/label/<id>-Mask.nii.gz   30 training subjects (7-digit patient numbers)
  Testing/img/<id>-Image.nii.gz                                    20 testing subjects, images only: never extracted
                                                                   (fetch_config btcv_cervix.extract.exclude)
Splits: decided from the split folder (split_dirs) and the id before any file of a case is opened: an id listed in
adapter_args.test_ids is 'test' wherever it sits and the Testing folder is 'test'; only 'train' is used (split.use), so a
testing volume is never opened, whatever is on disk. A folder that split_dirs does not name is never listed.
Labels: voxel value -> adapter_args.mask_values {1: bladder, 2: uterus, 3: rectum, 4: small bowel} (the page's strings =
the registry natives); a voxel value outside them raises (organ_slices).
Missing delineations: 'Only the uterus delineations are given for all scans. For a few scans, delineations of one of the
other organs are missing.' A class without any voxel in a case is UNKNOWN for that case, never absent: records name it in
`undelineated` (information only; stats undelineated:<class> count the cases), and every task is built from the classes
outlined on the slice (mask_labels, box_labels), so no item says or implies that an organ is absent. A case without a
voxel of a required_values class (the uterus) contradicts the page and is skipped (skip:no_required_label).
Prone headers (adapter_args.prone_rotate_180): the headers do not encode the patient position. All 30 are stored LPS with
the same axis signs, and in that header frame the 27 prone subjects come out turned 180 degrees about the long axis: the
bladder lies behind the rectum in all 27 and in front of it in the 3 supine ones (adapter_args.supine_ids, from the page),
and on the upper slices the liver lies on the viewer's right in prone scans but on the viewer's left in supine ones
(checked 2026-11-28 on header-RAS renderings of 4 prone and 2 supine cases). Superior-inferior agrees in every case (the
small bowel lies above the pelvic organs). This is what a head-first-prone series written with supine axes looks like, so
every subject not on supine_ids is turned back here, before slicing: the image and the label map are reoriented to RAS,
their axes 0 and 1 reversed, and saved once with the canonical affine to <raw>/_derived/turned/<id>-Image.nii.gz and
<id>-Mask.nii.gz (turned_copy); organ_slices then slices those copies exactly as it slices any volume (the shared slicer is
not changed). That restores anterior up and the patient's right on the viewer's left, and the belly board then lies at the
top of the image. Records carry patient_position and rotated_180.
Orientation check (anterior_posterior [[anterior value, posterior value], ...]), run after that turn: in RAS (axis 1 grows
towards the patient's front) the anterior class's mean y index must exceed the posterior class's (bladder before
rectum). A case that fails is skipped (skip:anterior_posterior, ap_fail:<pair>), so a header that does not follow the
pattern above is dropped and counted rather than shown upside down.
Group: the subject id (one planning CT per patient), so the MSV-ID holdout (core's group hash, keyed by download_group
btcv_cervix) holds out whole patients and a reference-hash hit drops the whole case.
Slices (data_engine.adapters.custom.organ_slices, select 'even'): up to max_slices axial slices evenly spaced over the
slices with >= min_area labelled px, none above the highest bladder / uterus / rectum voxel (superior_limit_values: the
pelvis of question.context, even where a small-bowel contour reaches into the abdomen); specks under speck_area px erased;
one box per organ except the small bowel (mask_only_labels: bowel loops, never boxed); one CT window per slice from
ct_windows (seeded); body_part 'pelvis' (metadata). Volumes are reoriented to RAS and shown in radiological convention
(patient right on the viewer's left, anterior up), never flipped left-right. Slices are written once to
<raw>/_derived/slices/ and cases are sliced by a small process pool (adapter_args.workers).
"""
from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import run_jobs, slice_case
from data_engine.guard import assert_not_quarantined


def case_split(folder: str, cid: str, args: dict) -> str:
    """'test' for an id on test_ids (wherever it sits) or a folder split_dirs maps to test, else that folder's split."""
    dirs = args.get("split_dirs") or {"Training": "train", "Testing": "test"}
    if cid in {str(t) for t in args.get("test_ids") or []} or dirs.get(folder) == "test":
        return "test"
    return dirs.get(folder) or "unknown"


def params(ctx: Context) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    return {"values": {str(k): v for k, v in values.items()}, "intensity": "ct",
            "ct_windows": [list(w) for w in a["ct_windows"]], "select": "even",
            "max_slices": int(a.get("max_slices", 16)), "min_area": int(a.get("min_area", 500)),
            "min_px_default": int(a.get("speck_area", 20)), "box_min_area": int(a.get("box_min_area", 50)),
            "superior_limit_values": [int(v) for v in a.get("superior_limit_values") or []],
            "box_rules": {n: "mask" for n in a.get("mask_only_labels") or []},
            "regions": {}, "default_region": ctx.entry["metadata"].get("body_part"),
            "hu_offset": float(a.get("hu_offset", 0)),
            "required_values": [int(v) for v in a.get("required_values") or []],
            "anterior_posterior": [[int(x), int(y)] for x, y in a.get("anterior_posterior") or []]}


def ap_failures(lab, pairs) -> list[str]:
    """'<anterior>/<posterior>' for every pair whose centroids are not in that order along RAS axis 1 (y grows towards the
    patient's front); a pair with either class missing is not checked."""
    import numpy as np
    ys = np.arange(lab.shape[1], dtype=np.float64)
    bad = []
    for av, pv in pairs:
        ca = (lab == av).sum(axis=(0, 2))
        cp = (lab == pv).sum(axis=(0, 2))
        if ca.sum() == 0 or cp.sum() == 0:
            continue
        if float((ys * ca).sum() / ca.sum()) <= float((ys * cp).sum() / cp.sum()):
            bad.append(f"{av}/{pv}")
    return bad


def turned_copy(src: str, dst: Path) -> str:
    """Path of the volume at src reoriented to RAS and turned 180 degrees about the long axis (RAS axes 0 and 1 reversed),
    saved with the canonical affine (values and dtype unchanged); written once, atomically, and reused while its shape
    matches the source."""
    import nibabel as nib
    import numpy as np
    can = nib.as_closest_canonical(nib.load(src))
    if dst.exists() and nib.load(str(dst)).shape == can.shape:
        return str(dst)
    arr = np.ascontiguousarray(np.asanyarray(can.dataobj)[::-1, ::-1, :])
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name[:-len('.nii.gz')]}.{os.getpid()}.tmp.nii.gz")
    nib.save(nib.Nifti1Image(arr, can.affine, can.header), str(tmp))
    os.replace(tmp, dst)
    return str(dst)


def slice_btcv_case(job: dict) -> tuple[list[dict], dict]:
    """Worker (module level, so that it pickles): the required-class and anterior-posterior checks on the RAS label map
    (turned first for a prone subject), then organ_slices.slice_case on the original volumes or, for a prone subject, on
    their turned copies; every slice gets the case's delineated and undelineated classes."""
    import nibabel as nib
    import numpy as np
    p = job["params"]
    values = {int(k): v for k, v in p["values"].items()}
    lab = np.asanyarray(nib.as_closest_canonical(nib.load(job["label"])).dataobj)
    if job.get("rotate_180"):                                   # prone subject, supine header (module docstring)
        lab = lab[::-1, ::-1, :]
    if lab.dtype.kind == "f" and not np.array_equal(lab, np.round(lab)):
        return [], {"skip:non_integer_labels": 1}
    lab = lab.astype(np.int16, copy=False)
    present = {int(v) for v in np.unique(lab) if v}
    stats: Counter = Counter()
    if any(v not in present for v in p.get("required_values") or []):
        stats["skip:no_required_label"] += 1
        return [], dict(stats)
    fails = ap_failures(lab, [(int(x), int(y)) for x, y in p.get("anterior_posterior") or []])
    if fails:
        stats["skip:anterior_posterior"] += 1
        stats.update(f"ap_fail:{f}" for f in fails)
        return [], dict(stats)
    del lab
    work = job
    if job.get("rotate_180"):                                   # slice the turned copies; organ_slices is unchanged
        tdir = Path(job["out_dir"]).parent / "turned"
        work = {**job, "image": turned_copy(job["image"], tdir / f"{job['case']}-Image.nii.gz"),
                "label": turned_copy(job["label"], tdir / f"{job['case']}-Mask.nii.gz")}
    slices, st = slice_case(work)
    stats.update(st)
    delineated = sorted(values[v] for v in present if v in values)
    undelineated = sorted(n for v, n in values.items() if v not in present)
    stats.update(f"undelineated:{n}" for n in undelineated)
    for f in slices:
        if not set(f["mask_labels"]) <= set(delineated):      # cannot happen: slices outline delineated voxels only
            raise AdapterError(f"btcv_cervix: {job['case']} slice {f['z']} outlines {f['mask_labels']} beyond {delineated}")
        f["delineated"] = delineated
        f["undelineated"] = undelineated
    return slices, dict(stats)


def list_cases(ctx: Context) -> list[tuple[str, Path, Path, str]]:
    """[(id, image, label map, split)] of the usable cases, decided from folder names and ids only (no volume opened)."""
    a = ctx.args
    root = ctx.raw / a["root"]
    if not root.is_dir():
        raise AdapterError(f"btcv_cervix: {root} does not exist (adapter_args.root; written by data_engine.download "
                           "--local after the member review)")
    pat = re.compile(a["image_pattern"])
    cases, bad = [], []
    for folder in sorted(a.get("split_dirs") or {}):
        d = root / folder / a.get("image_dir", "img")
        if not d.is_dir():
            continue
        for img in sorted(d.iterdir()):
            m = pat.match(img.name)
            if not m:
                bad.append(f"{folder}/{img.name}")
                continue
            cid = m["id"]
            split = case_split(folder, cid, a)
            if not ctx.usable(split):                   # decided from the folder and the id, before any read
                continue
            lab = root / folder / a.get("label_dir", "label") / a["label_name"].format(id=cid)
            if not lab.is_file():
                raise AdapterError(f"btcv_cervix: no label map {lab.relative_to(ctx.raw)} for {img.relative_to(ctx.raw)}")
            cases.append((cid, img, lab, split))
    if bad:
        raise AdapterError(f"btcv_cervix: {len(bad)} image name(s) do not match adapter_args.image_pattern: {bad[:5]}")
    n_train = sum(1 for c in cases if c[3] == "train")
    if a.get("expected_train_cases") is not None and n_train != int(a["expected_train_cases"]):
        raise AdapterError(f"btcv_cervix: {n_train} training cases under {root}, expected {a['expected_train_cases']} "
                           "(adapter_args.expected_train_cases)")
    return cases


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    cases = list_cases(ctx)
    out_dir = ctx.raw / "_derived" / "slices"
    p = params(ctx)
    supine = {str(s) for s in a.get("supine_ids") or []}
    turn = bool(a.get("prone_rotate_180"))
    jobs = [{"image": str(img), "label": str(lab), "case": cid, "out_dir": str(out_dir), "params": p,
             "seed": f"btcv_cervix::{cid}", "meta": split, "rotate_180": turn and cid not in supine}
            for cid, img, lab, split in cases]
    for job, (slices, stats) in run_jobs(jobs, int(a.get("workers", 6)), fn=slice_btcv_case):
        ctx.stats.update(stats)
        ctx.stats[f"cases:{job['meta']}"] += 1
        position = "supine" if job["case"] in supine else "prone"
        ctx.stats[f"cases_{position}"] += 1
        rel_case = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            f["ct_window"] = f.pop("window")
            yield ctx.record(image, f"{rel_case}#axial{f['z']}", job["meta"], group_override=job["case"],
                             patient_position=position, rotated_180=job["rotate_180"], **f)
