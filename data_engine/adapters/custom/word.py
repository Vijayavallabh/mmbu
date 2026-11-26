"""WORD adapter (registry word_organs; download_group word).

Layout (verified 2026-11-26) under <raw>/_fetch/gdrive/WORD-V0.1.0/ (adapter_args.root), written by
data_engine.fetchers.gdrive_zip_members: only the official TRAINING members of the AES zip were ever transferred
(fetch_lists/word_members.json): dataset.json, readme.txt, imagesTr/word_NNNN.nii.gz and labelsTr/word_NNNN.nii.gz
(100 + 100). imagesVal/, labelsVal/ and imagesTs/ are absent from disk. Images are int16/int32 HU (air -1024 or -3024),
label maps uint8/uint16 with values 0-16 on the same grid (LPS headers; reoriented to RAS here).
Splits: decided from the folder (split_dirs) and the case number before any file is opened: an id in test_ids is 'test'
and an id in val_ids is 'val' whatever folder it sits in; a folder/id disagreement is 'unknown'. Only 'train' is used.
Labels: voxel value -> adapter_args.mask_values, which hold the dataset.json 'labels' strings verbatim (the registry
natives); the adapter refuses to run when they differ, and when an imagesTr case is missing from dataset.json
'training' or a training entry names a val/test id.
Group: the case (one CT per patient: 'The 150 CT scans ... were collected from 150 patients'), so the holdout is core's
group hash of 'word_NNNN' under download_group word.
Slices (data_engine.adapters.custom.organ_slices, select 'even'): up to max_slices axial slices evenly spaced over the
slices with >= min_area labelled px, none above the highest liver/spleen/stomach voxel (superior_limit_values); specks
under speck_area px erased; boxes: one per organ, up to two for the adrenal class (both glands), never for colon and
intestine (mask_only_labels); body_part by region vote over per_class_overrides (pelvic structures) with the default
'abdomen'. lateral_pairs ([right, left]) are checked per case (left kidney / left femoral head on the patient's left).
The femoral-head labels follow the RT planning convention (head, neck and trochanters down to the proximal shaft: median
z extent 85 mm, checked on 20 cases), so label_band_mm keeps them only on the top 50 mm of their largest piece, both
heads down to the same slice (label_band_groups; the prostate_aec_anatomy / pediatric_ct_seg rule).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import run_jobs
from data_engine.guard import assert_not_quarantined

CASE = re.compile(r"^word_(?P<id>\d{4})\.nii\.gz$")


def case_split(folder: str, cid: int, args: dict) -> str:
    dirs = args.get("split_dirs") or {"imagesTr": "train", "imagesVal": "val", "imagesTs": "test"}
    if cid in set(args.get("test_ids") or []) or dirs.get(folder) == "test":
        return "test"
    listed = "val" if cid in set(args.get("val_ids") or []) else "train"
    return listed if dirs.get(folder) == listed else "unknown"


def check_dataset_json(root: Path, values: dict[int, str], args: dict, train_ids: set[int]) -> None:
    ds = json.loads((root / "dataset.json").read_text())
    found = {int(k): v for k, v in ds["labels"].items() if int(k) != 0}
    if found != values:
        raise AdapterError(f"word: adapter_args.mask_values {values} differ from dataset.json labels {found}")
    listed = set()
    for item in ds.get("training") or []:
        m = CASE.match(Path(item["image"]).name)
        if not m:
            raise AdapterError(f"word: unparsed dataset.json training entry {item}")
        listed.add(int(m["id"]))
    bad = listed & (set(args.get("val_ids") or []) | set(args.get("test_ids") or []))
    if bad or not train_ids <= listed:
        raise AdapterError(f"word: dataset.json 'training' disagrees with the folders / val+test ids "
                           f"({sorted(bad)}; unlisted {sorted(train_ids - listed)})")


def params(ctx: Context) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    inv = {v: k for k, v in values.items()}
    overrides = ctx.entry["metadata"].get("per_class_overrides") or {}
    return {"values": {str(k): v for k, v in values.items()}, "intensity": "ct",
            "ct_windows": [list(w) for w in a["ct_windows"]], "select": "even",
            "max_slices": int(a.get("max_slices", 16)), "min_area": int(a.get("min_area", 500)),
            "min_px_default": int(a.get("speck_area", 20)), "box_min_area": int(a.get("box_min_area", 50)),
            "superior_limit_values": [int(v) for v in a.get("superior_limit_values") or []],
            "box_rules": {**{n: "mask" for n in a.get("mask_only_labels") or []},
                          **{n: f"instances:{int(k)}" for n, k in (a.get("box_instances") or {}).items()}},
            "regions": {n: o.get("body_part") for n, o in overrides.items()},
            "default_region": ctx.entry["metadata"].get("body_part"),
            "lateral_pairs": [[inv[r], inv[l]] for r, l in a.get("lateral_pairs") or []],
            "label_band_mm": {str(inv[n]): float(mm) for n, mm in (a.get("label_band_mm") or {}).items()},
            "label_band_groups": [[inv[n] for n in g] for g in a.get("label_band_groups") or []]}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a["root"]
    values = ctx.mask_value_map()
    labels_of = a.get("label_dirs") or {"imagesTr": "labelsTr", "imagesVal": "labelsVal"}
    cases = []
    for folder in sorted((a.get("split_dirs") or {"imagesTr": "train"})):
        d = root / folder
        if not d.is_dir():
            continue
        for img in sorted(d.iterdir()):
            m = CASE.match(img.name)
            if not m:
                ctx.stats["skip:unparsed_name"] += 1
                continue
            split = case_split(folder, int(m["id"]), a)
            if not ctx.usable(split):                       # decided from the folder and id, before any read
                continue
            lab = root / labels_of.get(folder, "-") / img.name
            if not lab.exists():
                ctx.stats["skip:no_label_volume"] += 1
                continue
            cases.append((int(m["id"]), img, lab, split))
    check_dataset_json(root, values, a, {c[0] for c in cases if c[3] == "train"})
    out_dir = ctx.raw / "_derived" / "slices"
    p = params(ctx)
    jobs = [{"image": str(img), "label": str(lab), "case": img.name[:-7], "out_dir": str(out_dir), "params": p,
             "seed": f"word::{img.name[:-7]}", "meta": split} for _, img, lab, split in cases]
    for job, (slices, stats) in run_jobs(jobs, int(a.get("workers", 6))):
        ctx.stats.update(stats)
        ctx.stats[f"cases:{job['meta']}"] += 1
        rel_case = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            f["ct_window"] = f.pop("window")
            yield ctx.record(image, f"{rel_case}#axial{f['z']}", job["meta"], group_override=job["case"], **f)
