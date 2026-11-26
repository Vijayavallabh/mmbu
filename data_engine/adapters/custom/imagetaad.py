"""ImageTAAD adapter (registry imagetaad; download_group imagetaad).

Layout (verified 2026-11-26) under <raw>/_fetch/kaggle/ImageTAAD/Task068_TAAD/ (adapter_args.root), written by
data_engine.fetchers.kaggle_split_zip_members: only dataset.json and the official TRAINING members of the split zip were
ever transferred (fetch_lists/imagetaad_members.json): imagesTr/TAAD_<N>_0000.nii.gz + labelsTr/TAAD_<N>.nii.gz, 100 + 100.
imagesTs/ and labelsTs/ (the 20 official test cases) are absent from disk. The authors' two SegTAAD trainers (read from
the record's code zip before any volume was listed, <raw>/_fetch/kaggle/_extra/) define seeded 5-fold / 4-fold CV over all
100 training keys and name no fixed validation cases; dataset.json lists 100 training and 20 test cases only. So imagesTr
is the official training split of the release (registry split.official.val; val_ids empty).
Volumes: int16 stored as HU + 1024 (0 = air; liver about 1090, contrast-filled aorta about 1300 on TAAD_1), RAS headers
with 1 mm voxels; label maps int8 0-35 on the same grid. hu_offset -1024 converts to HU before the CT windows.
Splits: from the folder (split_map) and the case number before any file is opened: test_ids are 'test' in any folder,
val_ids 'val', absent_ids or unknown ids are skipped.
Labels: voxel value -> adapter_args.mask_values (the registry natives = paper Table 2 full names). dataset.json 'labels'
holds short forms; adapter_args.dataset_json_labels records them per value and the adapter refuses to run when they
differ. Value 21 is 'Thorax' in dataset.json and 'Bone' (pelvis, sternum, vertebra, rib, part of femur) in the paper's
Table 2; its voxels have bone attenuation (TAAD_1: median 242 HU, 90th percentile about 600 HU), so it is the paper's
Bone class.
exclude_cases {TAAD_<N>: reason}: reviewed defective cases, skipped before any read (a one-off scan of all 100 training
cases found label regions painted into the image as constant intensities, e.g. every liver voxel of TAAD_84 = 3039: the
mask would be readable from the pixels).
Group: TAAD_<N> (one case per patient). Holdout: core's group hash under download_group imagetaad.
Slices (organ_slices, select 'per_class'): per class present, its largest axial cross-section plus per_class_slices more,
capped at max_slices per case (every class's largest section first, rarest classes first); classes outlined with >=
min_area px (Tear >= 8: min_area_overrides); boxes: union per segment/organ/branch, up to two for Kidney, one per piece
for Tear, never for Bone and Intercostal artery; body_part by region vote over per_class_overrides (Bone and Tear do not
vote; a slice with only those is not selected); msv_ok = some class's largest section. Laterality checked per case on
lateral_pairs ([right, left]; renal, iliac, femoral arteries and iliac false lumens, liver/spleen, innominate/left common
carotid).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import run_jobs
from data_engine.guard import assert_not_quarantined

IMG = re.compile(r"^TAAD_(?P<id>\d+)_0000\.nii\.gz$")


def case_split(folder: str, cid: int, args: dict) -> str:
    if cid in set(args.get("test_ids") or []):
        return "test"
    fsplit = (args.get("split_map") or {}).get(folder, "unknown")
    if fsplit == "test":
        return "test"
    if cid in set(args.get("absent_ids") or []) or not 1 <= cid <= int(args.get("max_id", 123)):
        return "unknown"
    if cid in set(args.get("val_ids") or []):
        return "val"
    return fsplit


def check_dataset_json(root: Path, args: dict, train_ids: set[int]) -> None:
    ds = json.loads((root / "dataset.json").read_text())
    found = {int(k): v for k, v in ds["labels"].items() if int(k) != 0}
    want = {int(k): v for k, v in args["dataset_json_labels"].items()}
    if found != want:
        raise AdapterError(f"imagetaad: dataset.json labels {found} differ from adapter_args.dataset_json_labels")
    if set(want) != {int(k) for k in args["mask_values"]}:
        raise AdapterError("imagetaad: dataset_json_labels and mask_values cover different values")

    def ids(items) -> set[int]:
        out = set()
        for it in items or []:
            m = re.search(r"TAAD_(\d+)", it["image"] if isinstance(it, dict) else str(it))
            if not m:
                raise AdapterError(f"imagetaad: unparsed dataset.json entry {it!r}")
            out.add(int(m.group(1)))
        return out
    listed_train, listed_test = ids(ds.get("training")), ids(ds.get("test"))
    if listed_test != set(args["test_ids"]) or listed_train & listed_test or not train_ids <= listed_train:
        raise AdapterError("imagetaad: dataset.json training/test lists disagree with the folders or test_ids")


def params(ctx: Context) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    inv = {v: k for k, v in values.items()}
    overrides = ctx.entry["metadata"].get("per_class_overrides") or {}
    rules = {n: "mask" for n in a.get("mask_only_labels") or []}
    rules.update({n: f"instances:{int(k)}" for n, k in (a.get("box_instances") or {}).items()})
    rules.update({n: "components" for n in a.get("component_boxes") or []})
    return {"values": {str(k): v for k, v in values.items()}, "intensity": "ct", "hu_offset": float(a["hu_offset"]),
            "ct_windows": [list(w) for w in a["ct_windows"]], "select": "per_class",
            "per_class_slices": int(a.get("per_class_slices", 2)), "max_slices": int(a.get("max_slices", 40)),
            "min_area": int(a.get("min_area", 20)), "min_px_default": int(a.get("min_area", 20)),
            "min_px": {str(inv[n]): int(px) for n, px in (a.get("min_area_overrides") or {}).items()},
            "box_min_area": int(a.get("box_min_area", 16)), "box_rules": rules,
            "regions": {n: o.get("body_part") for n, o in overrides.items()}, "default_region": None,
            "require_region": True,
            "lateral_pairs": [[inv[r], inv[l]] for r, l in a.get("lateral_pairs") or []]}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a["root"]
    pair_from, pair_to = a["label_pair"]["from"], a["label_pair"]["to"]
    cases = []
    for folder in sorted(a.get("split_map") or {}):
        d = root / folder
        if not d.is_dir() or not folder.startswith("images"):
            continue
        for img in sorted(d.iterdir()):
            m = IMG.match(img.name)
            if not m:
                ctx.stats["skip:unparsed_name"] += 1
                continue
            cid = int(m["id"])
            split = case_split(folder, cid, a)
            if not ctx.usable(split):                       # decided from the folder and id, before any read
                continue
            if f"TAAD_{cid}" in (a.get("exclude_cases") or {}):
                ctx.stats["skip:excluded_case"] += 1        # reviewed defects (adapter_args.exclude_cases), never read
                continue
            lab = root / folder.replace(pair_from.strip("/"), pair_to.strip("/"), 1) / f"TAAD_{cid}.nii.gz"
            if not lab.exists():
                ctx.stats["skip:no_label_volume"] += 1
                continue
            cases.append((cid, img, lab, split))
    check_dataset_json(root, a, {c[0] for c in cases if c[3] == "train"})
    out_dir = ctx.raw / "_derived" / "slices"
    p = params(ctx)
    jobs = [{"image": str(img), "label": str(lab), "case": f"TAAD_{cid}", "out_dir": str(out_dir), "params": p,
             "seed": f"imagetaad::TAAD_{cid}", "meta": split} for cid, img, lab, split in sorted(cases)]
    for job, (slices, stats) in run_jobs(jobs, int(a.get("workers", 6))):
        ctx.stats.update(stats)
        ctx.stats[f"cases:{job['meta']}"] += 1
        rel_case = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            f["ct_window"] = f.pop("window")
            yield ctx.record(image, f"{rel_case}#axial{f['z']}", job["meta"], group_override=job["case"], **f)
