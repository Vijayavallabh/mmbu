"""HVSMR-2.0 adapter (registry hvsmr2_whole_heart; download_group hvsmr2).

Layout (verified 2026-11-26) under <raw>/:
  _downloads/hvsmr_technical.csv   Pat 0-59 with column HVSMR2016 = train (pat0-9) | test (pat10-19) | no (pat20-59), then
                                   blank rows; read FIRST (adapter_args.technical_csv).
  _downloads/hvsmr_clinical.csv    per-subject Age, Category (mild / moderate / severe) and diagnosis flags; only the
                                   Category is carried into records (severity), never a label.
  cropped/pat<N>_cropped.nii.gz, cropped/pat<N>_cropped_seg.nii.gz   the 50 cases outside the HVSMR 2016 test split, written
                                   by data_engine.download's range fetch (fetch_lists/hvsmr2_members.json). Volumes float64
                                   (0 to about 4,200, no intensity normalisation), headers P-I-R with 0.38-1.6 mm voxels;
                                   label maps int16 0-8 on the same grid (descriptor: 1 LV, 2 RV, 3 LA, 4 RA, 5 AO, 6 PA,
                                   7 SVC, 8 IVC; any other value raises).
Orientation: checked on all 50 label maps in the RAS-canonical grid: SVC above IVC (50/50), AO above LV and PA above RV
(every case with them), RV anterior of LA (49/50). RA lies left of LA in 7 cases (pat21, 31, 35, 38, 40, 52, 57): the
labels follow chamber conventions (LA = the atrium receiving the pulmonary veins, a single ventricle is LV), not body
side, so no lateral check is applied.
Splits: HVSMR-2.0 has no official split. Per registry batch 4 checklist item 4b (user, 2026-11-26) the HVSMR 2016
challenge test cases are skipped: a case whose HVSMR2016 value is 'test' gets split 'test' and is never opened (its files
were never fetched either); a case missing from the CSV is 'unknown' (never opened); every other case is official
'train'. Group: pat<N> (one scan per subject); holdout by core's group hash under download_group hvsmr2.
Slices (organ_slices, select 'per_class'): per structure present, its largest axial cross-section plus per_class_slices
more, capped at max_slices per case (rarest structures first); candidates need >= min_area labelled px; pieces of a
structure under mask_min_px px are erased; one box per remaining piece of a structure (components: ascending and
descending aorta, bilateral SVC or PA branches are separate boxes); detection_ok with 1..10 boxes. MRI window: one
percentile window per volume (mri_percentiles). Axial slices in radiological display at square pixels.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import run_jobs
from data_engine.guard import assert_not_quarantined

IMG = re.compile(r"^pat(?P<n>\d+)_cropped\.nii\.gz$")


def read_table(path: Path, key: str = "Pat") -> dict[int, dict]:
    """Rows of an HVSMR CSV keyed by patient number (blank trailing rows ignored)."""
    out: dict[int, dict] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            k = (row.get(key) or "").strip()
            if k:
                out[int(k)] = row
    return out


def case_split(pid: int, technical: dict[int, dict], skip_values: list[str]) -> str:
    """'test' for an HVSMR 2016 test case (registry checklist item 4b), 'unknown' if the case is not in the CSV, else
    'train' (no official split). Decided from the CSV and the file name, before any image is read."""
    row = technical.get(pid)
    if row is None:
        return "unknown"
    value = (row.get("HVSMR2016") or "").strip().lower()
    if value not in ("train", "test", "no"):
        raise AdapterError(f"hvsmr2: unexpected HVSMR2016 value {value!r} for pat{pid}")
    return "test" if value in skip_values else "train"


def params(ctx: Context) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    px = int(a.get("mask_min_px", a.get("box_min_area", 16)))
    return {"values": {str(k): v for k, v in values.items()}, "intensity": "mri", "select": "per_class",
            "per_class_slices": int(a.get("per_class_slices", 1)), "max_slices": int(a.get("max_slices", 16)),
            "min_area": int(a.get("min_area", 30)), "min_px_default": px,
            "box_min_area": int(a.get("box_min_area", 16)), "max_boxes": int(a.get("max_boxes", 10)),
            "box_rules": {v: "components" for v in values.values()}, "regions": {}, "default_region": None,
            "require_region": False, "lateral_pairs": [],
            "mri_percentiles": [list(map(float, x)) for x in a.get("mri_percentiles", [[0.0, 1.0], [99.0, 99.9]])]}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    technical = read_table(ctx.raw / a["technical_csv"])
    clinical = read_table(ctx.raw / a["clinical_csv"]) if a.get("clinical_csv") else {}
    skip = [str(v).lower() for v in a.get("skip_hvsmr2016", ["test"])]
    root = ctx.raw / a.get("root", "cropped")
    pair_from, pair_to = a["label_pair"]["from"], a["label_pair"]["to"]
    p = params(ctx)
    jobs = []
    for img in sorted(root.iterdir(), key=lambda q: q.name):
        m = IMG.match(img.name)
        if not m:
            if not img.name.endswith("_seg.nii.gz"):
                ctx.stats["skip:unparsed_name"] += 1
            continue
        pid = int(m["n"])
        split = case_split(pid, technical, skip)
        if not ctx.usable(split):                           # HVSMR 2016 test / unknown: never opened
            continue
        lab = img.with_name(img.name.replace(pair_from, pair_to))
        if not lab.exists():
            ctx.stats["skip:no_label_volume"] += 1
            continue
        jobs.append({"image": str(img), "label": str(lab), "case": f"pat{pid}", "split": split,
                     "severity": ((clinical.get(pid) or {}).get("Category") or "").strip() or None,
                     "out_dir": str(ctx.raw / "_derived" / "slices"), "params": p, "seed": f"hvsmr2::pat{pid}"})
    jobs.sort(key=lambda j: int(j["case"][3:]))
    for job, (slices, stats) in run_jobs(jobs, int(a.get("workers", 4))):
        ctx.stats.update(stats)
        ctx.stats[f"cases:{job['split']}"] += 1
        rel_case = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            f.pop("body_part", None)
            f["mri_window"] = f.pop("window")
            yield ctx.record(image, f"{rel_case}#axial{f['z']}", job["split"], group_override=job["case"],
                             severity=job["severity"], **f)
