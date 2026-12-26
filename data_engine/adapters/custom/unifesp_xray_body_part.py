"""UNIFESP X-ray body part adapter (registry unifesp_xray_body_part; Kaggle, CC BY-NC-SA 4.0, tier B: never view images).

Layout (verified 2026-12-26), below <raw>/_fetch/kaggle/: train.csv (SOPInstanceUID, Target = one or more codes 0-21
separated by spaces) and train/train/train/<number>/<StudyInstanceUID>/<SeriesInstanceUID>/<SOPInstanceUID>-c.dcm. Only
these members are fetched (fetch_lists/unifesp_xray_body_part_members.json); a test folder on disk stops the adapter.

Records: images with exactly one code that is not a class with `use: false` ('Others'). Pixels: MONOCHROME1 images are
inverted, then windowed to 8 bit (0.5-99.5 percentile, as render.load_image) and written to <work>/images/ as PNG.
Groups: studies (StudyInstanceUID) joined when they share the pseudonymous PatientID of the DICOM header (912 studies,
768 ids) or hold near-duplicate images (links between any two training images, also those that give no record). The group
is named by its smallest StudyInstanceUID; the PatientID is never written out. Linked images that carry different code
sets are dropped whole (skip:conflicting_label_cluster); of images with identical pixels one is kept
(skip:duplicate_image).
"""
from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import tiered_pairs, union_groups
from data_engine.guard import assert_not_quarantined


def _by_value(d: dict[str, str]) -> dict[str, list[str]]:
    out = defaultdict(list)
    for k in sorted(d):
        out[d[k]].append(k)
    return out


def to_uint8(a: np.ndarray, photometric: str) -> np.ndarray:
    a = a.astype(np.float32)
    if photometric == "MONOCHROME1":
        a = a.max() - a
    elif photometric != "MONOCHROME2":
        raise AdapterError(f"unexpected photometric interpretation {photometric!r}")
    lo, hi = np.percentile(a, [0.5, 99.5])
    hi = hi if hi > lo else lo + 1.0
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)


def write_png(dcm: Path, out: Path) -> None:
    import pydicom
    if out.exists():
        return
    ds = pydicom.dcmread(dcm)
    img = Image.fromarray(to_uint8(ds.pixel_array, str(ds.PhotometricInterpretation)))
    tmp = out.with_name(out.stem + ".tmp.png")
    img.save(tmp)
    tmp.replace(out)


def patient_id(dcm: Path) -> str:
    import pydicom
    pid = str(pydicom.dcmread(dcm, stop_before_pixels=True).get("PatientID", "") or "").strip()
    if not pid:
        raise AdapterError("unifesp_xray_body_part: DICOM file without PatientID")
    return pid


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):
        return
    base = ctx.raw / a["base"]
    if (base / "test").exists() or (base / "sample_submission.csv").exists():
        raise AdapterError("unifesp_xray_body_part: official test material is on disk")
    with open(base / a["table"], newline="") as f:
        codes = {r["SOPInstanceUID"].strip(): r["Target"].split() for r in csv.DictReader(f)}
    names = {str(k): v for k, v in a["label_values"].items()}
    unused = {lab["native"] for lab in ctx.entry["labels"] if lab.get("use") is False}
    files = {p.name.removesuffix("-c.dcm"): p for p in sorted((base / a["images_root"]).glob("*/*/*/*-c.dcm"))}
    if set(files) != set(codes) or len(files) != int(a["expected_images"]):
        raise AdapterError(f"unifesp_xray_body_part: {len(files)} images, {len(codes)} table rows, "
                           f"{len(set(files) & set(codes))} in both, expected {a['expected_images']}")
    out_dir = ctx.work / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    png = {s: out_dir / f"{s}.png" for s in files}
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda s: write_png(files[s], png[s]), sorted(files)))
        patient = dict(zip(sorted(files), ex.map(lambda s: patient_id(files[s]), sorted(files))))

    pairs = tiered_pairs(png, a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                         ctx.raw / "_derived" / "near_dup_pairs.json")
    links = [(x, y) for x, y, *_ in pairs]
    cluster = union_groups(sorted(files), links)
    sets = defaultdict(set)
    for s, c in cluster.items():
        sets[c].add(tuple(sorted(codes[s])))
    study = {s: p.parts[-3] for s, p in files.items()}
    group_of = union_groups(sorted(set(study.values())), [(study[x], study[y]) for x, y in links] +
                            [(study[v[0]], study[s]) for v in _by_value(patient).values() for s in v])
    ctx.stats["near_dup_pairs"] += len(pairs)
    seen = set()
    for s in sorted(files):
        natives = [names[c] for c in codes[s]]
        if len(natives) != 1:
            ctx.stats["skip:several_labels"] += 1
        elif natives[0] in unused:
            ctx.stats[f"skip:label_{natives[0]}"] += 1
        elif len(sets[cluster[s]]) > 1:
            ctx.stats["skip:conflicting_label_cluster"] += 1
        else:
            with Image.open(png[s]) as im:
                size, key = list(im.size), hashlib.sha1(im.tobytes()).hexdigest()
            if key in seen:
                ctx.stats["skip:duplicate_image"] += 1
                continue
            seen.add(key)
            yield ctx.record(png[s], files[s].relative_to(ctx.raw).as_posix(), "train", labels=natives, size=size,
                             group_override=group_of[study[s]])
