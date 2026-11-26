"""LYSTO adapter (registry entry lysto_lymphocyte_count, download_group lysto).

Layout (verified 2026-11-26 on the files fetched by data_engine.download from Zenodo record 3513571; sizes and md5 equal
the registered ones): _downloads/training.h5 (5,365,019,104 B) holds three datasets, x (20000, 299, 299, 3) uint8 RGB
patches, y (20000,) int32 counts and organ (20000,) strings, all contiguous and uncompressed; _downloads/
training_labels.csv (620,066 B) has the header 'x,y,organ' and rows 'training_<k>.png,<count>,<organ>_<n>' for k = 1..20000
in file order. The adapter requires the CSV's y and organ to equal the HDF5 datasets row by row (they do on this release)
and reads labels from the CSV. The record's test.h5 is official test material and is not a registry ref.

organ = '<cancer type>_<n>': 43 values, breast_1..18, colon_1..13, prostate_1..12, i.e. the 43 training slides of the paper
(arXiv 2301.06304 section III.A: breast 18, colon 13, prostate 12). Group = that slide id (patches of one slide overlap: the
paper samples 299 px patches with overlap, so group = image would leak into MSV-ID). No other entry holds LYSTO patches, so
the train/holdout side is core's group hash keyed by the download group.

Image: the label y is 'the positive cells number in the central 267x267 pixel' (paper Fig. 1; 'we ignored annotations present
within a border of 4 um thickness', section III.A), so each record's image is that central crop (offset border_px = 16),
written once as JPEG q<jpeg_quality> 4:4:4 to <raw>/_derived/center<crop>_q<q>/training_<k>.jpg, so the count refers to the
whole image shown. Labels: the official count bins of the paper (section III.C) from adapter_args.bins, verbatim registry
natives '0', '1-5', '6-10', '11-20', '21-50', '51-200'; a count in no bin (e.g. > 200, absent from the training set) raises.
Records: labels [bin], count = y (counting is eligible for y > 0), slide, cancer_type, size [267, 267].
"""
from __future__ import annotations

import csv
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

ORGAN = re.compile(r"^(?P<t>breast|colon|prostate)_(?P<n>\d+)$")


def bin_of(y: int, bins: dict[str, list[int]]) -> str:
    hits = [lab for lab, (lo, hi) in bins.items() if int(lo) <= y <= int(hi)]
    if len(hits) != 1:
        raise AdapterError(f"lysto: count {y} falls in {len(hits)} bins of adapter_args.bins")
    return hits[0]


def read_labels(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or list(rows[0]) != ["x", "y", "organ"]:
        raise AdapterError(f"lysto: {path.name} columns {list(rows[0]) if rows else []}, expected x, y, organ")
    for k, r in enumerate(rows, start=1):
        if r["x"] != f"training_{k}.png" or not ORGAN.match(r["organ"]) or not r["y"].isdigit():
            raise AdapterError(f"lysto: unexpected row {k}: {r}")
    return rows


def _save_atomic(img: Image.Image, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp, **kw)
    os.replace(tmp, path)


def iter_records(ctx: Context) -> Iterator[dict]:
    import h5py
    a = ctx.args
    bins = {str(k): list(v) for k, v in a["bins"].items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(bins) != natives:
        raise AdapterError(f"lysto: adapter_args.bins {sorted(bins)} must equal the registry natives {sorted(natives)}")
    rows = read_labels(ctx.raw / a.get("labels_csv", "_downloads/training_labels.csv"))
    expected = a.get("expected_patches")
    if expected is not None and len(rows) != int(expected):
        raise AdapterError(f"lysto: {len(rows)} labelled patches, expected {expected}")
    border, quality = int(a.get("border_px", 16)), int(a.get("jpeg_quality", 95))
    h5 = ctx.raw / a.get("h5", "_downloads/training.h5")
    with h5py.File(h5, "r") as f:
        x, y, organ = f["x"], f["y"][:], [v.decode() if isinstance(v, bytes) else str(v) for v in f["organ"][:]]
        if x.shape != (len(rows), 299, 299, 3) or len(y) != len(rows) or len(organ) != len(rows):
            raise AdapterError(f"lysto: {h5.name} shapes x {x.shape}, y {y.shape}, organ {len(organ)} do not match the CSV")
        bad = [k for k, r in enumerate(rows) if int(r["y"]) != int(y[k]) or r["organ"] != organ[k]]
        if bad:
            raise AdapterError(f"lysto: CSV and HDF5 disagree on {len(bad)} rows, e.g. row {bad[0] + 1}")
        crop = 299 - 2 * border
        out = ctx.raw / "_derived" / f"center{crop}_q{quality}"
        slides: Counter = Counter()
        chunk = int(a.get("read_chunk", 512))
        for start in range(0, len(rows), chunk):
            block = None
            for k in range(start, min(start + chunk, len(rows))):
                r = rows[k]
                rel = f"{h5.relative_to(ctx.raw).as_posix()}#{r['x']}"
                split = ctx.official_split(rel)
                if not ctx.usable(split):
                    continue
                count = int(r["y"])
                path = out / f"{Path(r['x']).stem}.jpg"
                if not path.exists():
                    if block is None:                     # one contiguous read per chunk, only when a crop is missing
                        block = x[start:min(start + chunk, len(rows))]
                    patch = np.asarray(block[k - start])[border:299 - border, border:299 - border]
                    _save_atomic(Image.fromarray(patch), path, quality=quality, subsampling=0)
                slides[r["organ"]] += 1
                yield ctx.record(path, rel, split, labels=[bin_of(count, bins)], count=count, size=[crop, crop],
                                 group_override=r["organ"], slide=r["organ"], cancer_type=ORGAN.match(r["organ"])["t"])
    want = a.get("expected_slides")
    if want is not None and len(slides) != int(want):
        raise AdapterError(f"lysto: {len(slides)} slides, expected {want}")
    ctx.stats["slides"] += len(slides)
