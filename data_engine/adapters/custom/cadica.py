"""CADICA adapter (registry entry cadica_stenosis_grade; download_group cadica).

Layout (verified 2026-11-26 on Mendeley Data p9bpx9ctcv v5 CADICA.zip, sha256 as registered; readme.txt), below
<raw>/CADICA/:
  metadata.xlsx, readme.txt                       clinical table and description (not read)
  selectedVideos/CADICAprojections.json           video ids per projection group (not read)
  selectedVideos/p<X>/lesionVideos.txt            ids of the patient's selected videos with at least one labelled lesion
  selectedVideos/p<X>/nonlesionVideos.txt         ids of the selected videos with no visible lesion
  selectedVideos/p<X>/v<Y>/input/p<X>_v<Y>_<NNNNN>.png       every frame of the video (512 x 512, 8-bit L)
  selectedVideos/p<X>/v<Y>/p<X>_v<Y>_selectedFrames.txt      the medical team's keyframe ids, one per line (CRLF or LF)
  selectedVideos/p<X>/v<Y>/groundtruth/p<X>_v<Y>_<NNNNN>.txt one row per lesion box, 'x y w h <category>' (integers,
                                                  top-left corner, width, height; CRLF), one file per keyframe; only in
                                                  lesion videos, next to p<X>_v<Y>_groundTruthTable.mat (a MATLAB table
                                                  object that scipy cannot decode; not read, the TXT files are the source)
  42 patients (p1-p42), 382 selected videos (269 lesion, 113 non-lesion), 6,126 keyframes (3,996 with boxes, 2,130 in
  non-lesion videos), 6,161 boxes: p0_20 1,944, p20_50 1,128, p50_70 999, p70_90 893, p90_98 930, p99 63, p100 204
  (exactly the paper's Table 3). nonselectedVideos/ (286 videos without ground truth) was never extracted
  (fetch_config cadica.extract.exclude).
Checks (any failure raises): every patient folder's two lists partition its video folders; a lesion video has a
groundtruth folder whose TXT files are exactly its keyframes, a non-lesion video has none; every keyframe id carries its
own patient/video prefix and has its frame PNG; every box row has 5 fields, integer coordinates, a positive size inside
the frame, and a category in adapter_args.label_values (the registry natives, the paper's Table 2 strings verbatim).

Splits: the release has no official split, so every record is official 'train' (no test material exists).
Groups: the patient (p<X>); core's holdout hash keyed by the download group 'cadica' holds out whole patients.
Records: one per kept lesion keyframe, with every box of that keyframe (boxes, box_labels; grounded_box asks the degree
of one boxed lesion, detection the boxes of one degree), size, patient, video and frame. Keyframes without boxes give no
record (the record format has no empty detection negatives). Keyframe subsampling (adapter_args.keyframes_per_config,
4): the keyframes of one video show the same lesions a few frames apart, so within each video the keyframes with the same
label multiset (box configuration) keep at most that many, evenly spaced in keyframe order (indices
round(linspace(0, n - 1, k))); a configuration seen on fewer keyframes keeps them all. Measured 2026-11-26 with 4: 1,329
of the 3,996 lesion keyframes and 2,141 of the 6,161 boxes (p0_20 552, p20_50 425, p50_70 337, p70_90 368, p90_98 374,
p99 37, p100 48); stat skip:keyframe_subsample counts the rest.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np

from data_engine.adapters.core import AdapterError, Context, image_size
from data_engine.guard import assert_not_quarantined

PATIENT = re.compile(r"^p(?P<x>[1-9]\d*)$")
VIDEO = re.compile(r"^v(?P<y>[1-9]\d*)$")
SIZE = (512, 512)


def read_ids(path: Path) -> list[str]:
    """Non-empty stripped lines of a CRLF or LF id list."""
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def parse_boxes(path: Path, labels: dict, width: int, height: int) -> tuple[list[list[float]], list[str]]:
    """Box rows 'x y w h category' -> (boxes, natives). Raises on any malformed row, box or category."""
    boxes, natives = [], []
    for row in read_ids(path):
        parts = row.split()
        if len(parts) != 5 or not all(re.fullmatch(r"-?\d+", p) for p in parts[:4]):
            raise AdapterError(f"cadica: malformed box row {row!r} in {path}")
        x, y, w, h = (int(p) for p in parts[:4])
        if w < 1 or h < 1 or x < 0 or y < 0 or x + w > width or y + h > height:
            raise AdapterError(f"cadica: box {row!r} outside the {width} x {height} frame in {path}")
        if parts[4] not in labels or labels[parts[4]] is None:
            raise AdapterError(f"cadica: unknown category {parts[4]!r} in {path}")
        boxes.append([float(x), float(y), float(w), float(h)])
        natives.append(labels[parts[4]])
    return boxes, natives


def subsample(keyframes: list[tuple[str, list, list]], k: int) -> list[tuple[str, list, list]]:
    """At most k keyframes per label multiset, evenly spaced in keyframe order; order of the input is kept."""
    if k <= 0:
        return keyframes
    by = defaultdict(list)
    for i, kf in enumerate(keyframes):
        by[tuple(sorted(kf[2]))].append(i)
    keep = set()
    for idx in by.values():
        if len(idx) <= k:
            keep.update(idx)
        else:
            keep.update(idx[int(round(j))] for j in np.linspace(0, len(idx) - 1, k))
    return [kf for i, kf in enumerate(keyframes) if i in keep]


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a.get("root", "CADICA/selectedVideos")
    labels = {str(k): v for k, v in a["label_values"].items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(v for v in labels.values() if v is not None) - natives:
        raise AdapterError("cadica: adapter_args.label_values maps to strings that are not registry natives")
    per_config = int(a.get("keyframes_per_config", 4))
    split = ctx.official_split("")                       # no official split: always 'train'
    if not ctx.usable(split):
        return
    patients = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: int(PATIENT.match(p.name)["x"])
                      if PATIENT.match(p.name) else -1)
    for pdir in patients:
        if not PATIENT.match(pdir.name):
            raise AdapterError(f"cadica: unexpected folder {pdir}")
        lesion = read_ids(pdir / "lesionVideos.txt")
        clean = read_ids(pdir / "nonlesionVideos.txt")
        vdirs = sorted((v.name for v in pdir.iterdir() if v.is_dir()), key=lambda s: int(VIDEO.match(s)["y"])
                       if VIDEO.match(s) else -1)
        if set(lesion) & set(clean) or set(lesion) | set(clean) != set(vdirs) or not all(VIDEO.match(v) for v in vdirs):
            raise AdapterError(f"cadica: {pdir.name}: lesion / non-lesion lists do not partition the video folders")
        for v in vdirs:
            vdir, stem = pdir / v, f"{pdir.name}_{v}"
            keyframes = read_ids(vdir / f"{stem}_selectedFrames.txt")
            if any(not re.fullmatch(rf"{stem}_\d{{5}}", k) for k in keyframes) or len(set(keyframes)) != len(keyframes):
                raise AdapterError(f"cadica: {stem}: keyframe ids without the video prefix or repeated")
            gt = vdir / "groundtruth"
            if v in clean:
                if gt.exists():
                    raise AdapterError(f"cadica: non-lesion video {stem} has a groundtruth folder")
                ctx.stats["keyframes_without_lesion"] += len(keyframes)
                continue
            txts = {p.stem for p in gt.glob("*.txt")}
            if txts != set(keyframes):
                raise AdapterError(f"cadica: {stem}: groundtruth TXT files differ from the keyframe list")
            items = []
            for k in keyframes:
                img = vdir / "input" / f"{k}.png"
                if not img.is_file():
                    raise AdapterError(f"cadica: keyframe image {img} is missing")
                boxes, labs = parse_boxes(gt / f"{k}.txt", labels, *SIZE)
                if not boxes:
                    raise AdapterError(f"cadica: lesion keyframe {k} has no box")
                items.append((k, boxes, labs))
            kept = subsample(items, per_config)
            ctx.stats["skip:keyframe_subsample"] += len(items) - len(kept)
            for k, boxes, labs in kept:
                img = vdir / "input" / f"{k}.png"
                if image_size(img) != SIZE:
                    raise AdapterError(f"cadica: {img} is not {SIZE[0]} x {SIZE[1]}")
                rel = img.relative_to(ctx.raw).as_posix()
                ctx.stats["boxes"] += len(boxes)
                yield ctx.record(img, rel, split, boxes=boxes, box_labels=labs, size=list(SIZE),
                                 group_override=pdir.name, patient=pdir.name, video=stem, frame=int(k.rsplit("_", 1)[1]))
