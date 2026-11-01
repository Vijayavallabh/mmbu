"""CheXmask ChestX-ray8 adapter (registry entry chexmask_chestxray8, download_group chexmask).

Layout (verified 2026-10-18): <raw>/_downloads/ChestX-Ray8.csv (PhysioNet v1.0.0 OriginalResolution file, 2,192,460,565
bytes): header 'Image Index,Dice RCA (Mean),Dice RCA (Max),Landmarks,Left Lung,Right Lung,Heart,Height,Width', then one
physical line per image (112,120 lines, one per NIH image, no duplicates; 'Landmarks' is quoted and holds commas).
Masks only: the images are the NIH ChestX-ray14 PNGs (1024 x 1024) of registry entry adapter_args.images_entry
(nih_chestxray14), read from that entry's raw dir <raw root>/<images_entry>/<images_dir>/<Image Index>. When that raw dir
has been released after compaction, the images are read from the images_entry's compact cache instead (records.jsonl
maps each 'images/<Image Index>' relpath to its cached file), so this adapter keeps working; it raises if neither exists.

Splits: the NIH patient-level split. Only images listed in the official NIH train_val_list.txt (adapter_args.split_list,
in the images_entry raw dir; SHA-256 checked) are usable; every other image is an official test image (README: the
112,120 images are exactly train_val_list.txt + test_list.txt) and its row is dropped after reading only its first field,
before the rest of the line is parsed or any mask decoded or image opened. The list is copied to
<raw>/_derived/nih_train_val_list.txt the first time it is read and that copy is used once the NIH raw files are gone.

Records: one per usable image whose 'Dice RCA (Mean)' >= min_rca (README 'Usage Guidelines': RCA-estimated Dice below
0.7 marks unreliable masks). mask_columns maps each RLE column to its registry native; RLE = space-separated
'start length' pairs, 1-indexed starts, row-major Height x Width (checked: decoded right-lung masks match the polygon of
landmarks 0-43 with IoU >= 0.997 on 508 sampled train rows; column-major decoding gives IoU ~0.3). The three structures
are independent masks: the lungs never overlap each other, the heart overlaps each lung by ~1% of its area (max ~19%).
The label map (<raw>/_derived/masks/<stem>.png, value = 1-based position in mask_columns) is painted in mask_columns
order, so the heart (last) keeps its full extent and the lungs lose the overlapping sliver. Boxes: one per structure,
the pixel-inclusive extent of its full decoded mask (registry: exactly one instance of each structure per image).
Sanity: the image must exist and match the CSV Height/Width; with lateral_check, an image whose 'Right Lung' centroid
is not left of the 'Left Lung' centroid on the image (patient's right = image left in PA/AP display) is skipped.
Group (split.group_key patient_id): str(int(Image Index[:8])), equal to Data_Entry_2017_v2020.csv 'Patient ID' as the
nih_chestxray14 adapter reads it. The train/holdout slice is hashed under holdout_namespace (nih_chestxray14), so every
patient lands on the same side in both entries (they share all images).
Rows are decoded and masks written by a process pool (adapter_args.workers); records are yielded in CSV order.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import sys
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, compact_root, raw_available
from data_engine.guard import assert_not_quarantined

HEADER = ["Image Index", "Dice RCA (Mean)", "Dice RCA (Max)", "Landmarks", "Left Lung", "Right Lung", "Heart",
          "Height", "Width"]


def rle_decode(rle: str, height: int, width: int) -> np.ndarray:
    """CheXmask RLE ('start length' pairs, 1-indexed starts, row-major) -> HxW bool."""
    runs = np.array(rle.split(), dtype=np.int64)
    if runs.size % 2:
        raise ValueError("odd number of RLE values")
    starts, lengths = runs[0::2] - 1, runs[1::2]
    if starts.size and (starts.min() < 0 or (starts + lengths).max() > height * width):
        raise ValueError("RLE run outside the image")
    delta = np.zeros(height * width + 1, np.int32)
    np.add.at(delta, starts, 1)
    np.add.at(delta, starts + lengths, -1)
    return (np.cumsum(delta[:-1]) > 0).reshape(height, width)


def _holdout(ctx: Context, group: str) -> str:
    ns = ctx.args.get("holdout_namespace")
    return Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(group) if ns else ctx.assign(group)


def _train_val(ctx: Context, nih_raw: Path) -> set[str]:
    a = ctx.args
    src = nih_raw / a.get("split_list", "_downloads/train_val_list.txt")
    copy = ctx.raw / "_derived" / "nih_train_val_list.txt"
    if raw_available(nih_raw) and src.exists():
        data = src.read_bytes()
        if not copy.exists() or copy.read_bytes() != data:
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(data)
    elif copy.exists():
        data = copy.read_bytes()
        ctx.stats["split_list_from_derived_copy"] += 1
    else:
        raise AdapterError(f"chexmask: NIH split list missing ({src}) and no copy in {copy.parent}")
    want = a.get("split_list_sha256")
    if want and hashlib.sha256(data).hexdigest() != want:
        raise AdapterError("chexmask: NIH train_val_list.txt does not match split_list_sha256")
    names = set(data.decode().split())
    if not names:
        raise AdapterError("chexmask: empty NIH split list")
    return names


def _image_lookup(ctx: Context, nih_raw: Path):
    a = ctx.args
    img_dir = nih_raw / a.get("images_dir", "images")
    if raw_available(nih_raw) and img_dir.is_dir():
        assert_not_quarantined(img_dir)
        return lambda name: img_dir / name
    cache = compact_root() / a["images_entry"]
    if (cache / "manifest.json").exists():
        assert_not_quarantined(cache)
        prefix = a.get("images_dir", "images").rstrip("/") + "/"
        index = {}
        with open(cache / "records.jsonl") as f:
            for line in f:
                r = json.loads(line)
                if r["relpath"].startswith(prefix) and r.get("official_split") != "test":
                    index[r["relpath"][len(prefix):]] = cache / r["image"]
        ctx.stats["images_from_compact_cache"] += 1
        return index.get
    raise AdapterError(f"chexmask: NIH images unavailable: no {img_dir} and no compact cache {cache}")


def _decode_rows(job: dict) -> tuple[list[tuple[str, str, dict | None, str | None]], dict]:
    """Worker: rows -> [(name, image path, fields or None, skip reason)], writing one label map per row."""
    stats: Counter = Counter()
    out = []
    cols = job["mask_columns"]                                      # [(column, native), ...] in paint order
    for name, img, rles, h, w in job["rows"]:
        try:
            masks = [(nat, rle_decode(rles[c], h, w)) for c, nat in cols if rles[c].strip()]
        except ValueError as e:
            out.append((name, img, None, f"skip:bad_rle:{e}"))
            continue
        masks = [(nat, m) for nat, m in masks if m.any()]
        if not masks:
            out.append((name, img, None, "skip:no_structure"))
            continue
        if job["lateral_check"] and job["right"] and job["left"]:
            cx = {nat: np.nonzero(m)[1].mean() for nat, m in masks}
            if job["right"] in cx and job["left"] in cx and cx[job["right"]] >= cx[job["left"]]:
                out.append((name, img, None, "skip:lateral_swap"))
                continue
        p = Path(img)
        if not p.exists():
            out.append((name, img, None, "skip:missing_image"))
            continue
        with Image.open(p) as im:
            if im.size != (w, h):
                out.append((name, img, None, "skip:image_size_mismatch"))
                continue
        value = {nat: i + 1 for i, (_, nat) in enumerate(cols)}
        lab = np.zeros((h, w), np.uint8)
        boxes, box_labels = [], []
        for nat, m in masks:
            lab[m] = value[nat]
            ys, xs = np.nonzero(m)
            boxes.append([float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)])
            box_labels.append(nat)
        present = sorted({nat for nat, _ in masks if (lab == value[nat]).any()})
        mpath = Path(job["out_dir"]) / f"{Path(name).stem}.png"
        Image.fromarray(lab).save(mpath)
        out.append((name, img, {"mask": str(mpath), "mask_values": {str(value[n]): n for n in present}, "mask_labels": present,
                           "labels": present, "boxes": boxes, "box_labels": box_labels, "count": len(boxes),
                           "size": [w, h]}, None))
        stats["masks_written"] += 1
    return out, dict(stats)


def _run(jobs, workers: int):
    if workers <= 1:
        for job in jobs:
            yield job, _decode_rows(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(_decode_rows, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(_decode_rows, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    nih_raw = ctx.raw.parent / a["images_entry"]
    assert_not_quarantined(nih_raw)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    cols = [(c, n) for c, n in (a.get("mask_columns") or {}).items() if n is not None]
    if not cols or any(n not in natives for _, n in cols):
        raise AdapterError(f"chexmask: mask_columns must map CSV columns to registry natives, got {cols}")
    allow = _train_val(ctx, nih_raw)
    image_of = _image_lookup(ctx, nih_raw)
    thr = float(a.get("min_rca", 0.7))
    rca_col = a.get("rca_column", "Dice RCA (Mean)")
    out_dir = ctx.raw / "_derived" / "masks"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(sys.maxsize)
    path = ctx.raw / a.get("annotation_csv", "_downloads/ChestX-Ray8.csv")
    base = {"mask_columns": cols, "out_dir": str(out_dir), "lateral_check": bool(a.get("lateral_check", True)),
            "right": a.get("right_native", "Right Lung"), "left": a.get("left_native", "Left Lung")}
    chunk = int(a.get("chunk", 64))

    def jobs():
        with open(path, "rb") as f:
            header = next(csv.reader([f.readline().decode("utf-8-sig")]))
            missing = [c for c in HEADER if c not in header]
            if missing:
                raise AdapterError(f"chexmask: CSV header lacks {missing}")
            pos = {c: i for i, c in enumerate(header)}
            rows = []
            for line in f:
                name = line.split(b",", 1)[0].decode().strip()
                split = "train" if name in allow else "test"         # decided from the name alone
                if not ctx.usable(split):
                    continue
                row = next(csv.reader([line.decode()]))
                if float(row[pos[rca_col]]) < thr:
                    ctx.stats["skip:low_rca"] += 1
                    continue
                img = image_of(name)
                if img is None:
                    ctx.stats["skip:missing_image"] += 1
                    continue
                rows.append((name, str(img), {c: row[pos[c]] for c, _ in cols},
                             int(row[pos["Height"]]), int(row[pos["Width"]])))
                if len(rows) >= chunk:
                    yield {**base, "rows": rows}
                    rows = []
            if rows:
                yield {**base, "rows": rows}

    for _job, (results, stats) in _run(jobs(), int(a.get("workers", 8))):
        ctx.stats.update(stats)
        for name, img, fields, reason in results:
            if fields is None:
                ctx.stats[reason] += 1
                continue
            group = str(int(name[:8]))
            rec = ctx.record(Path(img), f"images/{name}", "train", group_override=group, **fields)
            rec["split"] = _holdout(ctx, group)
            yield rec
