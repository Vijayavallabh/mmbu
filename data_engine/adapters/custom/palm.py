"""PALM adapter (registry entries palm_pathologic_myopia and palm_segmentation, download_group palm).

Layout (written by data_engine.download from the approved PALM.zip by HTTP range requests, only the members listed in
data_engine/fetch_lists/palm_members.json; verified 2026-11-30), below <raw>/:
  PALM/Training/Images/<stem>.jpg                         400 RGB JPEGs: 350 Zeiss 2124 x 2056, 50 Canon 1444 x 1444;
                                                          stem = one capital letter + 4 digits (H 26, N 161, P 213)
  PALM/Training/Disc Masks/<stem>.bmp                     381 optic disc masks
  PALM/Training/Lesion Masks/Atrophy/<stem>.bmp           311 patchy retinal atrophy masks
  PALM/Training/Lesion Masks/Detachment/<stem>.bmp        12 retinal detachment masks
  PALM/Training/Classification Labels.xlsx                columns imgName, Label (1 = PM, 0 = no-PM), one row per image
  PALM/Training/Supplementary Information.xlsx            device and photo-centre codes (not read here)
Masks are 8-bit grey BMPs (mode L) of the photograph's size with the values 0 and 255 only; the STRUCTURE IS 0 (black)
and the background 255 (the REFUGE / PALM convention; the 0-region never reaches the black frame outside the field of
view). A missing mask file means the structure was not annotated as present (descriptor Table 1).

The official Validation and Testing parts were never fetched. check_layout() compares folder entries with LAYOUT before
anything is opened: <raw>/PALM may hold only Training, so every file on disk is official 'train' and ctx.usable('train')
is checked before any image, mask or workbook is read. Every image needs exactly one workbook row and every row an
image; a label outside label_values, per-class counts other than expected_counts, a mask file without its image, mask
files per class other than expected_mask_files, a mask whose size differs from its image, a mask mode other than L or a
value other than 0 / 255 raise.

Modes (adapter_args.mode):
- classification: one ungrounded record per image, label = label_values[Label] (descriptor, Data Records).
- segmentation: one record per image with at least one kept class. A class is kept when its mask exists and has at
  least min_mask_area_frac x (longer image side)^2 structure pixels. The kept masks are painted into one label map in
  mask_priority order (an overlapping pixel keeps the first class; value = position in mask_folders + 1), written to
  <raw>/_derived/labelmaps_<settings tag>/<stem>.png. A class that the priority covers completely is left out of the
  record (covered_by_priority:<class>). Boxes come from each kept class's OWN mask (not the painted map): one box per
  8-connected component with at least box_min_area pixels and a shorter side of at least min_box_side_frac x the longer
  image side (smaller specks stay in the mask only: small_box:<class>); detection renders the K = 10 largest boxes per
  class (docs/compliance.md section 7). labels, mask_labels and the boxes follow sorted class order (Atrophy,
  Detachment, Disc), as compact --verify expects of mask_labels.

Groups: the image (no subject id is released; split.notes). holdout_frac 0 (registry), so core's assign puts every
record on 'train'.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.ram_common import read_xlsx
from data_engine.adapters.masks import components
from data_engine.guard import assert_not_quarantined

TRAIN = "PALM/Training"
LABELS_XLSX = "Classification Labels.xlsx"
SUPPLEMENT_XLSX = "Supplementary Information.xlsx"
# folder -> the only entries allowed in it (names compared before anything is opened or listed further down)
LAYOUT = {
    "PALM": {"Training"},
    TRAIN: {"Images", "Disc Masks", "Lesion Masks", LABELS_XLSX, SUPPLEMENT_XLSX},
    f"{TRAIN}/Lesion Masks": {"Atrophy", "Detachment"},
}
STEM = re.compile(r"^[A-Z]\d{4}$")
MODES = ("classification", "segmentation")


def check_layout(raw: Path) -> None:
    """Every folder in LAYOUT may hold only its listed entries (the official Validation / Testing parts above all)."""
    if not (raw / TRAIN).is_dir():
        raise AdapterError(f"palm: {raw / TRAIN} is missing (download the listed training members first)")
    for folder, allowed in LAYOUT.items():
        names = {p.name for p in (raw / folder).iterdir()}
        extra = sorted(names - allowed)
        if extra:
            raise AdapterError(f"palm: unexpected entries in {folder}: {extra} (only {sorted(allowed)}; the Validation "
                               "and Testing parts are never fetched)")


def list_images(raw: Path) -> dict[str, Path]:
    d = raw / TRAIN / "Images"
    out = {}
    for p in sorted(d.iterdir()):
        if not (p.is_file() and p.suffix == ".jpg" and STEM.match(p.stem)):
            raise AdapterError(f"palm: unexpected file {p.name!r} in {TRAIN}/Images")
        out[p.stem] = p
    return out


def read_labels(path: Path, images: dict[str, Path], values: dict[str, str], expected: dict | None) -> dict[str, str]:
    """{stem: native} from Classification Labels.xlsx; checks in the module docstring."""
    rows = read_xlsx(path)
    if not rows or set(rows[0]) < {"imgName", "Label"}:
        raise AdapterError(f"palm: {path.name} needs the columns imgName and Label, not {list(rows[0]) if rows else []}")
    out = {}
    for r in rows:
        name = r["imgName"]
        stem = name[:-4] if name.endswith(".jpg") else None
        if stem is None or stem not in images:
            raise AdapterError(f"palm: {path.name} row {name!r} has no image in {TRAIN}/Images")
        if stem in out:
            raise AdapterError(f"palm: {path.name} lists {name!r} twice")
        if r["Label"] not in values:
            raise AdapterError(f"palm: {path.name} label {r['Label']!r} for {name!r} is not in adapter_args.label_values")
        out[stem] = values[r["Label"]]
    missing = sorted(set(images) - set(out))
    if missing:
        raise AdapterError(f"palm: {len(missing)} images without a row in {path.name} (e.g. {missing[:3]})")
    if expected is not None:
        got = Counter(out.values())
        if dict(got) != {k: int(v) for k, v in expected.items()}:
            raise AdapterError(f"palm: per-class counts {dict(got)} differ from expected_counts {expected}")
    return out


def list_masks(raw: Path, images: dict[str, Path], folders: dict[str, str]) -> dict[str, dict[str, Path]]:
    """{class: {stem: mask path}}; a file that is not '<stem>.bmp' of an image on disk raises."""
    out = {}
    for c, folder in folders.items():
        d = raw / TRAIN / folder
        found = {}
        for p in sorted(d.iterdir()) if d.is_dir() else []:
            if not (p.is_file() and p.suffix == ".bmp" and p.stem in images):
                raise AdapterError(f"palm: unexpected file {p.name!r} in {TRAIN}/{folder}")
            found[p.stem] = p
        out[c] = found
    return out


def read_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    """bool HxW structure map of one PALM mask (value 0 = structure, 255 = background)."""
    with Image.open(path) as im:
        if im.mode != "L":
            raise AdapterError(f"palm: {path.name} has mode {im.mode}, expected an 8-bit grey mask")
        if im.size != size:
            raise AdapterError(f"palm: {path.name} is {im.size}, its image {size}")
        a = np.asarray(im)
    bad = np.setdiff1d(np.unique(a), [0, 255])
    if bad.size:
        raise AdapterError(f"palm: {path.name} holds values {bad[:5].tolist()} besides 0 / 255")
    return a == 0


def settings_tag(classes: list[str], priority: list[str], min_frac: float) -> str:
    payload = json.dumps({"classes": classes, "priority": priority, "min_mask_area_frac": min_frac})
    return hashlib.sha1(payload.encode()).hexdigest()[:10]


def paint(masks: dict[str, np.ndarray], priority: list[str], value: dict[str, int], shape) -> np.ndarray:
    """uint8 label map: each pixel takes the value of the first class in `priority` whose mask covers it."""
    lm = np.zeros(shape, np.uint8)
    for c in priority:
        if c in masks:
            lm[masks[c] & (lm == 0)] = value[c]
    return lm


def _write_png_if_changed(dst: Path, lm: np.ndarray) -> None:
    if dst.exists():
        with Image.open(dst) as old:
            if np.array_equal(np.asarray(old), lm):
                return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(lm).save(tmp, format="PNG")
    tmp.replace(dst)


def _segmentation_records(ctx: Context, images: dict[str, Path]) -> Iterator[dict]:
    a = ctx.args
    folders = {str(k): str(v) for k, v in (a.get("mask_folders") or {}).items()}
    classes = list(folders)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if not classes or set(classes) - natives:
        raise AdapterError(f"palm: mask_folders classes {sorted(set(classes) - natives)} are not registry natives")
    priority = list(a.get("mask_priority") or classes)
    if sorted(priority) != sorted(classes):
        raise AdapterError("palm: mask_priority must list every mask_folders class once")
    files = list_masks(ctx.raw, images, folders)
    expected = a.get("expected_mask_files")
    counts = {c: len(v) for c, v in files.items()}
    if expected is not None and {str(k): int(v) for k, v in expected.items()} != counts:
        raise AdapterError(f"palm: mask files per class {counts} differ from adapter_args.expected_mask_files {expected}")
    min_frac = float(a.get("min_mask_area_frac", 0.0))
    side_frac = float(a.get("min_box_side_frac", 0.0))
    box_min_area = int(a.get("box_min_area", 1))
    value = {c: i + 1 for i, c in enumerate(classes)}
    derived = ctx.raw / "_derived" / f"labelmaps_{settings_tag(classes, priority, min_frac)}"
    for stem, path in images.items():
        rel = path.relative_to(ctx.raw).as_posix()
        with Image.open(path) as im:
            w, h = im.size
        masks = {}
        for c in classes:
            mp = files[c].get(stem)
            if mp is None:
                continue
            m = read_mask(mp, (w, h))
            area = int(np.count_nonzero(m))
            if area == 0:
                ctx.stats[f"empty_mask:{c}"] += 1
                continue
            if area < min_frac * max(w, h) ** 2:
                ctx.stats[f"small_mask:{c}"] += 1
                continue
            masks[c] = m
        lm = paint(masks, priority, value, (h, w))
        # sorted (the idrid convention): compact --verify compares a cache's mask_labels with the sorted label set
        kept = sorted(c for c in classes if c in masks and (lm == value[c]).any())
        for c in set(masks) - set(kept):
            ctx.stats[f"covered_by_priority:{c}"] += 1
        if not kept:
            ctx.stats["skip:no_kept_class"] += 1
            continue
        boxes, box_labels = [], []
        for c in kept:
            for b in components(masks[c].view(np.uint8), 1, box_min_area):
                if min(b[2], b[3]) < side_frac * max(w, h):
                    ctx.stats[f"small_box:{c}"] += 1
                    continue
                boxes.append([float(t) for t in b])
                box_labels.append(c)
                ctx.stats[f"boxes:{c}"] += 1
        dst = derived / f"{stem}.png"
        _write_png_if_changed(dst, lm)
        for c in kept:
            ctx.stats[f"class:{c}"] += 1
        yield ctx.record(path, rel, "train", labels=kept, mask=str(dst), mask_values={str(value[c]): c for c in kept},
                         mask_labels=kept, boxes=boxes, box_labels=box_labels, count=len(boxes), size=[w, h],
                         image_id=stem)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"palm: adapter_args.mode must be one of {MODES}, not {mode!r}")
    check_layout(ctx.raw)                        # before anything else is listed or opened
    if not ctx.usable("train"):                  # every file on disk is official train (folder names checked above)
        return
    images = list_images(ctx.raw)
    expected_images = a.get("expected_images")
    if expected_images is not None and len(images) != int(expected_images):
        raise AdapterError(f"palm: {len(images)} training images, expected {expected_images}")
    values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    labels = read_labels(ctx.raw / TRAIN / LABELS_XLSX, images, values, a.get("expected_counts"))
    if mode == "segmentation":
        yield from _segmentation_records(ctx, images)
        return
    for stem, path in images.items():
        with Image.open(path) as im:
            w, h = im.size
        native = labels[stem]
        ctx.stats[f"class:{native}"] += 1
        yield ctx.record(path, path.relative_to(ctx.raw).as_posix(), "train", labels=[native], size=[w, h],
                         image_id=stem)
